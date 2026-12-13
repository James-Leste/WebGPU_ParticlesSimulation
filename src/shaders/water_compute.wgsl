// Water simulation. Tuning constants (COLS, GRAVITY, ...) are prepended from
// src/modes/water.ts, which also holds the matching CPU implementation.

struct Params {
    // pointer position in clip space
    mouse: vec2<f32>,
    // pointer velocity in clip units per second
    mouse_vel: vec2<f32>,
    dt: f32,
    wave_dt: f32,
    mouse_active: f32,
    splash_weight: f32,
}

// particle position array
@binding(0) @group(0) var<storage, read_write> position: array<vec2<f32>>;
// particle velocity array
@binding(1) @group(0) var<storage, read_write> velocity: array<vec2<f32>>;
// (home x, share of the column depth) for each particle
@binding(2) @group(0) var<storage, read> rest: array<vec2<f32>>;
// surface displacement from REST_LEVEL, one entry per column
@binding(3) @group(0) var<storage, read_write> height: array<f32>;
@binding(4) @group(0) var<storage, read_write> height_vel: array<f32>;
// fixed-point impulses from particles falling back into the water
@binding(5) @group(0) var<storage, read_write> splash: array<atomic<i32>>;
@binding(6) @group(0) var<uniform> params: Params;

fn column_x(c: u32) -> f32 {
    return -1.0 + (f32(c) + 0.5) * COLUMN_WIDTH;
}

fn column_of(x: f32) -> u32 {
    return u32(clamp((x + 1.0) / COLUMN_WIDTH, 0.0, f32(COLS - 1u)));
}

fn surface_at(x: f32) -> f32 {
    let fx = clamp((x + 1.0) / COLUMN_WIDTH - 0.5, 0.0, f32(COLS - 1u));
    let c0 = u32(fx);
    let c1 = min(c0 + 1u, COLS - 1u);
    return REST_LEVEL + mix(height[c0], height[c1], fx - f32(c0));
}

fn surface_slope(x: f32) -> f32 {
    let c0 = min(column_of(x), COLS - 2u);
    return (height[c0 + 1u] - height[c0]) / COLUMN_WIDTH;
}

// Once per frame: splash impulses from landing particles, and the pointer acting as a pebble.
@compute @workgroup_size(64)
fn apply_forcing(@builtin(global_invocation_id) global_id : vec3<u32>) {
    let c = global_id.x;
    if (c >= COLS) {
        return;
    }

    var hv = height_vel[c] + f32(atomicExchange(&splash[c], 0)) / SPLASH_FIXED_POINT;

    if (params.mouse_active > 0.5) {
        let to_surface = vec2<f32>(column_x(c), REST_LEVEL + height[c]) - params.mouse;
        let contact = exp(-dot(to_surface, to_surface) / (MOUSE_RADIUS * MOUSE_RADIUS));
        let v = params.mouse_vel;
        // Drag grows with speed squared, so a quick flick through the surface hits harder
        // than a slow pass over the same distance.
        hv += contact * length(v) * (v.y - abs(v.x) * PEBBLE_WAKE) * PEBBLE_STRENGTH * params.dt;
    }

    height_vel[c] = hv;
}

@compute @workgroup_size(64)
fn wave_velocity(@builtin(global_invocation_id) global_id : vec3<u32>) {
    let c = global_id.x;
    if (c >= COLS) {
        return;
    }

    let h = height[c];
    let left = height[max(c, 1u) - 1u];
    let right = height[min(c + 1u, COLS - 1u)];
    let laplacian = (left + right - 2.0 * h) / (COLUMN_WIDTH * COLUMN_WIDTH);
    let accel = WAVE_SPEED * WAVE_SPEED * laplacian - WAVE_RESTORE * h;
    height_vel[c] = (height_vel[c] + accel * params.wave_dt) * exp(-WAVE_DAMPING * params.wave_dt);
}

@compute @workgroup_size(64)
fn wave_height(@builtin(global_invocation_id) global_id : vec3<u32>) {
    let c = global_id.x;
    if (c >= COLS) {
        return;
    }

    height[c] = clamp(height[c] + height_vel[c] * params.wave_dt, -MAX_WAVE, MAX_WAVE);
}

@compute @workgroup_size(64)
// global_id: current index in arrays
fn update_particles(@builtin(global_invocation_id) global_id : vec3<u32>) {
    let i = global_id.x;
    if (i >= arrayLength(&position)) {
        return;
    }

    let dt = params.dt;
    let home = rest[i];
    var p = position[i];
    var v = velocity[i];

    let surface = surface_at(p.x);
    let airborne = p.y > surface + SURFACE_MARGIN;
    if (airborne) {
        v.y -= GRAVITY * dt;
        v *= exp(-AIR_DRAG * dt);
    } else {
        // Buoyancy cancels gravity under water.
        let target_y = mix(FLOOR, surface, home.y);
        let follow = clamp((target_y - p.y) * DEPTH_FOLLOW, -MAX_FOLLOW_SPEED, MAX_FOLLOW_SPEED);
        v.y = mix(v.y, follow, 1.0 - exp(-WATER_RESPONSE * dt));
        let near_surface = exp((p.y - surface) / SURFACE_LAYER);
        v.x += ((home.x - p.x) * HOME_STIFFNESS - surface_slope(p.x) * SLOPE_PUSH * near_surface) * dt;
        v.x *= exp(-WATER_DRAG * dt);
    }

    if (params.mouse_active > 0.5) {
        let offset = p - params.mouse;
        let dist = length(offset);
        if (dist < MOUSE_RADIUS) {
            let falloff = (1.0 - dist / MOUSE_RADIUS) * (1.0 - dist / MOUSE_RADIUS);
            let speed = length(params.mouse_vel);
            // A still pointer leaves the water alone; a fast one drags particles along and throws them aside.
            let grip = falloff * speed / (speed + MOUSE_SPEED_REF) * (1.0 - exp(-MOUSE_GRIP * dt));
            v += (params.mouse_vel - v) * grip;
            v += offset / max(dist, 1e-4) * speed * MOUSE_PUSH * falloff * dt;
        }
    }

    p += v * dt;
    if (p.x < -1.0) {
        p.x = -1.0;
        v.x = abs(v.x) * WALL_BOUNCE;
    }
    if (p.x > 1.0) {
        p.x = 1.0;
        v.x = -abs(v.x) * WALL_BOUNCE;
    }
    if (p.y < FLOOR) {
        p.y = FLOOR;
        v.y = abs(v.y) * WALL_BOUNCE;
    }

    if (airborne && p.y < surface_at(p.x) && v.y < -SPLASH_MIN_SPEED) {
        let impulse = max(v.y, -MAX_SPLASH_SPEED) * params.splash_weight;
        atomicAdd(&splash[column_of(p.x)], i32(impulse * SPLASH_FIXED_POINT));
        v.y *= ENTRY_DAMPING;
    }

    position[i] = p;
    velocity[i] = v;
}
