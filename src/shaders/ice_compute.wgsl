// Ice mode particles: frost on the rink, plus the particles that draw the cube.
// The cube itself is simulated on the CPU (src/modes/ice.ts), which also holds
// the matching CPU version of this shader.

struct Params {
    // cube centre (xy), angle (z) and angular velocity (w)
    cube: vec4<f32>,
    cube_vel: vec2<f32>,
    // pointer position and velocity in clip space
    mouse: vec2<f32>,
    mouse_vel: vec2<f32>,
    dt: f32,
    mouse_active: f32,
}

@binding(0) @group(0) var<storage, read_write> position: array<vec2<f32>>;
@binding(1) @group(0) var<storage, read_write> velocity: array<vec2<f32>>;
@binding(2) @group(0) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id : vec3<u32>) {
    let i = global_id.x;
    if (i >= arrayLength(&position)) {
        return;
    }

    let center = params.cube.xy;
    let angle = params.cube.z;
    let omega = params.cube.w;

    if (i >= FROST_COUNT) {
        let r = rotate(cube_local(i - FROST_COUNT), angle);
        position[i] = center + r;
        velocity[i] = params.cube_vel + omega * vec2<f32>(-r.y, r.x);
        return;
    }

    let dt = params.dt;
    var p = position[i];
    var v = velocity[i] * exp(-FROST_DRAG * dt);

    if (params.mouse_active > 0.5) {
        let dist = length(p - params.mouse);
        if (dist < SWEEP_RADIUS) {
            let falloff = (1.0 - dist / SWEEP_RADIUS) * (1.0 - dist / SWEEP_RADIUS);
            let speed = length(params.mouse_vel);
            let grip = falloff * speed / (speed + SWEEP_SPEED_REF) * (1.0 - exp(-SWEEP_GRIP * dt));
            v += (params.mouse_vel - v) * grip;
        }
    }

    p += v * dt;

    // Frost caught under the cube is scraped out past the nearest edge and thrown along with it
    var q = rotate(p - center, -angle);
    if (abs(q.x) < CUBE_HALF && abs(q.y) < CUBE_HALF) {
        var normal = vec2<f32>(0.0, 0.0);
        if (CUBE_HALF - abs(q.x) < CUBE_HALF - abs(q.y)) {
            normal.x = select(-1.0, 1.0, q.x >= 0.0);
            q.x = normal.x * (CUBE_HALF + EDGE_GAP);
        } else {
            normal.y = select(-1.0, 1.0, q.y >= 0.0);
            q.y = normal.y * (CUBE_HALF + EDGE_GAP);
        }
        let r = rotate(q, angle);
        p = center + r;
        let point_vel = params.cube_vel + omega * vec2<f32>(-r.y, r.x);
        v = point_vel * FROST_CARRY + rotate(normal, angle) * length(point_vel) * FROST_SPRAY;
    }

    if (abs(p.x) > RINK_HALF) {
        p.x = clamp(p.x, -RINK_HALF, RINK_HALF);
        v.x = -v.x * FROST_BOUNCE;
    }
    if (abs(p.y) > RINK_HALF) {
        p.y = clamp(p.y, -RINK_HALF, RINK_HALF);
        v.y = -v.y * FROST_BOUNCE;
    }

    position[i] = p;
    velocity[i] = v;
}
