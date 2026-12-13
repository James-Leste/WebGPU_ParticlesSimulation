// Mist mode: weightless particles on swirling air currents. Constants and the
// SWIRL / GATHER wave tables are prepended from src/modes/mist.ts, which also
// holds the matching CPU implementation.

struct Params {
    // pointer position and velocity in clip space
    mouse: vec2<f32>,
    mouse_vel: vec2<f32>,
    dt: f32,
    time: f32,
    mouse_active: f32,
    // fresh random number in [0, 1) every frame
    seed: f32,
}

@binding(0) @group(0) var<storage, read_write> position: array<vec2<f32>>;
@binding(1) @group(0) var<storage, read_write> velocity: array<vec2<f32>>;
@binding(2) @group(0) var<uniform> params: Params;

fn pcg(x: u32) -> u32 {
    let state = x * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Two independent uniform random numbers in [0, 1] per particle per frame
fn random2(i: u32) -> vec2<f32> {
    let a = pcg(i ^ pcg(u32(params.seed * 16777216.0)));
    let b = pcg(a);
    return vec2<f32>(f32(a), f32(b)) / 4294967295.0;
}

// Curl of the SWIRL stream function (swirls without compressing),
// plus a pull down the slope of the GATHER potential (collects mist into banks)
fn air_current(p: vec2<f32>, t: f32) -> vec2<f32> {
    var u = vec2<f32>(0.0, 0.0);
    for (var k = 0u; k < SWIRL_COUNT; k++) {
        let w = SWIRL[k];
        u += w.w * cos(dot(w.xy, p) + w.z * t + SWIRL_PHASE[k]) * vec2<f32>(w.y, -w.x);
    }
    for (var k = 0u; k < GATHER_COUNT; k++) {
        let w = GATHER[k];
        u -= GATHER_STRENGTH * w.w * cos(dot(w.xy, p) + w.z * t + GATHER_PHASE[k]) * w.xy;
    }
    return u;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id : vec3<u32>) {
    let i = global_id.x;
    if (i >= arrayLength(&position)) {
        return;
    }

    let dt = params.dt;
    var p = position[i];
    var v = velocity[i];

    // Relax toward the air current, with random gusts on the velocity (not the position)
    // so particles wander smoothly instead of jittering
    v = mix(v, air_current(p, params.time), 1.0 - exp(-FLOW_RESPONSE * dt));
    v += (random2(i) * 2.0 - 1.0) * sqrt(3.0) * TURBULENCE * sqrt(dt);

    if (params.mouse_active > 0.5) {
        let offset = p - params.mouse;
        let dist = length(offset);
        if (dist < STIR_RADIUS) {
            let falloff = (1.0 - dist / STIR_RADIUS) * (1.0 - dist / STIR_RADIUS);
            let speed = length(params.mouse_vel);
            // Grip grows with speed squared, so a slow hand slips through and a fast swipe drags a trail
            let grip = falloff * speed * speed / (speed * speed + STIR_SPEED_REF * STIR_SPEED_REF) * (1.0 - exp(-STIR_GRIP * dt));
            v += (params.mouse_vel - v) * grip;
            v += offset / max(dist, 1e-4) * speed * STIR_PUSH * falloff * dt;
        }
    }

    // The current repeats across the canvas, so mist leaving one edge re-enters at the opposite one
    p += v * dt;
    p = select(p, p - 2.0 * sign(p), abs(p) > vec2<f32>(1.0, 1.0));

    position[i] = p;
    velocity[i] = v;
}
