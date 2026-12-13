// Shared by ice_compute.wgsl and ice_render.wgsl. Constants are prepended from src/modes/ice.ts.

fn rotate(v: vec2<f32>, angle: f32) -> vec2<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return vec2<f32>(c * v.x - s * v.y, s * v.x + c * v.y);
}

// Position of cube particle j on the cube's top face, in the cube's own frame
fn cube_local(j: u32) -> vec2<f32> {
    let cell = vec2<f32>(f32(j % CUBE_GRID), f32(j / CUBE_GRID)) + 0.5;
    return (cell / f32(CUBE_GRID) * 2.0 - 1.0) * CUBE_HALF;
}
