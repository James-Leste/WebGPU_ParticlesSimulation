// Constants and ice_common.wgsl are prepended from src/modes/ice.ts.
// Frost particles come first in the buffer and the cube's last, so the cube draws on top.
struct VertexOut {
    @builtin(position) position : vec4<f32>,
    @location(0) color : vec4<f32>
}

fn hash(x: u32) -> f32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return f32(h) / 4294967295.0;
}

// l runs from -1 to 1 across the cube's top face
fn cube_color(l: vec2<f32>) -> vec3<f32> {
    let base = vec3<f32>(0.85, 0.22, 0.18);
    // light from the top-left, with a darker bevel along the edges
    let edge = max(abs(l.x), abs(l.y));
    let shade = 1.0 + (l.y - l.x) * 0.08 - smoothstep(0.82, 1.0, edge) * 0.45;
    // a marker near one corner so the spin is easy to follow
    if (length(l - vec2<f32>(0.5, 0.5)) < 0.2) {
        return vec3<f32>(0.95, 0.95, 0.9);
    }
    return base * shade;
}

@vertex
fn vertex_main(
    @builtin(vertex_index) index: u32,
    @location(0) position: vec2<f32>,
    @location(1) velocity: vec2<f32>,
) -> VertexOut {
    var output : VertexOut;
    output.position = vec4<f32>(position, 0.0, 1.0);
    if (index >= FROST_COUNT) {
        output.color = vec4<f32>(cube_color(cube_local(index - FROST_COUNT) / CUBE_HALF), 1.0);
    } else {
        let frost = mix(vec3<f32>(0.45, 0.6, 0.75), vec3<f32>(0.9, 0.96, 1.0), hash(index));
        // shavings in motion catch the light
        let glint = smoothstep(0.05, 0.6, length(velocity));
        output.color = vec4<f32>(mix(frost, vec3<f32>(1.0, 1.0, 1.0), glint), 1.0);
    }
    return output;
}

@fragment
fn fragment_main(fragData: VertexOut) -> @location(0) vec4<f32> {
    return fragData.color;
}
