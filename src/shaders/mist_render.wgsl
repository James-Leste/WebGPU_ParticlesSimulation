// BRIGHTNESS is prepended from src/modes/mist.ts. Drawn with additive blending.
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

@vertex
fn vertex_main(
    @builtin(vertex_index) index: u32,
    @location(0) position: vec2<f32>,
    @location(1) velocity: vec2<f32>,
) -> VertexOut {
    var output : VertexOut;
    output.position = vec4<f32>(position, 0.0, 1.0);
    let shimmer = 0.6 + 0.8 * hash(index);
    // stirred air glows a little brighter and whiter
    let stirred = smoothstep(0.2, 1.0, length(velocity));
    let tint = mix(vec3<f32>(0.75, 0.85, 1.0), vec3<f32>(1.0, 1.0, 1.0), stirred);
    output.color = vec4<f32>(tint * BRIGHTNESS * shimmer * (1.0 + stirred), 1.0);
    return output;
}

@fragment
fn fragment_main(fragData: VertexOut) -> @location(0) vec4<f32> {
    return fragData.color;
}
