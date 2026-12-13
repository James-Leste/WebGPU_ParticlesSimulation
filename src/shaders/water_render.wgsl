// REST_LEVEL, FLOOR and FOAM_* are prepended from src/modes/water.ts.
struct VertexOut {
    @builtin(position) position : vec4<f32>,
    @location(0) color : vec4<f32>
}
    
@vertex
fn vertex_main(@location(0) position: vec2<f32>, @location(1) velocity: vec2<f32>) -> VertexOut {
    var output : VertexOut;
    output.position = vec4<f32>(position, 0.0, 1.0);
    // Darker blue with depth, white foam where the water moves fast
    let depth = clamp((REST_LEVEL - position.y) / (REST_LEVEL - FLOOR), 0.0, 1.0);
    let water = mix(vec3<f32>(0.35, 0.75, 1.0), vec3<f32>(0.02, 0.1, 0.4), depth);
    let foam = smoothstep(FOAM_SPEED, FOAM_FULL_SPEED, length(velocity));
    output.color = vec4<f32>(mix(water, vec3<f32>(0.95, 0.98, 1.0), foam), 1.0);
    return output;
}

@fragment
fn fragment_main(fragData: VertexOut) -> @location(0) vec4<f32> {
    return fragData.color;
}
