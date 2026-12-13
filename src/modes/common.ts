// Pieces shared by every physics mode: the per-frame input, the particle buffers
// all modes draw from, and small WebGPU helpers.

export interface FrameInput {
    // pointer position and smoothed velocity in clip space (y up)
    mouseX: number;
    mouseY: number;
    mouseVelX: number;
    mouseVelY: number;
    // pointer position on the previous frame, so fast swipes can be swept instead of sampled
    prevMouseX: number;
    prevMouseY: number;
    mouseActive: boolean;
    dt: number;
    // seconds since the mode was selected
    time: number;
}

export interface SimContext {
    device: GPUDevice;
    format: GPUTextureFormat;
    numParticles: number;
    // [x_1, y_1, x_2, y_2 .... x_n, y_n], shared by all modes and copied to the GPU in CPU mode
    positions: Float32Array;
    // [v_x_1, v_y_1, v_x_2, v_y_2 .... v_x_n, v_y_n]
    velocities: Float32Array;
    particleBuffer: GPUBuffer;
    velocityBuffer: GPUBuffer;
}

export interface PhysicsMode {
    clearColor: GPUColor;
    // Puts the particles (and any mode state) back to the starting layout, on both CPU and GPU
    reset(): void;
    stepGpu(input: FrameInput): void;
    // Updates ctx.positions and ctx.velocities; the caller uploads them afterwards
    stepCpu(input: FrameInput): void;
    draw(pass: GPURenderPassEncoder): void;
}

export function wgslConstants(values: Record<string, number>, u32Names: string[] = []): string {
    return Object.entries(values)
        .map(([name, value]) => u32Names.includes(name)
            ? `const ${name}: u32 = ${value}u;`
            : `const ${name}: f32 = ${formatFloat(value)};`)
        .join("\n") + "\n";
}

export function formatFloat(value: number): string {
    const text = String(value);
    return /[.e]/.test(text) ? text : `${text}.0`;
}

export function uploadParticles(ctx: SimContext): void {
    const { device, positions, velocities } = ctx;
    device.queue.writeBuffer(ctx.particleBuffer, 0, positions.buffer, positions.byteOffset, positions.byteLength);
    device.queue.writeBuffer(ctx.velocityBuffer, 0, velocities.buffer, velocities.byteOffset, velocities.byteLength);
}

export function writeFloats(device: GPUDevice, buffer: GPUBuffer, data: Float32Array): void {
    device.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength);
}

export const workgroupsFor = (count: number) => Math.ceil(count / 64);

// GPUrenderPipeline controls vertex shader and fragment shader modules.
// Every mode draws one point per particle, with position at location 0 and velocity at location 1.
export function createParticleRenderPipeline(ctx: SimContext, module: GPUShaderModule, blend?: GPUBlendState): GPURenderPipeline {
    return ctx.device.createRenderPipeline({
        layout: ctx.device.createPipelineLayout({ bindGroupLayouts: [] }),
        vertex: {
            module,
            entryPoint: 'vertex_main',
            buffers: [{
                arrayStride: 2 * Float32Array.BYTES_PER_ELEMENT,
                attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }],
            }, {
                arrayStride: 2 * Float32Array.BYTES_PER_ELEMENT,
                attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x2' }],
            }],
        },
        fragment: {
            module,
            entryPoint: 'fragment_main',
            targets: [{ format: ctx.format, blend }],
        },
        primitive: {
            topology: 'point-list',
        },
    });
}

export function drawParticles(ctx: SimContext, pass: GPURenderPassEncoder, pipeline: GPURenderPipeline): void {
    pass.setPipeline(pipeline);
    pass.setVertexBuffer(0, ctx.particleBuffer);
    pass.setVertexBuffer(1, ctx.velocityBuffer);
    pass.draw(ctx.numParticles);
}
