// Water mode. WATER is injected into the WGSL shaders as constants, and
// stepWaterCpu mirrors shaders/water_compute.wgsl, so the CPU and GPU
// processors behave the same.
//
// The pool surface is a 1D wave field (one height per column) that the pointer
// and falling particles disturb. Particles fall under gravity while airborne;
// under water each one holds its share of the column depth, so the whole column
// rises and falls with the wave above it.

import waterCompute from "../shaders/water_compute.wgsl";
import waterRender from "../shaders/water_render.wgsl";
import {
    type FrameInput, type PhysicsMode, type SimContext,
    createParticleRenderPipeline, drawParticles, uploadParticles, wgslConstants, workgroupsFor, writeFloats,
} from "./common";

const COLS = 400;

export const WATER = {
    COLS,
    COLUMN_WIDTH: 2 / COLS,
    FLOOR: -1,
    REST_LEVEL: -0.2,
    GRAVITY: 2.5,

    // Surface waves. WAVE_RESTORE makes ripples disperse into rings of crests like a real pebble drop.
    WAVE_SPEED: 0.6,
    WAVE_RESTORE: 30,
    WAVE_DAMPING: 0.8,
    // The explicit wave step is only stable while WAVE_SPEED * wave_dt / COLUMN_WIDTH stays below 1.
    WAVE_SUBSTEPS: 6,
    MAX_WAVE: 0.35,

    // Particles under water
    SURFACE_MARGIN: 0.01,
    DEPTH_FOLLOW: 30,
    MAX_FOLLOW_SPEED: 1.5,
    WATER_RESPONSE: 25,
    // Pulls displaced particles back sideways so cavities left by the pointer close within about half a second
    HOME_STIFFNESS: 40,
    WATER_DRAG: 10,
    SURFACE_LAYER: 0.08,
    SLOPE_PUSH: 1.5,
    AIR_DRAG: 0.3,
    WALL_BOUNCE: 0.3,

    // Pointer
    MOUSE_RADIUS: 0.07,
    MOUSE_SPEED_REF: 0.3,
    MOUSE_GRIP: 20,
    MOUSE_PUSH: 6,
    PEBBLE_STRENGTH: 1.5,
    PEBBLE_WAKE: 0.5,

    // Particles falling back in
    SPLASH_COUPLING: 0.8,
    SPLASH_MIN_SPEED: 0.5,
    MAX_SPLASH_SPEED: 4,
    SPLASH_FIXED_POINT: 1000000,
    ENTRY_DAMPING: 0.4,

    // Rendering
    FOAM_SPEED: 0.6,
    FOAM_FULL_SPEED: 2.5,
} as const;

export interface WaterState {
    // [x_1, y_1, x_2, y_2 .... x_n, y_n]
    positions: Float32Array;
    // [v_x_1, v_y_1, v_x_2, v_y_2 .... v_x_n, v_y_n]
    velocities: Float32Array;
    // [home_x_1, depth_1, ...]: depth is the particle's share of its column, 0 at the floor and 1 at the surface
    rest: Float32Array;
    height: Float32Array;
    heightVel: Float32Array;
    splash: Float32Array;
}

export interface WaterParams {
    mouseX: number;
    mouseY: number;
    mouseVelX: number;
    mouseVelY: number;
    dt: number;
    mouseActive: boolean;
    splashWeight: number;
}

export function resetWaterState(state: WaterState): void {
    const { positions, velocities, rest } = state;
    const numParticles = positions.length / 2;
    for (let i = 0; i < numParticles; i++) {
        const homeX = Math.random() * 2 - 1;
        // Start scattered over the whole canvas so the pool fills up under gravity
        positions[i * 2] = homeX;
        positions[i * 2 + 1] = Math.random() * 2 - 1;
        rest[i * 2] = homeX;
        rest[i * 2 + 1] = Math.random();
    }
    velocities.fill(0);
    state.height.fill(0);
    state.heightVel.fill(0);
    state.splash.fill(0);
}

// Matches the Params struct in water_compute.wgsl
export function packParams(params: WaterParams): Float32Array {
    return new Float32Array([
        params.mouseX,
        params.mouseY,
        params.mouseVelX,
        params.mouseVelY,
        params.dt,
        params.dt / WATER.WAVE_SUBSTEPS,
        params.mouseActive ? 1 : 0,
        params.splashWeight,
    ]);
}

const clamp = (value: number, min: number, max: number) => Math.min(Math.max(value, min), max);

const columnX = (c: number) => -1 + (c + 0.5) * WATER.COLUMN_WIDTH;

const columnOf = (x: number) => Math.floor(clamp((x + 1) / WATER.COLUMN_WIDTH, 0, COLS - 1));

function surfaceAt(height: Float32Array, x: number): number {
    const fx = clamp((x + 1) / WATER.COLUMN_WIDTH - 0.5, 0, COLS - 1);
    const c0 = Math.floor(fx);
    const c1 = Math.min(c0 + 1, COLS - 1);
    return WATER.REST_LEVEL + height[c0] + (height[c1] - height[c0]) * (fx - c0);
}

function surfaceSlope(height: Float32Array, x: number): number {
    const c0 = Math.min(columnOf(x), COLS - 2);
    return (height[c0 + 1] - height[c0]) / WATER.COLUMN_WIDTH;
}

export function stepWaterCpu(state: WaterState, params: WaterParams): void {
    const W = WATER;
    const { positions, velocities, rest, height, heightVel, splash } = state;
    const dt = params.dt;
    const speed = Math.sqrt(params.mouseVelX * params.mouseVelX + params.mouseVelY * params.mouseVelY);

    // apply_forcing
    for (let c = 0; c < COLS; c++) {
        let hv = heightVel[c] + splash[c];
        splash[c] = 0;
        if (params.mouseActive) {
            const dx = columnX(c) - params.mouseX;
            const dy = W.REST_LEVEL + height[c] - params.mouseY;
            const contact = Math.exp(-(dx * dx + dy * dy) / (W.MOUSE_RADIUS * W.MOUSE_RADIUS));
            hv += contact * speed * (params.mouseVelY - Math.abs(params.mouseVelX) * W.PEBBLE_WAKE) * W.PEBBLE_STRENGTH * dt;
        }
        heightVel[c] = hv;
    }

    // wave_velocity / wave_height
    const waveDt = dt / W.WAVE_SUBSTEPS;
    const waveDamp = Math.exp(-W.WAVE_DAMPING * waveDt);
    for (let step = 0; step < W.WAVE_SUBSTEPS; step++) {
        for (let c = 0; c < COLS; c++) {
            const h = height[c];
            const left = height[Math.max(c - 1, 0)];
            const right = height[Math.min(c + 1, COLS - 1)];
            const laplacian = (left + right - 2 * h) / (W.COLUMN_WIDTH * W.COLUMN_WIDTH);
            const accel = W.WAVE_SPEED * W.WAVE_SPEED * laplacian - W.WAVE_RESTORE * h;
            heightVel[c] = (heightVel[c] + accel * waveDt) * waveDamp;
        }
        for (let c = 0; c < COLS; c++) {
            height[c] = clamp(height[c] + heightVel[c] * waveDt, -W.MAX_WAVE, W.MAX_WAVE);
        }
    }

    // update_particles
    const airDamp = Math.exp(-W.AIR_DRAG * dt);
    const waterDamp = Math.exp(-W.WATER_DRAG * dt);
    const response = 1 - Math.exp(-W.WATER_RESPONSE * dt);
    const grip = speed / (speed + W.MOUSE_SPEED_REF) * (1 - Math.exp(-W.MOUSE_GRIP * dt));
    const numParticles = positions.length / 2;

    for (let i = 0; i < numParticles; i++) {
        const ix = i * 2;
        const iy = ix + 1;
        let x = positions[ix];
        let y = positions[iy];
        let vx = velocities[ix];
        let vy = velocities[iy];

        const surface = surfaceAt(height, x);
        const airborne = y > surface + W.SURFACE_MARGIN;
        if (airborne) {
            vy -= W.GRAVITY * dt;
            vx *= airDamp;
            vy *= airDamp;
        } else {
            const targetY = W.FLOOR + (surface - W.FLOOR) * rest[iy];
            const follow = clamp((targetY - y) * W.DEPTH_FOLLOW, -W.MAX_FOLLOW_SPEED, W.MAX_FOLLOW_SPEED);
            vy += (follow - vy) * response;
            const nearSurface = Math.exp((y - surface) / W.SURFACE_LAYER);
            vx += ((rest[ix] - x) * W.HOME_STIFFNESS - surfaceSlope(height, x) * W.SLOPE_PUSH * nearSurface) * dt;
            vx *= waterDamp;
        }

        if (params.mouseActive) {
            const ox = x - params.mouseX;
            const oy = y - params.mouseY;
            const dist = Math.sqrt(ox * ox + oy * oy);
            if (dist < W.MOUSE_RADIUS) {
                const falloff = (1 - dist / W.MOUSE_RADIUS) * (1 - dist / W.MOUSE_RADIUS);
                const pull = falloff * grip;
                vx += (params.mouseVelX - vx) * pull;
                vy += (params.mouseVelY - vy) * pull;
                const push = speed * W.MOUSE_PUSH * falloff * dt / Math.max(dist, 1e-4);
                vx += ox * push;
                vy += oy * push;
            }
        }

        x += vx * dt;
        y += vy * dt;
        if (x < -1) { x = -1; vx = Math.abs(vx) * W.WALL_BOUNCE; }
        if (x > 1) { x = 1; vx = -Math.abs(vx) * W.WALL_BOUNCE; }
        if (y < W.FLOOR) { y = W.FLOOR; vy = Math.abs(vy) * W.WALL_BOUNCE; }

        if (airborne && y < surfaceAt(height, x) && vy < -W.SPLASH_MIN_SPEED) {
            splash[columnOf(x)] += Math.max(vy, -W.MAX_SPLASH_SPEED) * params.splashWeight;
            vy *= W.ENTRY_DAMPING;
        }

        positions[ix] = x;
        positions[iy] = y;
        velocities[ix] = vx;
        velocities[iy] = vy;
    }
}

export function createWaterMode(ctx: SimContext): PhysicsMode {
    const { device, numParticles } = ctx;

    // Shared water constants are prepended to both shaders
    const constants = wgslConstants(WATER, ["COLS"]);
    const computeModule = device.createShaderModule({ code: constants + waterCompute });
    const renderModule = device.createShaderModule({ code: constants + waterRender });

    const state: WaterState = {
        positions: ctx.positions,
        velocities: ctx.velocities,
        rest: new Float32Array(numParticles * 2),
        height: new Float32Array(COLS),
        heightVel: new Float32Array(COLS),
        splash: new Float32Array(COLS),
    };
    // Spread the splash strength over the particles in a column so it doesn't depend on numParticles
    const splashWeight = WATER.SPLASH_COUPLING * COLS / numParticles;

    // Buffer for particle rest positions (home x, share of the column depth)
    const restBuffer = device.createBuffer({
        label: "restBuffer",
        size: state.rest.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    // Buffers for the water surface: displacement and vertical speed per column,
    // plus splash impulses from particles falling back in
    const heightBuffer = device.createBuffer({
        label: "heightBuffer",
        size: state.height.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const heightVelocityBuffer = device.createBuffer({
        label: "heightVelocityBuffer",
        size: state.heightVel.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const splashBuffer = device.createBuffer({
        label: "splashBuffer",
        size: COLS * Int32Array.BYTES_PER_ELEMENT,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    // Buffer for per-frame parameters (pointer position and velocity, time step)
    const paramsBuffer = device.createBuffer({
        label: "waterParamsBuffer",
        size: 8 * Float32Array.BYTES_PER_ELEMENT,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // GPUbindGroupLayout is a template for GPUbindGroup

    // It defines the structure and purpose of related GPU resources such as
    // buffers that will be used in a pipeline
    const bindGroupLayout = device.createBindGroupLayout({
        entries: [
            {
                binding: 0,
                visibility: GPUShaderStage.COMPUTE,
                buffer: {
                    type: 'storage',
                    minBindingSize: ctx.positions.byteLength,
                }
            },
            {
                binding: 1,
                visibility: GPUShaderStage.COMPUTE,
                buffer: {
                    type: 'storage',
                    minBindingSize: ctx.velocities.byteLength,
                }
            },
            {
                binding: 2,
                visibility: GPUShaderStage.COMPUTE,
                buffer: {
                    type: 'read-only-storage',
                    minBindingSize: state.rest.byteLength
                }
            },
            { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }]
    });

    // GPUPipelineLayout defines how GPUbindGroupLayout be used by pipelines
    // use GPUbindGroupLayout as template
    const computePipelineLayout: GPUPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
    // GPUComputePipeline controls compute shader module
    // One pipeline per entry point; they all share the bind group layout
    const createComputePipeline = (entryPoint: string): GPUComputePipeline => device.createComputePipeline({
        layout: computePipelineLayout,
        compute: {
            module: computeModule,
            entryPoint: entryPoint
        }
    });
    const forcingPipeline = createComputePipeline('apply_forcing');
    const waveVelocityPipeline = createComputePipeline('wave_velocity');
    const waveHeightPipeline = createComputePipeline('wave_height');
    const particlePipeline = createComputePipeline('update_particles');

    const renderPipeline = createParticleRenderPipeline(ctx, renderModule);

    const bindGroup: GPUBindGroup = device.createBindGroup({
        layout: bindGroupLayout,
        entries: [
            { binding: 0, resource: { buffer: ctx.particleBuffer } },
            { binding: 1, resource: { buffer: ctx.velocityBuffer } },
            { binding: 2, resource: { buffer: restBuffer } },
            { binding: 3, resource: { buffer: heightBuffer } },
            { binding: 4, resource: { buffer: heightVelocityBuffer } },
            { binding: 5, resource: { buffer: splashBuffer } },
            { binding: 6, resource: { buffer: paramsBuffer } }]
    });

    const toParams = (input: FrameInput): WaterParams => ({ ...input, splashWeight });

    return {
        clearColor: { r: 0, g: 0, b: 0, a: 1 },

        reset() {
            resetWaterState(state);
            uploadParticles(ctx);
            writeFloats(device, restBuffer, state.rest);
            writeFloats(device, heightBuffer, state.height);
            writeFloats(device, heightVelocityBuffer, state.heightVel);
            device.queue.writeBuffer(splashBuffer, 0, new Int32Array(COLS));
        },

        stepCpu(input) {
            stepWaterCpu(state, toParams(input));
        },

        stepGpu(input) {
            writeFloats(device, paramsBuffer, packParams(toParams(input)));

            const columnWorkgroups = workgroupsFor(COLS);
            const commandEncoder = device.createCommandEncoder();
            const passEncoder = commandEncoder.beginComputePass();
            passEncoder.setBindGroup(0, bindGroup);
            // Surface first: pointer and splash impulses, then several short wave steps
            passEncoder.setPipeline(forcingPipeline);
            passEncoder.dispatchWorkgroups(columnWorkgroups);
            for (let step = 0; step < WATER.WAVE_SUBSTEPS; step++) {
                passEncoder.setPipeline(waveVelocityPipeline);
                passEncoder.dispatchWorkgroups(columnWorkgroups);
                passEncoder.setPipeline(waveHeightPipeline);
                passEncoder.dispatchWorkgroups(columnWorkgroups);
            }
            // Then the particles, which follow the new surface
            passEncoder.setPipeline(particlePipeline);
            passEncoder.dispatchWorkgroups(workgroupsFor(numParticles));
            passEncoder.end();
            device.queue.submit([commandEncoder.finish()]);
        },

        draw(pass) {
            drawParticles(ctx, pass, renderPipeline);
        },
    };
}
