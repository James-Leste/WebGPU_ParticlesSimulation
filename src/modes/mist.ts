// Mist mode: weightless particles drifting on slow, swirling air currents.
//
// The current is the curl of a few travelling sine waves, so it swirls without
// squeezing the mist together, plus a gentle pull toward the troughs of a second
// set of waves so the mist gathers into banks that roam around. Random gusts
// spread the banks out again, and the pointer stirs the air.
// stepMistCpu mirrors shaders/mist_compute.wgsl.

import mistCompute from "../shaders/mist_compute.wgsl";
import mistRender from "../shaders/mist_render.wgsl";
import {
    type FrameInput, type PhysicsMode, type SimContext,
    createParticleRenderPipeline, drawParticles, formatFloat, uploadParticles, wgslConstants, workgroupsFor, writeFloats,
} from "./common";

export const MIST = {
    FLOW_RESPONSE: 1.5,
    GATHER_STRENGTH: 1,
    // Strength of the random gusts that keep the mist from collapsing into the gathering troughs
    TURBULENCE: 0.13,
    STIR_RADIUS: 0.12,
    STIR_GRIP: 10,
    // Pointer speed at which the stir reaches half strength
    STIR_SPEED_REF: 1.5,
    STIR_PUSH: 2,
    BRIGHTNESS: 0.045,
} as const;

// [kx, ky, angular speed, amplitude, phase] for each travelling wave. Wave numbers are whole
// multiples of π, so the current repeats exactly across the canvas and mist that drifts off
// one edge comes back on the other without a seam.
type Wave = [number, number, number, number, number];
const wave = (nx: number, ny: number, speed: number, amp: number, phase: number): Wave =>
    [nx * Math.PI, ny * Math.PI, speed, amp, phase];
const SWIRL_WAVES: Wave[] = [
    wave(1, 1, 0.35, 0.034, 0),
    wave(-1, 2, -0.27, 0.022, 1.3),
    wave(2, -1, 0.3, 0.02, 2.9),
    wave(-3, -1, -0.42, 0.012, 4.1),
    wave(1, -3, 0.5, 0.01, 5.6),
];
const GATHER_WAVES: Wave[] = [
    wave(1, -1, 0.15, 0.006, 0.7),
    wave(-2, -1, -0.12, 0.004, 2.2),
    wave(1, 2, 0.1, 0.004, 3.8),
];

function waveTable(name: string, waves: Wave[]): string {
    const n = waves.length;
    const vectors = waves.map((w) => `vec4<f32>(${w.slice(0, 4).map(formatFloat).join(", ")})`).join(", ");
    const phases = waves.map((w) => formatFloat(w[4])).join(", ");
    return `const ${name}_COUNT: u32 = ${n}u;\n`
        + `var<private> ${name}: array<vec4<f32>, ${n}> = array<vec4<f32>, ${n}>(${vectors});\n`
        + `var<private> ${name}_PHASE: array<f32, ${n}> = array<f32, ${n}>(${phases});\n`;
}

// Written into a shared result instead of returning a new array: this runs for every particle every frame
const current = { x: 0, y: 0 };

function airCurrent(x: number, y: number, t: number): void {
    let ux = 0;
    let uy = 0;
    for (let k = 0; k < SWIRL_WAVES.length; k++) {
        const [kx, ky, w, amp, phase] = SWIRL_WAVES[k];
        const c = amp * Math.cos(kx * x + ky * y + w * t + phase);
        ux += c * ky;
        uy -= c * kx;
    }
    for (let k = 0; k < GATHER_WAVES.length; k++) {
        const [kx, ky, w, amp, phase] = GATHER_WAVES[k];
        const c = MIST.GATHER_STRENGTH * amp * Math.cos(kx * x + ky * y + w * t + phase);
        ux -= c * kx;
        uy -= c * ky;
    }
    current.x = ux;
    current.y = uy;
}

function stepMistCpu(ctx: SimContext, input: FrameInput): void {
    const { positions, velocities } = ctx;
    const dt = input.dt;
    const follow = 1 - Math.exp(-MIST.FLOW_RESPONSE * dt);
    const gust = Math.sqrt(3) * MIST.TURBULENCE * Math.sqrt(dt);
    const speed = Math.sqrt(input.mouseVelX * input.mouseVelX + input.mouseVelY * input.mouseVelY);
    const grip = speed * speed / (speed * speed + MIST.STIR_SPEED_REF * MIST.STIR_SPEED_REF) * (1 - Math.exp(-MIST.STIR_GRIP * dt));

    for (let i = 0; i < ctx.numParticles; i++) {
        const ix = i * 2;
        const iy = ix + 1;
        let x = positions[ix];
        let y = positions[iy];
        let vx = velocities[ix];
        let vy = velocities[iy];

        airCurrent(x, y, input.time);
        vx += (current.x - vx) * follow + (Math.random() * 2 - 1) * gust;
        vy += (current.y - vy) * follow + (Math.random() * 2 - 1) * gust;

        if (input.mouseActive) {
            const ox = x - input.mouseX;
            const oy = y - input.mouseY;
            const dist = Math.sqrt(ox * ox + oy * oy);
            if (dist < MIST.STIR_RADIUS) {
                const falloff = (1 - dist / MIST.STIR_RADIUS) * (1 - dist / MIST.STIR_RADIUS);
                vx += (input.mouseVelX - vx) * falloff * grip;
                vy += (input.mouseVelY - vy) * falloff * grip;
                const push = speed * MIST.STIR_PUSH * falloff * dt / Math.max(dist, 1e-4);
                vx += ox * push;
                vy += oy * push;
            }
        }

        x += vx * dt;
        y += vy * dt;
        if (x > 1) x -= 2;
        if (x < -1) x += 2;
        if (y > 1) y -= 2;
        if (y < -1) y += 2;

        positions[ix] = x;
        positions[iy] = y;
        velocities[ix] = vx;
        velocities[iy] = vy;
    }
}

export function createMistMode(ctx: SimContext): PhysicsMode {
    const { device, numParticles } = ctx;

    const constants = wgslConstants(MIST) + waveTable("SWIRL", SWIRL_WAVES) + waveTable("GATHER", GATHER_WAVES);
    const computeModule = device.createShaderModule({ code: constants + mistCompute });
    const renderModule = device.createShaderModule({ code: constants + mistRender });

    // Pointer, time step, time and a per-frame random seed; matches Params in mist_compute.wgsl
    const params = new Float32Array(8);
    const paramsBuffer = device.createBuffer({
        label: "mistParamsBuffer",
        size: params.byteLength,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const computePipeline = device.createComputePipeline({
        layout: 'auto',
        compute: { module: computeModule, entryPoint: 'main' },
    });
    const bindGroup = device.createBindGroup({
        layout: computePipeline.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: { buffer: ctx.particleBuffer } },
            { binding: 1, resource: { buffer: ctx.velocityBuffer } },
            { binding: 2, resource: { buffer: paramsBuffer } },
        ],
    });
    // Additive blending: overlapping particles add up, so dense mist glows brighter
    const renderPipeline = createParticleRenderPipeline(ctx, renderModule, {
        color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
        alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
    });

    return {
        clearColor: { r: 0.015, g: 0.02, b: 0.035, a: 1 },

        reset() {
            const { positions, velocities } = ctx;
            for (let i = 0; i < positions.length; i++) {
                positions[i] = Math.random() * 2 - 1;
            }
            velocities.fill(0);
            uploadParticles(ctx);
        },

        stepCpu(input) {
            stepMistCpu(ctx, input);
        },

        stepGpu(input) {
            params.set([
                input.mouseX, input.mouseY,
                input.mouseVelX, input.mouseVelY,
                input.dt, input.time,
                input.mouseActive ? 1 : 0, Math.random(),
            ]);
            writeFloats(device, paramsBuffer, params);

            const commandEncoder = device.createCommandEncoder();
            const passEncoder = commandEncoder.beginComputePass();
            passEncoder.setPipeline(computePipeline);
            passEncoder.setBindGroup(0, bindGroup);
            passEncoder.dispatchWorkgroups(workgroupsFor(numParticles));
            passEncoder.end();
            device.queue.submit([commandEncoder.finish()]);
        },

        draw(pass) {
            drawParticles(ctx, pass, renderPipeline);
        },
    };
}
