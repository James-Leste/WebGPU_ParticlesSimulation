// Ice mode: a top-down view of a cube sliding on a frosty ice rink.
//
// The cube is one rigid body, so it is simulated on the CPU for both processors.
// The particles do the rest: the last CUBE_GRID² particles draw the cube, and the
// others are frost on the ice that the cube and the pointer scrape aside.
// stepFrostCpu mirrors shaders/ice_compute.wgsl.

import iceCommon from "../shaders/ice_common.wgsl";
import iceCompute from "../shaders/ice_compute.wgsl";
import iceRender from "../shaders/ice_render.wgsl";
import {
    type FrameInput, type PhysicsMode, type SimContext,
    createParticleRenderPipeline, drawParticles, uploadParticles, wgslConstants, workgroupsFor, writeFloats,
} from "./common";

export const ICE = {
    CUBE_HALF: 0.12,
    CUBE_GRID: 200,
    RINK_HALF: 1,

    // Kinetic friction on ice (μ·g), applied across the cube's footprint so that sliding
    // and spinning slow each other down the way they do for a real block or puck
    ICE_FRICTION: 0.3,
    AIR_DRAG: 0.05,
    // Boards around the rink: bounce, and the grip that turns a glancing hit into spin
    WALL_RESTITUTION: 0.6,
    WALL_FRICTION: 0.25,
    // The pointer hits like a round bat of this radius
    POINTER_RADIUS: 0.03,
    POINTER_RESTITUTION: 0.6,
    POINTER_FRICTION: 0.3,
    MAX_CUBE_SPEED: 8,
    // Small steps keep fast hits from tunnelling through the cube or the walls
    PHYSICS_SUBSTEPS: 8,

    // Frost
    FROST_DRAG: 4,
    FROST_CARRY: 0.6,
    FROST_SPRAY: 0.3,
    FROST_BOUNCE: 0.3,
    EDGE_GAP: 0.002,
    SWEEP_RADIUS: 0.04,
    SWEEP_GRIP: 15,
    SWEEP_SPEED_REF: 0.3,
} as const;

const CUBE_COUNT = ICE.CUBE_GRID * ICE.CUBE_GRID;
const CUBE_MASS = 1;
// Uniform square slab spinning about its centre
const CUBE_INERTIA = CUBE_MASS * (2 * ICE.CUBE_HALF) ** 2 / 6;
// Below this contact speed, friction fades out instead of flipping direction every step
const FRICTION_EPS = 0.002;
const FRICTION_GRID = 6;
const FRICTION_SAMPLES: [number, number][] = [];
for (let gy = 0; gy < FRICTION_GRID; gy++) {
    for (let gx = 0; gx < FRICTION_GRID; gx++) {
        FRICTION_SAMPLES.push([
            ((gx + 0.5) / FRICTION_GRID * 2 - 1) * ICE.CUBE_HALF,
            ((gy + 0.5) / FRICTION_GRID * 2 - 1) * ICE.CUBE_HALF,
        ]);
    }
}
const CORNERS: [number, number][] = [[-1, -1], [1, -1], [1, 1], [-1, 1]];

export interface Cube {
    x: number;
    y: number;
    angle: number;
    vx: number;
    vy: number;
    omega: number;
}

const clamp = (value: number, min: number, max: number) => Math.min(Math.max(value, min), max);

function applyImpulse(cube: Cube, rx: number, ry: number, jx: number, jy: number): void {
    cube.vx += jx / CUBE_MASS;
    cube.vy += jy / CUBE_MASS;
    cube.omega += (rx * jy - ry * jx) / CUBE_INERTIA;
}

// Collision at offset r from the cube's centre against an immovable body moving at (otherVx, otherVy).
// n is the contact normal pointing into the cube.
function resolveContact(
    cube: Cube, rx: number, ry: number, nx: number, ny: number,
    otherVx: number, otherVy: number, restitution: number, friction: number,
): void {
    const vx = cube.vx - cube.omega * ry - otherVx;
    const vy = cube.vy + cube.omega * rx - otherVy;
    const vn = vx * nx + vy * ny;
    if (vn >= 0) {
        return;
    }

    const rn = rx * ny - ry * nx;
    const j = -(1 + restitution) * vn / (1 / CUBE_MASS + rn * rn / CUBE_INERTIA);
    applyImpulse(cube, rx, ry, j * nx, j * ny);

    // Coulomb friction along the contact; this is what makes the cube spin off a wall
    let tx = vx - vn * nx;
    let ty = vy - vn * ny;
    const slip = Math.sqrt(tx * tx + ty * ty);
    if (slip < 1e-9) {
        return;
    }
    tx /= slip;
    ty /= slip;
    const rt = rx * ty - ry * tx;
    const jt = Math.min(friction * j, slip / (1 / CUBE_MASS + rt * rt / CUBE_INERTIA));
    applyImpulse(cube, rx, ry, -jt * tx, -jt * ty);
}

function applyIceFriction(cube: Cube, dt: number): void {
    const c = Math.cos(cube.angle);
    const s = Math.sin(cube.angle);
    const perSample = ICE.ICE_FRICTION * CUBE_MASS / FRICTION_SAMPLES.length;
    let fx = 0;
    let fy = 0;
    let torque = 0;
    for (const [lx, ly] of FRICTION_SAMPLES) {
        const rx = c * lx - s * ly;
        const ry = s * lx + c * ly;
        const px = cube.vx - cube.omega * ry;
        const py = cube.vy + cube.omega * rx;
        const speed = Math.max(Math.sqrt(px * px + py * py), FRICTION_EPS);
        const sx = -px / speed * perSample;
        const sy = -py / speed * perSample;
        fx += sx;
        fy += sy;
        torque += rx * sy - ry * sx;
    }
    const drag = Math.exp(-ICE.AIR_DRAG * dt);
    cube.vx = (cube.vx + fx / CUBE_MASS * dt) * drag;
    cube.vy = (cube.vy + fy / CUBE_MASS * dt) * drag;
    cube.omega = (cube.omega + torque / CUBE_INERTIA * dt) * drag;
}

function hitWithPointer(cube: Cube, px: number, py: number, pvx: number, pvy: number): void {
    const a = ICE.CUBE_HALF;
    const c = Math.cos(cube.angle);
    const s = Math.sin(cube.angle);
    // pointer centre in the cube's frame
    const dx = px - cube.x;
    const dy = py - cube.y;
    const qx = c * dx + s * dy;
    const qy = -s * dx + c * dy;

    const contactX0 = clamp(qx, -a, a);
    const contactY0 = clamp(qy, -a, a);
    const ox = qx - contactX0;
    const oy = qy - contactY0;
    const dist = Math.sqrt(ox * ox + oy * oy);

    let nlx: number, nly: number, contactX: number, contactY: number, depth: number;
    if (dist > 1e-9) {
        if (dist >= ICE.POINTER_RADIUS) {
            return;
        }
        nlx = ox / dist;
        nly = oy / dist;
        contactX = contactX0;
        contactY = contactY0;
        depth = ICE.POINTER_RADIUS - dist;
    } else if (a - Math.abs(qx) < a - Math.abs(qy)) {
        // Pointer centre ended up inside the cube: push it out through the nearest face
        nlx = qx >= 0 ? 1 : -1;
        nly = 0;
        contactX = nlx * a;
        contactY = qy;
        depth = a - Math.abs(qx) + ICE.POINTER_RADIUS;
    } else {
        nlx = 0;
        nly = qy >= 0 ? 1 : -1;
        contactX = qx;
        contactY = nly * a;
        depth = a - Math.abs(qy) + ICE.POINTER_RADIUS;
    }

    const nx = -(c * nlx - s * nly);
    const ny = -(s * nlx + c * nly);
    const rx = c * contactX - s * contactY;
    const ry = s * contactX + c * contactY;
    resolveContact(cube, rx, ry, nx, ny, pvx, pvy, ICE.POINTER_RESTITUTION, ICE.POINTER_FRICTION);
    cube.x += nx * depth;
    cube.y += ny * depth;
}

// Normals pointing back into the rink
const WALL_NORMALS: [number, number][] = [[1, 0], [-1, 0], [0, 1], [0, -1]];

function collideWithWalls(cube: Cube): void {
    for (const [nx, ny] of WALL_NORMALS) {
        const c = Math.cos(cube.angle);
        const s = Math.sin(cube.angle);
        // When a face lies flat against the wall both of its corners touch at once. Resolving
        // them one after the other would twist the cube, so hit at their depth-weighted centre.
        let totalDepth = 0;
        let maxDepth = 0;
        let rx = 0;
        let ry = 0;
        for (const [cx, cy] of CORNERS) {
            const lx = cx * ICE.CUBE_HALF;
            const ly = cy * ICE.CUBE_HALF;
            const cornerX = c * lx - s * ly;
            const cornerY = s * lx + c * ly;
            const depth = -ICE.RINK_HALF - ((cube.x + cornerX) * nx + (cube.y + cornerY) * ny);
            if (depth > 0) {
                rx += cornerX * depth;
                ry += cornerY * depth;
                totalDepth += depth;
                maxDepth = Math.max(maxDepth, depth);
            }
        }
        if (totalDepth > 0) {
            resolveContact(cube, rx / totalDepth, ry / totalDepth, nx, ny, 0, 0, ICE.WALL_RESTITUTION, ICE.WALL_FRICTION);
            cube.x += nx * maxDepth;
            cube.y += ny * maxDepth;
        }
    }
}

export function stepCube(cube: Cube, input: FrameInput): void {
    const steps = ICE.PHYSICS_SUBSTEPS;
    const dt = input.dt / steps;
    for (let step = 1; step <= steps; step++) {
        applyIceFriction(cube, dt);
        cube.x += cube.vx * dt;
        cube.y += cube.vy * dt;
        cube.angle += cube.omega * dt;

        if (input.mouseActive) {
            // Sweep the pointer along its path this frame so a quick swing can't skip past the cube
            const t = step / steps;
            const px = input.prevMouseX + (input.mouseX - input.prevMouseX) * t;
            const py = input.prevMouseY + (input.mouseY - input.prevMouseY) * t;
            hitWithPointer(cube, px, py, input.mouseVelX, input.mouseVelY);
        }
        collideWithWalls(cube);

        const speed = Math.sqrt(cube.vx * cube.vx + cube.vy * cube.vy);
        if (speed > ICE.MAX_CUBE_SPEED) {
            cube.vx *= ICE.MAX_CUBE_SPEED / speed;
            cube.vy *= ICE.MAX_CUBE_SPEED / speed;
        }
    }
    // Keep the angle small so float32 on the GPU doesn't lose precision during long spins
    cube.angle %= 2 * Math.PI;
}

function stepFrostCpu(ctx: SimContext, cube: Cube, input: FrameInput): void {
    const { positions, velocities } = ctx;
    const frostCount = ctx.numParticles - CUBE_COUNT;
    const a = ICE.CUBE_HALF;
    const B = ICE.RINK_HALF;
    const dt = input.dt;
    const c = Math.cos(cube.angle);
    const s = Math.sin(cube.angle);
    const drag = Math.exp(-ICE.FROST_DRAG * dt);
    const pointerSpeed = Math.sqrt(input.mouseVelX * input.mouseVelX + input.mouseVelY * input.mouseVelY);
    const grip = pointerSpeed / (pointerSpeed + ICE.SWEEP_SPEED_REF) * (1 - Math.exp(-ICE.SWEEP_GRIP * dt));

    for (let i = 0; i < frostCount; i++) {
        const ix = i * 2;
        const iy = ix + 1;
        let x = positions[ix];
        let y = positions[iy];
        let vx = velocities[ix] * drag;
        let vy = velocities[iy] * drag;

        if (input.mouseActive) {
            const ox = x - input.mouseX;
            const oy = y - input.mouseY;
            const dist = Math.sqrt(ox * ox + oy * oy);
            if (dist < ICE.SWEEP_RADIUS) {
                const falloff = (1 - dist / ICE.SWEEP_RADIUS) * (1 - dist / ICE.SWEEP_RADIUS);
                vx += (input.mouseVelX - vx) * falloff * grip;
                vy += (input.mouseVelY - vy) * falloff * grip;
            }
        }

        x += vx * dt;
        y += vy * dt;

        const dx = x - cube.x;
        const dy = y - cube.y;
        let qx = c * dx + s * dy;
        let qy = -s * dx + c * dy;
        if (Math.abs(qx) < a && Math.abs(qy) < a) {
            let nlx = 0;
            let nly = 0;
            if (a - Math.abs(qx) < a - Math.abs(qy)) {
                nlx = qx >= 0 ? 1 : -1;
                qx = nlx * (a + ICE.EDGE_GAP);
            } else {
                nly = qy >= 0 ? 1 : -1;
                qy = nly * (a + ICE.EDGE_GAP);
            }
            const rx = c * qx - s * qy;
            const ry = s * qx + c * qy;
            x = cube.x + rx;
            y = cube.y + ry;
            const pvx = cube.vx - cube.omega * ry;
            const pvy = cube.vy + cube.omega * rx;
            const pointSpeed = Math.sqrt(pvx * pvx + pvy * pvy);
            vx = pvx * ICE.FROST_CARRY + (c * nlx - s * nly) * pointSpeed * ICE.FROST_SPRAY;
            vy = pvy * ICE.FROST_CARRY + (s * nlx + c * nly) * pointSpeed * ICE.FROST_SPRAY;
        }

        if (Math.abs(x) > B) {
            x = clamp(x, -B, B);
            vx = -vx * ICE.FROST_BOUNCE;
        }
        if (Math.abs(y) > B) {
            y = clamp(y, -B, B);
            vy = -vy * ICE.FROST_BOUNCE;
        }

        positions[ix] = x;
        positions[iy] = y;
        velocities[ix] = vx;
        velocities[iy] = vy;
    }

    placeCubeParticles(ctx, cube);
}

function placeCubeParticles(ctx: SimContext, cube: Cube): void {
    const { positions, velocities } = ctx;
    const frostCount = ctx.numParticles - CUBE_COUNT;
    const c = Math.cos(cube.angle);
    const s = Math.sin(cube.angle);
    for (let j = 0; j < CUBE_COUNT; j++) {
        const lx = (((j % ICE.CUBE_GRID) + 0.5) / ICE.CUBE_GRID * 2 - 1) * ICE.CUBE_HALF;
        const ly = ((Math.floor(j / ICE.CUBE_GRID) + 0.5) / ICE.CUBE_GRID * 2 - 1) * ICE.CUBE_HALF;
        const rx = c * lx - s * ly;
        const ry = s * lx + c * ly;
        const k = (frostCount + j) * 2;
        positions[k] = cube.x + rx;
        positions[k + 1] = cube.y + ry;
        velocities[k] = cube.vx - cube.omega * ry;
        velocities[k + 1] = cube.vy + cube.omega * rx;
    }
}

export function createIceMode(ctx: SimContext): PhysicsMode {
    const { device, numParticles } = ctx;
    const frostCount = numParticles - CUBE_COUNT;

    const constants = wgslConstants({ ...ICE, FROST_COUNT: frostCount }, ["CUBE_GRID", "FROST_COUNT"]) + iceCommon;
    const computeModule = device.createShaderModule({ code: constants + iceCompute });
    const renderModule = device.createShaderModule({ code: constants + iceRender });

    const cube: Cube = { x: 0, y: 0, angle: 0, vx: 0, vy: 0, omega: 0 };

    // Cube pose and motion, pointer, time step; matches Params in ice_compute.wgsl
    const params = new Float32Array(12);
    const paramsBuffer = device.createBuffer({
        label: "iceParamsBuffer",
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
    const renderPipeline = createParticleRenderPipeline(ctx, renderModule);

    return {
        clearColor: { r: 0.02, g: 0.06, b: 0.1, a: 1 },

        reset() {
            Object.assign(cube, { x: 0, y: 0, angle: 0.3, vx: 0, vy: 0, omega: 0 });
            const { positions, velocities } = ctx;
            // Frost everywhere except under the cube
            const clearance = ICE.CUBE_HALF * Math.SQRT2;
            for (let i = 0; i < frostCount; i++) {
                let x: number, y: number;
                do {
                    x = (Math.random() * 2 - 1) * ICE.RINK_HALF;
                    y = (Math.random() * 2 - 1) * ICE.RINK_HALF;
                } while (x * x + y * y < clearance * clearance);
                positions[i * 2] = x;
                positions[i * 2 + 1] = y;
            }
            velocities.fill(0);
            placeCubeParticles(ctx, cube);
            uploadParticles(ctx);
        },

        stepCpu(input) {
            stepCube(cube, input);
            stepFrostCpu(ctx, cube, input);
        },

        stepGpu(input) {
            stepCube(cube, input);
            params.set([
                cube.x, cube.y, cube.angle, cube.omega,
                cube.vx, cube.vy,
                input.mouseX, input.mouseY,
                input.mouseVelX, input.mouseVelY,
                input.dt, input.mouseActive ? 1 : 0,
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
