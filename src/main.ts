// This function initializes WebGPU and sets up the particle system.
// The physics for each mode lives in src/modes.
import "./style.css";
import { type FrameInput, type PhysicsMode, type SimContext, uploadParticles } from "./modes/common";
import { createIceMode } from "./modes/ice";
import { createMistMode } from "./modes/mist";
import { createWaterMode } from "./modes/water";
// HTML element for presenting X, Y axis value of mouse
const x_axis : HTMLElement = <HTMLElement>document.getElementById("x-axis");
const y_axis : HTMLElement = <HTMLElement>document.getElementById("y-axis");

// Processor label
const processor : HTMLElement = <HTMLElement>document.getElementById("processor");
// frame rate label
const framerate : HTMLElement = <HTMLElement>document.getElementById("framerate");
// hardware selection bar
const hardwareElement : HTMLElement = <HTMLElement>document.getElementById("hardware-select");
// physics mode selection bar, and the hint explaining how to interact with the current mode
const physicsElement : HTMLSelectElement = <HTMLSelectElement>document.getElementById("physics-select");
const physicsHint : HTMLElement = <HTMLElement>document.getElementById("physics-hint");
//const particleNumELement : HTMLInputElement = <HTMLInputElement> document.getElementById("slider");
//const particleNumStringElement : HTMLElement = <HTMLElement> document.getElementById("sliderValue");
// Pointer position in clip space (y up), and its velocity measured between frames
const pointer = { x: 0, y: 0, active: false };
let lastPointer = { ...pointer };
let pointerVelX = 0;
let pointerVelY = 0;
// Longer frames (e.g. after a tab switch) are slowed down so the simulation stays stable
const MAX_DT = 1 / 30;
// Caps the jump when the pointer re-enters the canvas far from where it left
const MAX_POINTER_SPEED = 15;

// data for calculating framerate
let lastFrameTime = 0;
let frameCount = 0;
let elapsed = 0;
let fps = 0;
// seconds since the current physics mode was selected
let simTime = 0;

let hardwareChoice : string = "gpu";

const PHYSICS_HINTS : Record<string, string> = {
    water: "Move or flick the pointer across the surface. Faster movements make bigger ripples and splashes.",
    ice: "Swing the pointer into the cube to hit it. Off-centre hits and wall bounces make it spin.",
    mist: "Move the pointer through the mist to stir it. Faster movements leave longer trails.",
};

//get mouse position as X, Y axis value
function getMousePos(canvas: HTMLCanvasElement, event: any) {
    const rect = canvas.getBoundingClientRect();
    return {
        x: event.clientX - rect.left,
        y: event.clientY - rect.top
    };
}

hardwareElement.addEventListener('change', (event) => {
    // 获取选择的值
    hardwareChoice = (event.target as HTMLSelectElement).value;
    console.log(hardwareChoice);
});

// particleNumELement.addEventListener("input", (event : any) => {
//     particleNumStringElement.textContent = <string> event.target.value;
//     numParticles = <number> event.target.value;
// });


// Initialize gpu
const Initialize = async() => {
    if (!navigator.gpu) {
        throw Error('WebGPU not supported.');
    }

    // Get GPU adapter and device
    const canvas: HTMLCanvasElement = <HTMLCanvasElement>document.getElementById("webgpu"); 

    const adapter : GPUAdapter = <GPUAdapter> await navigator.gpu.requestAdapter();
    const device : GPUDevice = <GPUDevice> await adapter.requestDevice();

    // 记录鼠标位置 record mouse position
    canvas.addEventListener('pointermove', function(event) {
        const mousePos = getMousePos(canvas, event);
        const rect = canvas.getBoundingClientRect();
        pointer.x = mousePos.x / rect.width * 2 - 1;
        pointer.y = 1 - mousePos.y / rect.height * 2;
        pointer.active = true;
        x_axis.innerText = (mousePos.x / rect.width).toFixed(3);
        y_axis.innerText = (mousePos.y / rect.height).toFixed(3);
    });
    canvas.addEventListener('pointerleave', () => {
        pointer.active = false;
    });

    // get context via <canvas> element
    const context : GPUCanvasContext = <GPUCanvasContext> canvas.getContext("webgpu");

    // Configure the context
    // recommended
    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({
        device: device,
        format: format
    });

    // Create buffers for particles, shared by every physics mode
    let numParticles = 1000000;
    const particlePositions = new Float32Array(numParticles * 2);
    const particleVelocities = new Float32Array(numParticles * 2);

    // Create GPU buffers
    // Buffer for particles location array
    const particleBuffer = device.createBuffer({
        label: "particleBuffer",
        size: particlePositions.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });

    // Buffer for particle velocity array
    const velocityBuffer = device.createBuffer({
        label: "velocityBuffer",
        size: particleVelocities.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });

    const sim : SimContext = {
        device,
        format,
        numParticles,
        positions: particlePositions,
        velocities: particleVelocities,
        particleBuffer,
        velocityBuffer,
    };

    const modes : Record<string, PhysicsMode> = {
        water: createWaterMode(sim),
        ice: createIceMode(sim),
        mist: createMistMode(sim),
    };
    let mode : PhysicsMode = modes[physicsElement.value];

    // Switching modes starts the new one from its initial layout
    function selectMode(name: string) {
        mode = modes[name];
        mode.reset();
        simTime = 0;
        physicsHint.innerText = PHYSICS_HINTS[name];
    }
    physicsElement.addEventListener('change', () => selectMode(physicsElement.value));
    selectMode(physicsElement.value);

    // Pointer velocity is smoothed because pointer events don't line up with frames
    function readPointer(dt: number) : FrameInput {
        const wasActive = lastPointer.active;
        if (pointer.active && wasActive) {
            pointerVelX += ((pointer.x - lastPointer.x) / dt - pointerVelX) * 0.5;
            pointerVelY += ((pointer.y - lastPointer.y) / dt - pointerVelY) * 0.5;
            const speed = Math.sqrt(pointerVelX * pointerVelX + pointerVelY * pointerVelY);
            if (speed > MAX_POINTER_SPEED) {
                pointerVelX *= MAX_POINTER_SPEED / speed;
                pointerVelY *= MAX_POINTER_SPEED / speed;
            }
        } else {
            pointerVelX = 0;
            pointerVelY = 0;
        }
        const prev = wasActive ? lastPointer : pointer;
        const input : FrameInput = {
            mouseX: pointer.x,
            mouseY: pointer.y,
            mouseVelX: pointerVelX,
            mouseVelY: pointerVelY,
            prevMouseX: prev.x,
            prevMouseY: prev.y,
            mouseActive: pointer.active,
            dt: dt,
            time: simTime,
        };
        lastPointer = { ...pointer };
        return input;
    }

    // Animation loop
    function render(now:number) {
        now *= 0.001;  // Convert the time to seconds
        const deltaTime = now - lastFrameTime;
        lastFrameTime = now;
        const input = readPointer(Math.min(Math.max(deltaTime, 0.001), MAX_DT));
        simTime += input.dt;

        // Accumulate time and count frames over a second
        elapsed += deltaTime;
        frameCount++;
        if (elapsed >= 1.0) { // Update FPS every second
            fps = frameCount / elapsed;
            frameCount = 0;
            elapsed = 0;
        
            // Update the FPS display
            framerate.innerText = fps.toFixed(1);
        }
        if(hardwareChoice === "cpu"){
            processor.innerText = "CPU";
            mode.stepCpu(input);
            // Copy the updated positions and velocities (used for colour) back to the GPU buffers
            uploadParticles(sim);
        }
        else {
            processor.innerText = "GPU";
            mode.stepGpu(input);
        }
        
        const commandEncoder = device.createCommandEncoder();
        const textureView : GPUTextureView = context.getCurrentTexture().createView();
        const renderPassDescriptor : GPURenderPassDescriptor = {
            colorAttachments: [{
                view: textureView,
                loadOp: 'clear',
                clearValue: mode.clearColor,
                storeOp: 'store',
            }],
        };
        const passEncoder = commandEncoder.beginRenderPass(renderPassDescriptor);
        mode.draw(passEncoder);
        passEncoder.end();

        device.queue.submit([commandEncoder.finish()]);

        requestAnimationFrame(render);
    }

    requestAnimationFrame(render);
}

window.onload = Initialize;
