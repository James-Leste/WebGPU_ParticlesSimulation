// This function initializes WebGPU and sets up the particle system.
import particles from "./shaders/particles.wgsl"
import compute from "./shaders/compute.wgsl"
import { WATER, type WaterParams, createWaterState, packParams, stepWaterCpu, wgslConstants } from "./water";
// HTML element for presenting X, Y axis value of mouse
const x_axis : HTMLElement = <HTMLElement>document.getElementById("x-axis");
const y_axis : HTMLElement = <HTMLElement>document.getElementById("y-axis");
// Not used
//const x_text : HTMLElement = <HTMLElement>document.getElementById("x-text");
//const y_text : HTMLElement = <HTMLElement>document.getElementById("y-text");

// Processor label
const processor : HTMLElement = <HTMLElement>document.getElementById("processor");
// frame rate label
const framerate : HTMLElement = <HTMLElement>document.getElementById("framerate");
// hardware selection bar
const hardwareElement : HTMLElement = <HTMLElement>document.getElementById("hardware-select");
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

let hardwareChoice : string = "gpu";

const centralRegionSize = 0.5;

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
        x_axis.innerText = "X: " + (mousePos.x / rect.width).toFixed(3);
        y_axis.innerText = "Y: " + (mousePos.y / rect.height).toFixed(3);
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

    // Shared water constants are prepended to both shaders
    const constants = wgslConstants();
    const shaderModule = device.createShaderModule({ code: constants + particles });

    const computeModule = device.createShaderModule({code: constants + compute});

    // Create buffers for particles
    // Initial positions, velocities and rest positions for the particles
    let numParticles = 1000000;
    const water = createWaterState(numParticles);
    const particlePositions = water.positions;
    const particleVelocities = water.velocities;
    // Spread the splash strength over the particles in a column so it doesn't depend on numParticles
    const splashWeight = WATER.SPLASH_COUPLING * WATER.COLS / numParticles;

    // Create GPU buffers
    // Buffer for particles location array
    
    const particleBuffer = device.createBuffer({
        label: "particleBuffer",
        size: particlePositions.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        mappedAtCreation: true, // Make the buffer "mapped" at creation
    });

    // Buffer for particle velocity array
    const velocityBuffer = device.createBuffer({
        label: "velocityBuffer",
        size: particleVelocities.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        mappedAtCreation: true,
    });

    // Buffer for particle rest positions (home x, share of the column depth)
    const restBuffer = device.createBuffer({
        label: "restBuffer",
        size: water.rest.byteLength,
        usage: GPUBufferUsage.STORAGE,
        mappedAtCreation: true,
    });

    // Buffers for the water surface: displacement and vertical speed per column,
    // plus splash impulses from particles falling back in (all start at zero)
    const heightBuffer = device.createBuffer({
        label: "heightBuffer",
        size: water.height.byteLength,
        usage: GPUBufferUsage.STORAGE,
    });
    const heightVelocityBuffer = device.createBuffer({
        label: "heightVelocityBuffer",
        size: water.heightVel.byteLength,
        usage: GPUBufferUsage.STORAGE,
    });
    const splashBuffer = device.createBuffer({
        label: "splashBuffer",
        size: WATER.COLS * Int32Array.BYTES_PER_ELEMENT,
        usage: GPUBufferUsage.STORAGE,
    });

    // Buffer for per-frame parameters (pointer position and velocity, time step)
    const paramsBuffer = device.createBuffer({
        label: "paramsBuffer",
        size: 8 * Float32Array.BYTES_PER_ELEMENT,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // const particlePositionBuffer = device.createBuffer({
    //     size: particlePositions.byteLength,
    //     usage: GPUBufferUsage.Math,
    //     mappedAtCreation: true,
    // })

    // const particleVelocitiesBuffer = device.createBuffer({
    //     size: particleVelocities.byteLength,
    //     usage: GPUBufferUsage.Math,
    //     mappedAtCreation: true
    // })

    // const mousePositionBuffer = device.createBuffer({
    //     size: particleVelocities.byteLength,
    //     usage: GPUBufferUsage.Math,
    //     mappedAtCreation: true
    // });


    /* write data into buffer */

    // GPUBuffer.mapState will print the mapping state of a Buffer
    // mapped means the data in buffer can be accessed by JS 
    // unmapped means the data can be used by GPU, can't be changed by JS

    // mapped -> unmapped GPUBuffer.unmap()
    // unmapped -> mapped GPUBuffer.Async()
    new Float32Array(particleBuffer.getMappedRange()).set(particlePositions);
    console.log(particleBuffer.mapState)
    particleBuffer.unmap();
    console.log(particleBuffer.mapState)

    new Float32Array(velocityBuffer.getMappedRange()).set(particleVelocities);
    velocityBuffer.unmap();
    
    new Float32Array(restBuffer.getMappedRange()).set(water.rest);
    restBuffer.unmap();
    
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
                    minBindingSize: particlePositions.byteLength,
                }   
            }, 
            {
                binding: 1, 
                visibility: GPUShaderStage.COMPUTE,
                buffer: {
                    type: 'storage',
                    minBindingSize: particleVelocities.byteLength,
                }  
            }, 
            {
                binding: 2, 
                visibility: GPUShaderStage.COMPUTE,
                buffer: {
                    type: 'read-only-storage',
                    minBindingSize: water.rest.byteLength
                }  
            },
            { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }]
    });

    // GPUPipelineLayout defines how GPUbindGroupLayout be used by pipelines
    // use GPUbindGroupLayout as template
    const computePipelineLayout : GPUPipelineLayout = device.createPipelineLayout({bindGroupLayouts:[bindGroupLayout]});
    // GPUComputePipeline controls compute shader module
    // One pipeline per entry point; they all share the bind group layout
    const createComputePipeline = (entryPoint: string) : GPUComputePipeline => device.createComputePipeline({
        layout : computePipelineLayout,
        compute: {
            module: computeModule,
            entryPoint: entryPoint
        }
    });
    const forcingPipeline = createComputePipeline('apply_forcing');
    const waveVelocityPipeline = createComputePipeline('wave_velocity');
    const waveHeightPipeline = createComputePipeline('wave_height');
    const particlePipeline = createComputePipeline('update_particles');

    const renderPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [] });
    // GPUrenderPipeline controls vertex shader and fragment shader modules
    const renderPipeline : GPURenderPipeline = <GPURenderPipeline> device.createRenderPipeline({
        layout: renderPipelineLayout,
        vertex: {
            module: shaderModule,
            entryPoint: 'vertex_main',
            buffers: [{
                arrayStride: 2 * particlePositions.BYTES_PER_ELEMENT,
                attributes: [{
                    shaderLocation: 0,
                    offset: 0,
                    format: 'float32x2'
                }],
            }, {
                // velocity, used to colour fast-moving water as foam
                arrayStride: 2 * particleVelocities.BYTES_PER_ELEMENT,
                attributes: [{
                    shaderLocation: 1,
                    offset: 0,
                    format: 'float32x2'
                }],
            }],
        },
        fragment: {
            module: shaderModule,
            entryPoint: 'fragment_main',
            targets: [{ format: format }],
        },
        primitive: {
            topology: 'point-list',
        },
    });

    const particleBindGroup : GPUBindGroup = <GPUBindGroup> device.createBindGroup({
        layout: bindGroupLayout,
        entries: [
            {
                binding: 0,
                resource: {
                    buffer: particleBuffer
                }
            },
            {
                binding: 1,
                resource: {
                    buffer: velocityBuffer
                }
            },
            {
                binding: 2,
                resource: {
                    buffer: restBuffer
                }
            },
            { binding: 3, resource: { buffer: heightBuffer } },
            { binding: 4, resource: { buffer: heightVelocityBuffer } },
            { binding: 5, resource: { buffer: splashBuffer } },
            { binding: 6, resource: { buffer: paramsBuffer } }]
    });


    // const computePipeline = device.createComputePipeline({
    //     layout: pipelineLayout,
    //     compute: {
    //         module: device.createShaderModule({ code: computeShaderCode }),
    //         entryPoint: 'compute_main',
    //     },
    // });


    // Pointer velocity is smoothed because pointer events don't line up with frames
    function readPointer(dt: number) : WaterParams {
        if (pointer.active && lastPointer.active) {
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
        lastPointer = { ...pointer };

        return {
            mouseX: pointer.x,
            mouseY: pointer.y,
            mouseVelX: pointerVelX,
            mouseVelY: pointerVelY,
            dt: dt,
            mouseActive: pointer.active,
            splashWeight: splashWeight,
        };
    }

    // Animation loop
    function updateParticlesCPU(params: WaterParams) {
        processor.innerText = "Computed with CPU";
        stepWaterCpu(water, params);

        // Copy the updated positions and velocities (used for colour) back to the GPU buffers
        device.queue.writeBuffer(
            particleBuffer,
            0,
            particlePositions.buffer,
            particlePositions.byteOffset,
            particlePositions.byteLength
        );
        device.queue.writeBuffer(
            velocityBuffer,
            0,
            particleVelocities.buffer,
            particleVelocities.byteOffset,
            particleVelocities.byteLength
        );
    }

    function updateParticlesGPU(params: WaterParams) {
        processor.innerText = "Computed with GPU";
        const packedParams = packParams(params);
        device.queue.writeBuffer(paramsBuffer, 0, packedParams.buffer, packedParams.byteOffset, packedParams.byteLength);

        const columnWorkgroups = Math.ceil(WATER.COLS / 64);
        const commandEncoder = device.createCommandEncoder();
        const passEncoder = commandEncoder.beginComputePass();
        passEncoder.setBindGroup(0, particleBindGroup);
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
        passEncoder.dispatchWorkgroups(Math.ceil(numParticles / 64), 1, 1);
        passEncoder.end();
        device.queue.submit([commandEncoder.finish()]);
    }

    function render(now:number) {
        now *= 0.001;  // Convert the time to seconds
        const deltaTime = now - lastFrameTime;
        lastFrameTime = now;
        const params = readPointer(Math.min(Math.max(deltaTime, 0.001), MAX_DT));

        // Accumulate time and count frames over a second
        elapsed += deltaTime;
        frameCount++;
        if (elapsed >= 1.0) { // Update FPS every second
            fps = frameCount / elapsed;
            frameCount = 0;
            elapsed = 0;
        
            // Update the FPS display
            framerate.innerText = `FPS: ${fps.toFixed(2)}`;
        }
        if(hardwareChoice === "cpu"){
            updateParticlesCPU(params);
        }
        else {
            updateParticlesGPU(params);
        }
        
        //const start = performance.now();
        
        const commandEncoder = device.createCommandEncoder();
        const textureView : GPUTextureView = context.getCurrentTexture().createView();
        const renderPassDescriptor : GPURenderPassDescriptor = {
            colorAttachments: [{
                view: textureView,
                loadOp: 'clear',
                clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1.0 },
                storeOp: 'store',
            }],
        };
        //numParticles += 100;
        const passEncoder = commandEncoder.beginRenderPass(renderPassDescriptor);
        passEncoder.setPipeline(renderPipeline);
        passEncoder.setVertexBuffer(0, particleBuffer);
        passEncoder.setVertexBuffer(1, velocityBuffer);
        passEncoder.draw(numParticles);
        passEncoder.end();

        device.queue.submit([commandEncoder.finish()]);

        requestAnimationFrame(render);
    }

    requestAnimationFrame(render);
}

window.onload = Initialize;
