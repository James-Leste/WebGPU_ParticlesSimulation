# Particles Simulation Based on WebGPU

A browser demo that simulates one million particles behaving like water. Particles fall under gravity, settle under a rippling surface, and splash when you move the pointer through them. The simulation can run on the GPU (WebGPU compute shaders) or on the CPU, so you can compare the frame rates side by side.

Keywords: ***computer graphics, web technology***

## Requirements

- [Node.js](https://nodejs.org/) 18 or later (CI uses Node.js 22). npm comes with it.
- A browser with WebGPU enabled, for example a recent version of Chrome or Edge. Firefox and Safari support depends on the version and platform.

## Run locally

1. Clone the repository and enter it:

   ```bash
   git clone https://github.com/James-Leste/WebGPU_ParticlesSimulation.git
   cd WebGPU_ParticlesSimulation
   ```

2. Start the development server. This installs dependencies first, then serves the app on port 8888:

   ```bash
   npm start
   ```

3. Open <http://localhost:8888> in your browser.

> WebGPU only works in a secure context. `localhost` counts as secure, but opening the dev server from another device through its LAN address (`http://192.168.x.x:8888`) does not, and the page will report that WebGPU is not supported.

## Using the demo

- **Pointer:** move or flick the pointer across the water surface. Faster movements make bigger ripples and splashes.
- **Compute mode:** switch between **GPU** and **CPU** in the side panel to compare performance.
- **Performance** and **Pointer** cards show the current processor, frames per second, and the pointer position on the canvas (0 to 1 on each axis).

## Build for production

```bash
npm run build     # outputs static files to dist/
npm run preview   # serves dist/ locally to check the build
```

Pushing to `main` deploys the build to GitHub Pages through [.github/workflows/pages.yml](.github/workflows/pages.yml). The workflow sets `BASE_PATH` to `/<repository-name>/` so assets load from the Pages subpath; local builds use `/`.

## Project structure

| Path | Purpose |
| --- | --- |
| `index.html` | Page layout: header, simulation canvas, and side panel |
| `src/main.ts` | WebGPU setup, buffers, pipelines, pointer input, and the render loop |
| `src/water.ts` | Simulation constants and the CPU version of the simulation |
| `src/shaders/compute.wgsl` | GPU simulation (surface waves and particle motion) |
| `src/shaders/particles.wgsl` | Particle rendering and colouring |
| `src/style.css` | Page styles |

## Demo video

[Watch on YouTube](https://youtube.com/shorts/4GY-ZeYUZyY)

> This is the project for JUNCTION2023 & beyond...
