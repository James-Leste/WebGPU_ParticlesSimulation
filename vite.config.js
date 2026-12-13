import { defineConfig } from 'vite';
import glsl from 'vite-plugin-glsl';

// Project Pages live at /<repo>/, so CI sets BASE_PATH. Local dev and preview stay at /.
const base = process.env.BASE_PATH || '/';

export default defineConfig ({
    base,
    plugins : [
        glsl()
    ],

    build: {

        outDir: "./dist/"

    }
});