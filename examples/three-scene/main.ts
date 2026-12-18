// three.js r160's WebGLRenderer on @perryts/webgl2, offscreen: a lit box that
// casts a PCF-soft shadow on a plane, a textured sphere, and points. The
// frame is read back and written to the file named on the command line (PPM).
import { requestWebGL2Device, createWebGL2Context, installWebGL2Globals } from "@perryts/webgl2";
import * as THREE from "three";
import { writeFileSync } from "fs";
import { buildScene, setupRenderer } from "./scene.js";

const W = 320, H = 240;
installWebGL2Globals();
const { device, queue, features } = await requestWebGL2Device();
const canvas: any = { width: W, height: H, style: {}, addEventListener() {}, removeEventListener() {} };
const gl: any = createWebGL2Context({ device, queue, width: W, height: H, features, canvas, antialias: false });
canvas.getContext = () => gl;

const renderer = new THREE.WebGLRenderer({ canvas, context: gl });
renderer.setSize(W, H, false);
setupRenderer(THREE, renderer);
const { scene, camera } = buildScene(THREE, W, H);

renderer.render(scene, camera);
console.log("draw calls", renderer.info.render.calls, "triangles", renderer.info.render.triangles, "programs", renderer.info.programs ? renderer.info.programs.length : 0, "gl error", gl.getError());

const px = await gl.readPixelsAsync(0, 0, W, H);
const out = new Uint8Array(15 + W * H * 3);
const head = `P6 ${W} ${H} 255\n`;
for (let i = 0; i < head.length; i++) out[i] = head.charCodeAt(i);
let o = head.length;
for (let y = H - 1; y >= 0; y--) for (let x = 0; x < W; x++) { const i = (y * W + x) * 4; out[o++] = px[i]; out[o++] = px[i + 1]; out[o++] = px[i + 2]; }
writeFileSync(process.argv[2] ?? "three-scene.ppm", out.subarray(0, o));
console.log("written");
