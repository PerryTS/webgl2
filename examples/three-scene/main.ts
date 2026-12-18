// three.js r160's WebGLRenderer on @perryts/webgl2, offscreen: a lit box that
// casts a PCF-soft shadow on a plane, a textured sphere, and points. The
// frame is read back and written to the file named on the command line (PPM).
import { requestWebGL2Device, createWebGL2Context, installWebGL2Globals } from "@perryts/webgl2";
import * as THREE from "three";
import { writeFileSync } from "fs";
import { buildScene, setupRenderer } from "./scene.js";
import { buildTargets } from "./targets.js";

const W = 320, H = 240;
installWebGL2Globals();
const { device, queue, features } = await requestWebGL2Device();
const canvas: any = { width: W, height: H, style: {}, addEventListener() {}, removeEventListener() {} };
const gl: any = createWebGL2Context({ device, queue, width: W, height: H, features, canvas, antialias: false });
canvas.getContext = () => gl;

const renderer = new THREE.WebGLRenderer({ canvas, context: gl });
renderer.setSize(W, H, false);
// argv[3] "targets": the render-target test; otherwise the plain scene.
if (process.argv[3] === "perf") {
  // 1000 meshes, 4 materials, a shadowing light: the time per frame (each draw is a call into the context).
  setupRenderer(THREE, renderer);
  const { scene, camera } = buildScene(THREE, W, H);
  const geo = new THREE.BoxGeometry(0.1, 0.1, 0.1);
  const mats = [0xff0000, 0x00ff00, 0x0000ff, 0xffff00].map((c) => new THREE.MeshStandardMaterial({ color: c }));
  for (let i = 0; i < 1000; i++) {
    const m = new THREE.Mesh(geo, mats[i % 4]);
    m.position.set(-3 + (i % 40) * 0.15, 0.1 + Math.floor(i / 40) * 0.12, -1);
    m.castShadow = true;
    scene.add(m);
  }
  renderer.render(scene, camera);
  await gl.readPixelsAsync(0, 0, 1, 1);
  const t0 = Date.now();
  const frames = Number(process.argv[4] ?? 60);
  for (let f = 0; f < frames; f++) {
    scene.rotation.y = f * 0.01;
    renderer.render(scene, camera);
    gl.commit();
  }
  await gl.readPixelsAsync(0, 0, 1, 1);
  console.log("perf: " + ((Date.now() - t0) / frames).toFixed(1) + " ms per frame, draw calls " + renderer.info.render.calls);
} else if (process.argv[3] === "targets") {
  const frame = await buildTargets(THREE, renderer, W, H);
  frame();
} else {
  setupRenderer(THREE, renderer);
  const { scene, camera } = buildScene(THREE, W, H);
  renderer.render(scene, camera);
}
console.log("draw calls", renderer.info.render.calls, "triangles", renderer.info.render.triangles, "programs", renderer.info.programs ? renderer.info.programs.length : 0, "gl error", gl.getError());

const px = await gl.readPixelsAsync(0, 0, W, H);
const out = new Uint8Array(15 + W * H * 3);
const head = `P6 ${W} ${H} 255\n`;
for (let i = 0; i < head.length; i++) out[i] = head.charCodeAt(i);
let o = head.length;
for (let y = H - 1; y >= 0; y--) for (let x = 0; x < W; x++) { const i = (y * W + x) * 4; out[o++] = px[i]; out[o++] = px[i + 1]; out[o++] = px[i + 2]; }
writeFileSync(process.argv[2] ?? "three-scene.ppm", out.subarray(0, o));
console.log("written");
