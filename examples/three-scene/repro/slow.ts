// three.js r160's WebGLRenderer on @perryts/webgl2, offscreen: a lit box that
// casts a PCF-soft shadow on a plane, a textured sphere, and points. The
// frame is read back and written to the file named on the command line (PPM).
import { requestWebGL2Device, createWebGL2Context, installWebGL2Globals } from "@perryts/webgl2";
import * as THREE from "three";
import { writeFileSync } from "fs";
import { buildScene, setupRenderer } from "../scene.js";
import { buildTargets } from "../targets.js";

const W = 320, H = 240;
installWebGL2Globals();
const { device, queue, features } = await requestWebGL2Device();
const canvas: any = { width: W, height: H, style: {}, addEventListener() {}, removeEventListener() {} };
const gl: any = createWebGL2Context({ device, queue, width: W, height: H, features, canvas, antialias: false });
canvas.getContext = () => gl;
if (process.argv[3] === "bench") {
  const t0 = Date.now();
  gl.benchTmp(3000000);
  console.log("before the renderer, isEnabled x3M:", Date.now() - t0, "ms");
}

const renderer = new THREE.WebGLRenderer({ canvas, context: gl });
renderer.setSize(W, H, false);
if (process.argv[3] === "go") {
  setupRenderer(THREE, renderer);
  const { scene, camera } = buildScene(THREE, W, H);
  renderer.render(scene, camera);
}
console.log("slow variant: renderer.render reachable (never run)");
