// WebGL 2 calls, drawn offscreen: a clear, an indexed quad with a texture and
// a uniform colour, depth testing, then the pixels read back (rows from the
// bottom, as WebGL's readPixels gives them).
import { requestWebGL2Device, createWebGL2Context } from "@perryts/webgl2";

let failed = 0;
function check(name: string, ok: boolean, detail: string): void {
  if (!ok) failed++;
  console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${detail}`);
}

const W = 64, H = 64;
const { device, queue, features } = await requestWebGL2Device();
const gl: any = createWebGL2Context({ device, queue, width: W, height: H, features });

const vs = gl.createShader(gl.VERTEX_SHADER);
gl.shaderSource(vs, `#version 300 es
in vec2 position;
in vec2 uv;
uniform vec2 offset;
uniform float depth;
out vec2 vUv;
void main() { vUv = uv; gl_Position = vec4(position + offset, depth, 1.0); }`);
gl.compileShader(vs);
const fs = gl.createShader(gl.FRAGMENT_SHADER);
gl.shaderSource(fs, `#version 300 es
precision mediump float;
uniform sampler2D map;
uniform vec4 tint;
in vec2 vUv;
out vec4 color;
void main() { color = texture(map, vUv) * tint; }`);
gl.compileShader(fs);
const prog = gl.createProgram();
gl.attachShader(prog, vs);
gl.attachShader(prog, fs);
gl.linkProgram(prog);
check("linked", gl.getProgramParameter(prog, gl.LINK_STATUS), gl.getProgramInfoLog(prog) || "yes");

// A quad over the left half, from y -1 to 1.
const vao = gl.createVertexArray();
gl.bindVertexArray(vao);
const vbo = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 0, 0, 0, -1, 1, 0, 0, 1, 1, 1, -1, 1, 0, 1]), gl.STATIC_DRAW);
const pos = gl.getAttribLocation(prog, "position");
const uv = gl.getAttribLocation(prog, "uv");
gl.enableVertexAttribArray(pos);
gl.vertexAttribPointer(pos, 2, gl.FLOAT, false, 16, 0);
gl.enableVertexAttribArray(uv);
gl.vertexAttribPointer(uv, 2, gl.FLOAT, false, 16, 8);
const ibo = gl.createBuffer();
gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array([0, 1, 2, 0, 2, 3]), gl.STATIC_DRAW);

// A 2×2 texture: bottom row red, top row green (WebGL's first row is the bottom).
const tex = gl.createTexture();
gl.bindTexture(gl.TEXTURE_2D, tex);
gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 2, 2, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([255, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255]));
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);

gl.viewport(0, 0, W, H);
gl.clearColor(0, 0, 1, 1);
gl.clearDepth(1);
gl.enable(gl.DEPTH_TEST);
gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
gl.useProgram(prog);
gl.uniform1i(gl.getUniformLocation(prog, "map"), 0);
// First the left half, white tint, at depth 0.5.
gl.uniform2f(gl.getUniformLocation(prog, "offset"), 0, 0);
gl.uniform1f(gl.getUniformLocation(prog, "depth"), 0.5);
gl.uniform4f(gl.getUniformLocation(prog, "tint"), 1, 1, 1, 1);
gl.drawElements(gl.TRIANGLES, 6, gl.UNSIGNED_SHORT, 0);
// Then the same quad moved right by half, grey, behind (depth 0.9): it shows only on the right.
gl.uniform2f(gl.getUniformLocation(prog, "offset"), 0.5, 0);
gl.uniform1f(gl.getUniformLocation(prog, "depth"), 0.9);
gl.uniform4f(gl.getUniformLocation(prog, "tint"), 0.5, 0.5, 0.5, 1);
gl.drawElements(gl.TRIANGLES, 6, gl.UNSIGNED_SHORT, 0);

const px = await gl.readPixelsAsync(0, 0, W, H);
const at = (x: number, y: number): string => { const i = (y * W + x) * 4; return `${px[i]},${px[i + 1]},${px[i + 2]}`; };
check("bottom left: the texture's bottom row (red)", at(8, 8) === "255,0,0", at(8, 8));
check("top left: the texture's top row (green)", at(8, 56) === "0,255,0", at(8, 56));
check("the second quad, behind the first, shows on the right (grey red)", at(40, 8) === "128,0,0" || at(40, 8) === "127,0,0", at(40, 8));
check("the first quad wins where they overlap", at(28, 8) === "255,0,0", at(28, 8));
check("right edge is the clear colour", at(62, 8) === "0,0,255", at(62, 8));
check("no GL error", gl.getError() === 0, String(gl.getError()));
console.log(failed === 0 ? "PASS" : `FAIL (${failed})`);
