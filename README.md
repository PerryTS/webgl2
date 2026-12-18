# @perryts/webgl2

WebGL 2 for [Perry](https://github.com/PerryTS/perry) programs. A
`WebGL2RenderingContext` drawn with WebGPU through
[@perryts/webgpu](https://github.com/PerryTS/webgpu), so code written for the
browser's WebGL 2 (three.js r160's `WebGLRenderer`, for example) runs natively,
with no browser and no ANGLE.

GLSL ES 3.00 shaders become WGSL through `glslToWgsl` in @perryts/webgpu.

## Use

```ts
import { surfaceGetPreferredFormat } from "@perryts/webgpu";
import { createWebGL2Context, installWebGL2Globals, requestWebGL2Device } from "@perryts/webgl2";

installWebGL2Globals();            // three.js checks gl.constructor.name and instanceof
const { adapter, device, queue, features } = await requestWebGL2Device(surface);   // surface optional
const gl = createWebGL2Context({ device, queue, features, width: 800, height: 600,
  surface, surfaceFormat: surfaceGetPreferredFormat(surface, adapter) });

// ... draw with gl as in a browser ...
gl.commit();                       // show the frame on the surface
```

- `requestWebGL2DeviceSync(surface?)` does the same without a promise. Use it
  when the device must exist while modules load.
- Without a surface the context is offscreen. Read pixels back with
  `await gl.readPixelsAsync(x, y, w, h)` (rows from the bottom, as in WebGL).
- A page that shows the canvas itself among other content (as @perryts/dom
  does) calls `gl.compositeTexture()` for the drawing buffer, and
  `gl.frameShown()` once it is on screen.

The package needs the native library: allow it in your `package.json`.

```json
"perry": { "allow": { "nativeLibrary": ["@perryts/webgpu"] } }
```

## How it maps

- **Uniforms** live in a storage buffer, written through a ring with dynamic
  offsets.
- **Samplers** become a texture and sampler pair.
- **Clip space:** the vertex stage flips y and maps z from WebGL's [-1, 1] to
  WebGPU's [0, 1]. Render targets therefore keep WebGL's row order, and the
  front face is flipped to match.
- **Points** are drawn as instanced quads.
- **Caching:** pipelines, bind groups and vertex layouts are cached per state
  version, so repeated draws are cheap.

## Not supported

These throw `WebGLUnsupportedError`, naming the call:
- synchronous `readPixels` (use `readPixelsAsync`)
- uniform buffer objects
- queries
- transform feedback
- compressed textures
- `copyTexImage2D`

`getContext("webgl")` (WebGL 1) is not offered.

## Tested

- A three.js r160 scene renders byte for byte the same as Chrome's.
- A scene with render targets differs from Chrome's in 1 pixel of 76,800.

## License

MIT
