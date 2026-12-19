// WebGL 2 for Perry programs, drawn with WebGPU through @perryts/webgpu.
//
// A WebGL2RenderingContext made of WebGPU calls: GL's state machine becomes
// WebGPU pipelines (made once per combination of program, vertex layout and
// render state, then reused), uniforms go to a ring buffer read with dynamic
// offsets, draws are recorded into render passes that change only when the
// target does, and shaders are translated from GLSL ES 3.00 to WGSL by
// glslToWgsl. Render targets hold rows in WebGL's order (row 0 at the
// bottom); the default framebuffer is shown flipped when committed.
import {
  GPUBufferUsage,
  GPUShaderStage,
  GPUTextureUsage,
  adapterGetFeatures,
  adapterRequestDeviceJson,
  requestAdapterJson,
  adapterRequestDevice,
  bufferDestroy,
  bufferGetMappedRange,
  bufferMapAsync,
  bufferUnmap,
  commandEncoderBeginRenderPass,
  commandEncoderCopyTextureToBuffer,
  commandEncoderFinish,
  deviceCreateBindGroup,
  deviceCreateBindGroupLayout,
  deviceCreateBuffer,
  deviceCreateCommandEncoder,
  deviceCreatePipelineLayout,
  deviceCreateRenderPipeline,
  deviceCreateSampler,
  deviceCreateShaderModule,
  deviceCreateTexture,
  deviceGetFeatures,
  glslToWgsl,
  queueSubmit,
  queueWriteBuffer,
  queueWriteTexture,
  renderPassDraw,
  renderPassDrawIndexed,
  renderPassEnd,
  renderPassSetBindGroup,
  renderPassSetBindGroupDyn,
  renderPassSetBlendConstant,
  renderPassSetIndexBuffer,
  renderPassSetPipeline,
  renderPassSetScissorRect,
  renderPassSetStencilReference,
  renderPassSetVertexBuffer,
  renderPassSetViewport,
  renderPipelineGetBindGroupLayout,
  requestAdapter,
  surfaceGetCurrentTexture,
  surfacePresent,
  textureCreateView,
  textureDestroy,
} from "@perryts/webgpu";
import { GL } from "./constants.ts";
import { texFormat, vertexFormat, typeBytes, toHalf } from "./formats.ts";
import type { TexFormat } from "./formats.ts";

export { GL } from "./constants.ts";

export interface WebGL2Options {
  device: any;
  queue: any;
  /** Size of the default framebuffer, in pixels. */
  width: number;
  height: number;
  /** Where commit() shows the default framebuffer; without one it stays offscreen. */
  surface?: any;
  /** The surface's format (surfaceGetPreferredFormat). */
  surfaceFormat?: string;
  /** Device features asked for (deviceGetFeatures): enables float32-filterable, compressed formats. */
  features?: string[];
  alpha?: boolean;
  depth?: boolean;
  stencil?: boolean;
  antialias?: boolean;
  premultipliedAlpha?: boolean;
  preserveDrawingBuffer?: boolean;
  /** The canvas object the context reports as `gl.canvas`. */
  canvas?: any;
}

/** Thrown for WebGL calls this layer does not do. */
export class WebGLUnsupportedError extends Error {}
/** WebIDL's conversion to a `long` (GLint, GLsizei): truncate toward zero, wrap to 32 bits. */
function toInt(v: number): number {
  return v | 0;
}

function unsupported(what: string): never {
  throw new WebGLUnsupportedError(`@perryts/webgl2: ${what} is not supported yet`);
}

let nextId = 1;

export class WebGLBuffer {
  id = nextId++;
  gpu: any = null;
  size = 0;
  /** A copy of the contents: aligned writes, index conversion, getBufferSubData. */
  data: Uint8Array = new Uint8Array(0);
  /** The last batch that read it: a write after that in the same batch flushes first. */
  batch = -1;
  /** Bumped whenever the GPU buffer or its contents change. */
  gen = 0;
  derived: Map<string, { gen: number; gpu: any }> = new Map();
  deleted = false;
}

export class WebGLTexture {
  id = nextId++;
  target = 0;
  gpu: any = null;
  fmt: TexFormat | null = null;
  internal = 0;
  width = 0;
  height = 0;
  depth = 1;
  levels = 1;
  layers = 1;
  /** Texture parameters (texParameter). */
  minFilter = GL.NEAREST_MIPMAP_LINEAR;
  magFilter = GL.LINEAR;
  wrapS = GL.REPEAT;
  wrapT = GL.REPEAT;
  wrapR = GL.REPEAT;
  compareMode = GL.NONE;
  compareFunc = GL.LEQUAL;
  baseLevel = 0;
  maxLevel = 1000;
  minLod = -1000;
  maxLod = 1000;
  anisotropy = 1;
  immutable = false;
  batch = -1;
  /** Bumped when the GPU texture is made again; pgen when a parameter changes. */
  gen = 0;
  pgen = 0;
  views: Map<string, any> = new Map();
  /** Bind groups that hold it, dropped with it. */
  groupKeys: string[] = [];
  deleted = false;
}

export class WebGLRenderbuffer {
  id = nextId++;
  gpu: any = null;
  fmt: TexFormat | null = null;
  internal = 0;
  width = 0;
  height = 0;
  samples = 1;
  view: any = null;
  gen = 0;
  deleted = false;
}

interface Attachment {
  texture: WebGLTexture | null;
  renderbuffer: WebGLRenderbuffer | null;
  level: number;
  layer: number;
}

export class WebGLFramebuffer {
  id = nextId++;
  attachments: Map<number, Attachment> = new Map();
  drawBuffers: number[] = [GL.COLOR_ATTACHMENT0];
  readBuffer = GL.COLOR_ATTACHMENT0;
  deleted = false;
  /** Bumped when an attachment or the draw buffers change. */
  version = 0;
  cache: { version: number; atts: Attachment[]; gens: number[]; target: Target } | null = null;
}

export class WebGLShader {
  id = nextId++;
  type: number;
  source = "";
  compiled = false;
  deleted = false;
  constructor(type: number) {
    this.type = type;
  }
}

interface UniformInfo {
  name: string;
  type: string;
  offset: number;
  count: number;
  stride: number;
  columnStride: number;
  /** Worked out at link: 0 float, 1 int or uint, 2 bool; components, columns, rows. */
  kind: number;
  comps: number;
  cols: number;
  rows: number;
}

interface VAttr {
  location: number;
  cols: number;
  comps: number;
  intShader: boolean;
}

interface VTex {
  name: string;
  type: string;
  textureBinding: number;
  samplerBinding: number;
  target: number;
  shadow: boolean;
}

interface Variant {
  id: number;
  points: boolean;
  t: any;
  vs: any;
  fs: any;
  layouts: Map<string, any>;
  attrs: VAttr[];
  texs: VTex[];
  /** Bytes of the uniform block, and what a draw takes of the ring. */
  ringSize: number;
  ringAlloc: number;
  /** The last pipeline and bind group, with what they were made for. */
  pc: { sv: number; slots: string; fmt: string; layout: string; topology: string; iformat: string; pipe: any } | null;
  group: any;
  groupTarget: string;
  layoutKey: string;
  pl: any;
  sig: number[];
}

interface Slot {
  gpu: any;
  offset: number;
  stride: number;
  step: string;
  attributes: { shaderLocation: number; format: string | null; offset: number }[];
}

interface VertexSlots {
  variant: Variant;
  version: number;
  epoch: number;
  /** Buffers read through a converted copy, and their generation then. */
  converted: WebGLBuffer[];
  gens: number[];
  slots: Slot[];
  key: string;
  buffers: WebGLBuffer[];
}

export class WebGLProgram {
  id = nextId++;
  shaders: WebGLShader[] = [];
  linked = false;
  log = "";
  vsSource = "";
  fsSource = "";
  variants: (Variant | null)[] = [null, null];
  uniformSize = 0;
  data: ArrayBuffer = new ArrayBuffer(16);
  f32: Float32Array = new Float32Array(this.data);
  i32: Int32Array = new Int32Array(this.data);
  u8: Uint8Array = new Uint8Array(this.data);
  uniforms: UniformInfo[] = [];
  /** Sampler uniforms: name → texture unit. */
  units: Map<string, number> = new Map();
  /** For getActiveUniform: plain uniforms, then samplers. */
  active: WebGLActiveInfo[] = [];
  attributes: { name: string; type: string; location: number }[] = [];
  textures: { name: string; type: string; textureBinding: number; samplerBinding: number }[] = [];
  deleted = false;
}

export class WebGLUniformLocation {
  program: WebGLProgram;
  info: UniformInfo | null;
  sampler: string | null;
  index: number;
  constructor(program: WebGLProgram, info: UniformInfo | null, sampler: string | null, index: number) {
    this.program = program;
    this.info = info;
    this.sampler = sampler;
    this.index = index;
  }
}

export class WebGLActiveInfo {
  name: string;
  size: number;
  type: number;
  constructor(name: string, size: number, type: number) {
    this.name = name;
    this.size = size;
    this.type = type;
  }
}

export class WebGLShaderPrecisionFormat {
  rangeMin = 127;
  rangeMax = 127;
  precision = 23;
}

interface Attrib {
  enabled: boolean;
  buffer: WebGLBuffer | null;
  size: number;
  type: number;
  normalized: boolean;
  integer: boolean;
  stride: number;
  offset: number;
  divisor: number;
}

export class WebGLVertexArrayObject {
  id = nextId++;
  attribs: Attrib[] = [];
  elements: WebGLBuffer | null = null;
  deleted = false;
  /** Bumped when an attribute or the element buffer changes. */
  version = 0;
  /** The vertex buffers worked out for each shader variant drawn with this array. */
  cache: Map<Variant, VertexSlots> = new Map();
  constructor() {
    for (let i = 0; i < 16; i++) {
      this.attribs.push({ enabled: false, buffer: null, size: 4, type: GL.FLOAT, normalized: false, integer: false, stride: 0, offset: 0, divisor: 0 });
    }
  }
}

export class WebGLSampler {
  id = nextId++;
  gen = 0;
  params: Map<number, number> = new Map();
  deleted = false;
}

export class WebGLQuery {
  id = nextId++;
}

export class WebGLSync {
  id = nextId++;
}

export class WebGLTransformFeedback {
  id = nextId++;
}

/** What a draw renders into. */
interface Target {
  key: string;
  colors: { view: any; format: string; resolve: any }[];
  depth: { view: any; format: string; stencil: boolean; hasDepth: boolean } | null;
  width: number;
  height: number;
  samples: number;
  /** Formats and sample count: what a pipeline depends on. */
  fmtKey: string;
}

const GL_TYPES: Record<string, number> = {
  float: GL.FLOAT, vec2: GL.FLOAT_VEC2, vec3: GL.FLOAT_VEC3, vec4: GL.FLOAT_VEC4,
  int: GL.INT, ivec2: GL.INT_VEC2, ivec3: GL.INT_VEC3, ivec4: GL.INT_VEC4,
  uint: GL.UNSIGNED_INT, uvec2: GL.UNSIGNED_INT_VEC2, uvec3: GL.UNSIGNED_INT_VEC3, uvec4: GL.UNSIGNED_INT_VEC4,
  bool: GL.BOOL, bvec2: GL.BOOL_VEC2, bvec3: GL.BOOL_VEC3, bvec4: GL.BOOL_VEC4,
  mat2: GL.FLOAT_MAT2, mat3: GL.FLOAT_MAT3, mat4: GL.FLOAT_MAT4,
  mat2x3: GL.FLOAT_MAT2x3, mat2x4: GL.FLOAT_MAT2x4, mat3x2: GL.FLOAT_MAT3x2, mat3x4: GL.FLOAT_MAT3x4, mat4x2: GL.FLOAT_MAT4x2, mat4x3: GL.FLOAT_MAT4x3,
  sampler2D: GL.SAMPLER_2D, sampler3D: GL.SAMPLER_3D, samplerCube: GL.SAMPLER_CUBE, sampler2DShadow: GL.SAMPLER_2D_SHADOW,
  sampler2DArray: GL.SAMPLER_2D_ARRAY, sampler2DArrayShadow: GL.SAMPLER_2D_ARRAY_SHADOW, samplerCubeShadow: GL.SAMPLER_CUBE_SHADOW,
  isampler2D: GL.INT_SAMPLER_2D, isampler3D: GL.INT_SAMPLER_3D, isamplerCube: GL.INT_SAMPLER_CUBE, isampler2DArray: GL.INT_SAMPLER_2D_ARRAY,
  usampler2D: GL.UNSIGNED_INT_SAMPLER_2D, usampler3D: GL.UNSIGNED_INT_SAMPLER_3D, usamplerCube: GL.UNSIGNED_INT_SAMPLER_CUBE, usampler2DArray: GL.UNSIGNED_INT_SAMPLER_2D_ARRAY,
};

/** Floats per element as uniform*v takes them, and rows/columns for matrices. */
function shapeOf(type: string): { comps: number; cols: number; rows: number } {
  switch (type) {
    case "float": case "int": case "uint": case "bool": return { comps: 1, cols: 1, rows: 1 };
    case "vec2": case "ivec2": case "uvec2": case "bvec2": return { comps: 2, cols: 1, rows: 2 };
    case "vec3": case "ivec3": case "uvec3": case "bvec3": return { comps: 3, cols: 1, rows: 3 };
    case "vec4": case "ivec4": case "uvec4": case "bvec4": return { comps: 4, cols: 1, rows: 4 };
    case "mat2": return { comps: 4, cols: 2, rows: 2 };
    case "mat3": return { comps: 9, cols: 3, rows: 3 };
    case "mat4": return { comps: 16, cols: 4, rows: 4 };
    case "mat2x3": return { comps: 6, cols: 2, rows: 3 };
    case "mat2x4": return { comps: 8, cols: 2, rows: 4 };
    case "mat3x2": return { comps: 6, cols: 3, rows: 2 };
    case "mat3x4": return { comps: 12, cols: 3, rows: 4 };
    case "mat4x2": return { comps: 8, cols: 4, rows: 2 };
    case "mat4x3": return { comps: 12, cols: 4, rows: 3 };
  }
  return { comps: 1, cols: 1, rows: 1 };
}

const BLEND: Record<number, string> = {
  [GL.ZERO]: "zero", [GL.ONE]: "one", [GL.SRC_COLOR]: "src", [GL.ONE_MINUS_SRC_COLOR]: "one-minus-src",
  [GL.DST_COLOR]: "dst", [GL.ONE_MINUS_DST_COLOR]: "one-minus-dst", [GL.SRC_ALPHA]: "src-alpha",
  [GL.ONE_MINUS_SRC_ALPHA]: "one-minus-src-alpha", [GL.DST_ALPHA]: "dst-alpha", [GL.ONE_MINUS_DST_ALPHA]: "one-minus-dst-alpha",
  [GL.CONSTANT_COLOR]: "constant", [GL.ONE_MINUS_CONSTANT_COLOR]: "one-minus-constant",
  [GL.CONSTANT_ALPHA]: "constant", [GL.ONE_MINUS_CONSTANT_ALPHA]: "one-minus-constant",
  [GL.SRC_ALPHA_SATURATE]: "src-alpha-saturated",
};
const EQUATION: Record<number, string> = {
  [GL.FUNC_ADD]: "add", [GL.FUNC_SUBTRACT]: "subtract", [GL.FUNC_REVERSE_SUBTRACT]: "reverse-subtract", [GL.MIN]: "min", [GL.MAX]: "max",
};
const COMPARE: Record<number, string> = {
  [GL.NEVER]: "never", [GL.LESS]: "less", [GL.EQUAL]: "equal", [GL.LEQUAL]: "less-equal",
  [GL.GREATER]: "greater", [GL.NOTEQUAL]: "not-equal", [GL.GEQUAL]: "greater-equal", [GL.ALWAYS]: "always",
};
const STENCIL_OP: Record<number, string> = {
  [GL.KEEP]: "keep", [GL.ZERO]: "zero", [GL.REPLACE]: "replace", [GL.INCR]: "increment-clamp", [GL.DECR]: "decrement-clamp",
  [GL.INVERT]: "invert", [GL.INCR_WRAP]: "increment-wrap", [GL.DECR_WRAP]: "decrement-wrap",
};
const WRAP: Record<number, string> = { [GL.REPEAT]: "repeat", [GL.CLAMP_TO_EDGE]: "clamp-to-edge", [GL.MIRRORED_REPEAT]: "mirror-repeat" };

const UNIFORM_ALIGN = 256;

/** What the current pass has been told already. */
function freshCur(): any {
  return { pipeline: null, vx: NaN, vy: 0, vw: 0, vh: 0, vn: 0, vf: 0, sx: -1, sy: 0, sw: 0, sh: 0, bc: [NaN, 0, 0, 0], stencilRef: -1, vb: [], vbo: [], ib: null, ibf: "" };
}
const RING_SIZE = 4 << 20;

// Draws a texture over the whole target: presenting (flipped) and mipmaps.
const BLIT_WGSL = `
struct Out { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var o: Out;
  o.pos = vec4f(p[i], 0.0, 1.0);
  o.uv = vec2f(p[i].x * 0.5 + 0.5, 0.5 - p[i].y * 0.5);
  return o;
}
@vertex fn vsFlip(@builtin(vertex_index) i: u32) -> Out {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var o: Out;
  o.pos = vec4f(p[i], 0.0, 1.0);
  o.uv = vec2f(p[i].x * 0.5 + 0.5, p[i].y * 0.5 + 0.5);
  return o;
}
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var s: sampler;
@fragment fn fs(i: Out) -> @location(0) vec4f { return textureSample(t, s, i.uv); }
@fragment fn fsOpaque(i: Out) -> @location(0) vec4f { return vec4f(textureSample(t, s, i.uv).rgb, 1.0); }
`;

// Clears with a draw: what loadOp cannot do (a scissor, a partial color mask).
const CLEAR_WGSL = `
struct C { color: vec4f, depth: f32 };
@group(0) @binding(0) var<uniform> c: C;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(p[i], c.depth, 1.0);
}
@fragment fn fs() -> @location(0) vec4f { return c.color; }
`;

export class WebGL2RenderingContext {
  canvas: any;
  device: any;
  queue: any;
  surface: any;
  surfaceFormat: string;
  features: Set<string>;
  attrs: any;
  drawingBufferWidth: number;
  drawingBufferHeight: number;
  drawingBufferColorSpace = "srgb";
  unpackColorSpace = "srgb";

  // Command recording.
  encoder: any = null;
  pass: any = null;
  passKey = "";
  passTarget: Target | null = null;
  batch = 0;
  pendingClears: Map<string, { color: number[] | null; depth: number | null; stencil: number | null; target: Target }> = new Map();
  // Per-pass dynamic state already set.
  cur = freshCur();
  /** Bumped by every change to state a pipeline is made from. */
  sv = 1;
  /** Bumped when a buffer's GPU object or a constant attribute changes. */
  bufEpoch = 0;
  /** GPU buffers to destroy once the commands that use them are submitted. */
  transient: any[] = [];
  offsetStrings: string[] = [];
  sigScratch: number[] = [];
  texScratch: WebGLTexture[] = [];
  unitScratch: number[] = [];
  defTarget: Target | null = null;

  ring: any;
  ringData: Uint8Array;
  ringF32: Float32Array;
  ringCursor = 0;
  ringDirty = 0;

  // Default framebuffer.
  fbColor: any = null;
  /** Drawn to the default framebuffer since the page last showed it (compositeTexture). */
  drawn = false;
  fbView: any = null;
  fbViewGen = -1;
  fbDepth: any = null;
  fbWidth = 0;
  fbHeight = 0;
  fbGen = 0;

  // GL state.
  err = GL.NO_ERROR;
  program: WebGLProgram | null = null;
  vao: WebGLVertexArrayObject;
  defaultVao: WebGLVertexArrayObject;
  arrayBuffer: WebGLBuffer | null = null;
  bufferBindings: Map<number, WebGLBuffer | null> = new Map();
  activeUnit = 0;
  units: Map<number, WebGLTexture | null>[] = [];
  samplers: (WebGLSampler | null)[] = [];
  drawFramebuffer: WebGLFramebuffer | null = null;
  readFramebuffer: WebGLFramebuffer | null = null;
  renderbuffer: WebGLRenderbuffer | null = null;
  constants: number[][] = [];

  vpRect = [0, 0, 0, 0];
  scRect = [0, 0, 0, 0];
  depthRangeNear = 0;
  depthRangeFar = 1;
  clearColorValue = [0, 0, 0, 0];
  clearDepthValue = 1;
  clearStencilValue = 0;
  caps: Map<number, boolean> = new Map();
  blendSrcRGB = GL.ONE;
  blendDstRGB = GL.ZERO;
  blendSrcA = GL.ONE;
  blendDstA = GL.ZERO;
  blendEqRGB = GL.FUNC_ADD;
  blendEqA = GL.FUNC_ADD;
  blendColorValue = [0, 0, 0, 0];
  colorMaskValue = [true, true, true, true];
  depthFuncValue = GL.LESS;
  depthMaskValue = true;
  cullFaceValue = GL.BACK;
  frontFaceValue = GL.CCW;
  stencil = [
    { func: GL.ALWAYS, ref: 0, mask: 0xffffffff, fail: GL.KEEP, zfail: GL.KEEP, zpass: GL.KEEP, writeMask: 0xffffffff },
    { func: GL.ALWAYS, ref: 0, mask: 0xffffffff, fail: GL.KEEP, zfail: GL.KEEP, zpass: GL.KEEP, writeMask: 0xffffffff },
  ];
  polygonOffsetFactor = 0;
  polygonOffsetUnits = 0;
  lineWidthValue = 1;
  pixelStore: Map<number, number> = new Map();

  pipelines: Map<string, any> = new Map();
  samplerCache: Map<string, any> = new Map();
  groups: Map<string, any> = new Map();
  dummies: Map<string, WebGLTexture> = new Map();
  blitModule: any = null;
  blitPipelines: Map<string, any> = new Map();
  clearModule: any = null;
  linearSampler: any = null;
  extensions: Map<string, any> = new Map();

  constructor(o: WebGL2Options) {
    this.device = o.device;
    this.queue = o.queue;
    this.surface = o.surface ?? null;
    this.surfaceFormat = o.surfaceFormat ?? "bgra8unorm";
    this.features = new Set(o.features ?? JSON.parse(deviceGetFeatures(o.device)));
    this.attrs = {
      alpha: o.alpha ?? true,
      depth: o.depth ?? true,
      stencil: o.stencil ?? false,
      antialias: false,
      premultipliedAlpha: o.premultipliedAlpha ?? true,
      preserveDrawingBuffer: o.preserveDrawingBuffer ?? false,
      powerPreference: "default",
      failIfMajorPerformanceCaveat: false,
      desynchronized: false,
    };
    this.canvas = o.canvas ?? { width: o.width, height: o.height, style: {}, addEventListener() {}, removeEventListener() {} };
    if (this.canvas.width === undefined) this.canvas.width = o.width;
    if (this.canvas.height === undefined) this.canvas.height = o.height;
    this.drawingBufferWidth = o.width;
    this.drawingBufferHeight = o.height;
    this.defaultVao = new WebGLVertexArrayObject();
    this.vao = this.defaultVao;
    for (let i = 0; i < 32; i++) {
      this.units.push(new Map());
      this.samplers.push(null);
    }
    for (let i = 0; i < 16; i++) this.constants.push([0, 0, 0, 1]);
    this.vpRect = [0, 0, o.width, o.height];
    this.scRect = [0, 0, o.width, o.height];
    this.caps.set(GL.DITHER, true);
    this.pixelStore.set(GL.UNPACK_ALIGNMENT, 4);
    this.pixelStore.set(GL.PACK_ALIGNMENT, 4);
    this.ring = deviceCreateBuffer(this.device, { size: RING_SIZE, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.ringData = new Uint8Array(RING_SIZE);
    this.ringF32 = new Float32Array(this.ringData.buffer);
    this.resizeDefault();
  }

  // ─── Errors, context ──────────────────────────────────────────────

  getError(): number {
    const e = this.err;
    this.err = GL.NO_ERROR;
    return e;
  }
  setError(e: number): void {
    if (this.err === GL.NO_ERROR) this.err = e;
  }
  isContextLost(): boolean {
    return false;
  }
  getContextAttributes(): any {
    return { ...this.attrs };
  }
  getSupportedExtensions(): string[] {
    const list = ["EXT_color_buffer_float", "EXT_color_buffer_half_float", "EXT_texture_filter_anisotropic", "KHR_parallel_shader_compile", "OES_texture_float_linear", "WEBGL_debug_renderer_info", "WEBGL_lose_context"];
    if (!this.features.has("float32-filterable")) list.splice(list.indexOf("OES_texture_float_linear"), 1);
    if (this.features.has("texture-compression-bc")) list.push("WEBGL_compressed_texture_s3tc", "WEBGL_compressed_texture_s3tc_srgb", "EXT_texture_compression_rgtc", "EXT_texture_compression_bptc");
    if (this.features.has("texture-compression-etc2")) list.push("WEBGL_compressed_texture_etc");
    if (this.features.has("texture-compression-astc")) list.push("WEBGL_compressed_texture_astc");
    return list;
  }
  getExtension(name: string): any {
    if (!this.getSupportedExtensions().includes(name)) return null;
    let e = this.extensions.get(name);
    if (e) return e;
    switch (name) {
      case "EXT_texture_filter_anisotropic": e = { TEXTURE_MAX_ANISOTROPY_EXT: 0x84fe, MAX_TEXTURE_MAX_ANISOTROPY_EXT: 0x84ff }; break;
      case "KHR_parallel_shader_compile": e = { COMPLETION_STATUS_KHR: 0x91b1 }; break;
      case "WEBGL_debug_renderer_info": e = { UNMASKED_VENDOR_WEBGL: 0x9245, UNMASKED_RENDERER_WEBGL: 0x9246 }; break;
      case "WEBGL_lose_context": e = { loseContext() {}, restoreContext() {} }; break;
      default: e = {};
    }
    this.extensions.set(name, e);
    return e;
  }
  getShaderPrecisionFormat(_shaderType: number, _precisionType: number): WebGLShaderPrecisionFormat {
    return new WebGLShaderPrecisionFormat();
  }

  getParameter(p: number): any {
    switch (p) {
      case GL.VERSION: return "WebGL 2.0 (@perryts/webgl2)";
      case GL.SHADING_LANGUAGE_VERSION: return "WebGL GLSL ES 3.00";
      case GL.VENDOR: return "Perry";
      case GL.RENDERER: return "@perryts/webgl2 on WebGPU";
      case 0x9245: return "Perry";
      case 0x9246: return "@perryts/webgl2 on WebGPU";
      case GL.MAX_TEXTURE_SIZE: return 8192;
      case GL.MAX_CUBE_MAP_TEXTURE_SIZE: return 8192;
      case GL.MAX_RENDERBUFFER_SIZE: return 8192;
      case GL.MAX_3D_TEXTURE_SIZE: return 2048;
      case GL.MAX_ARRAY_TEXTURE_LAYERS: return 256;
      case GL.MAX_TEXTURE_IMAGE_UNITS: return 16;
      case GL.MAX_VERTEX_TEXTURE_IMAGE_UNITS: return 16;
      case GL.MAX_COMBINED_TEXTURE_IMAGE_UNITS: return 32;
      case GL.MAX_VERTEX_ATTRIBS: return 16;
      case GL.MAX_VERTEX_UNIFORM_VECTORS: return 4096;
      case GL.MAX_FRAGMENT_UNIFORM_VECTORS: return 4096;
      case GL.MAX_VARYING_VECTORS: return 15;
      case GL.MAX_VARYING_COMPONENTS: return 60;
      case GL.MAX_SAMPLES: return 4;
      case GL.MAX_DRAW_BUFFERS: return 8;
      case GL.MAX_COLOR_ATTACHMENTS: return 8;
      case GL.MAX_ELEMENT_INDEX: return 0xffffffff;
      case GL.MAX_UNIFORM_BUFFER_BINDINGS: return 24;
      case GL.MAX_VIEWPORT_DIMS: return new Int32Array([8192, 8192]);
      case GL.ALIASED_LINE_WIDTH_RANGE: return new Float32Array([1, 1]);
      case GL.ALIASED_POINT_SIZE_RANGE: return new Float32Array([1, 1024]);
      case 0x84ff: return 16;
      case GL.VIEWPORT: return new Int32Array(this.vpRect);
      case GL.SCISSOR_BOX: return new Int32Array(this.scRect);
      case GL.COLOR_CLEAR_VALUE: return new Float32Array(this.clearColorValue);
      case GL.DEPTH_CLEAR_VALUE: return this.clearDepthValue;
      case GL.STENCIL_CLEAR_VALUE: return this.clearStencilValue;
      case GL.CURRENT_PROGRAM: return this.program;
      case GL.ARRAY_BUFFER_BINDING: return this.arrayBuffer;
      case GL.ELEMENT_ARRAY_BUFFER_BINDING: return this.vao.elements;
      case GL.VERTEX_ARRAY_BINDING: return this.vao === this.defaultVao ? null : this.vao;
      case GL.FRAMEBUFFER_BINDING: return this.drawFramebuffer;
      case GL.READ_FRAMEBUFFER_BINDING: return this.readFramebuffer;
      case GL.RENDERBUFFER_BINDING: return this.renderbuffer;
      case GL.ACTIVE_TEXTURE: return GL.TEXTURE0 + this.activeUnit;
      case GL.TEXTURE_BINDING_2D: return this.units[this.activeUnit].get(GL.TEXTURE_2D) ?? null;
      case GL.TEXTURE_BINDING_CUBE_MAP: return this.units[this.activeUnit].get(GL.TEXTURE_CUBE_MAP) ?? null;
      case GL.TEXTURE_BINDING_3D: return this.units[this.activeUnit].get(GL.TEXTURE_3D) ?? null;
      case GL.TEXTURE_BINDING_2D_ARRAY: return this.units[this.activeUnit].get(GL.TEXTURE_2D_ARRAY) ?? null;
      case GL.BLEND: case GL.DEPTH_TEST: case GL.CULL_FACE: case GL.SCISSOR_TEST: case GL.STENCIL_TEST:
      case GL.POLYGON_OFFSET_FILL: case GL.SAMPLE_ALPHA_TO_COVERAGE: case GL.DITHER: case GL.RASTERIZER_DISCARD:
        return this.isEnabled(p);
      case GL.DEPTH_FUNC: return this.depthFuncValue;
      case GL.DEPTH_WRITEMASK: return this.depthMaskValue;
      case GL.COLOR_WRITEMASK: return this.colorMaskValue.slice();
      case GL.CULL_FACE_MODE: return this.cullFaceValue;
      case GL.FRONT_FACE: return this.frontFaceValue;
      case GL.BLEND_COLOR: return new Float32Array(this.blendColorValue);
      case GL.BLEND_SRC_RGB: return this.blendSrcRGB;
      case GL.BLEND_DST_RGB: return this.blendDstRGB;
      case GL.BLEND_SRC_ALPHA: return this.blendSrcA;
      case GL.BLEND_DST_ALPHA: return this.blendDstA;
      case GL.BLEND_EQUATION_RGB: return this.blendEqRGB;
      case GL.BLEND_EQUATION_ALPHA: return this.blendEqA;
      case GL.DEPTH_RANGE: return new Float32Array([this.depthRangeNear, this.depthRangeFar]);
      case GL.LINE_WIDTH: return this.lineWidthValue;
      case GL.POLYGON_OFFSET_FACTOR: return this.polygonOffsetFactor;
      case GL.POLYGON_OFFSET_UNITS: return this.polygonOffsetUnits;
      case GL.UNPACK_FLIP_Y_WEBGL: case GL.UNPACK_PREMULTIPLY_ALPHA_WEBGL:
        return (this.pixelStore.get(p) ?? 0) !== 0;
      case GL.UNPACK_ALIGNMENT: case GL.PACK_ALIGNMENT: case GL.UNPACK_ROW_LENGTH: case GL.UNPACK_SKIP_ROWS:
      case GL.UNPACK_SKIP_PIXELS: case GL.UNPACK_IMAGE_HEIGHT: case GL.UNPACK_SKIP_IMAGES:
        return this.pixelStore.get(p) ?? 0;
      case GL.UNPACK_COLORSPACE_CONVERSION_WEBGL: return GL.BROWSER_DEFAULT_WEBGL;
      case GL.SAMPLES: return 0;
      case GL.SAMPLE_BUFFERS: return 0;
      case GL.RED_BITS: case GL.GREEN_BITS: case GL.BLUE_BITS: case GL.ALPHA_BITS: return 8;
      case GL.DEPTH_BITS: return this.attrs.depth ? 24 : 0;
      case GL.STENCIL_BITS: return this.attrs.stencil ? 8 : 0;
    }
    return null;
  }

  // ─── Command recording ────────────────────────────────────────────

  enc(): any {
    if (!this.encoder) this.encoder = deviceCreateCommandEncoder(this.device);
    return this.encoder;
  }

  endPass(): void {
    if (this.pass) {
      renderPassEnd(this.pass);
      this.pass = null;
      this.passKey = "";
      this.passTarget = null;
    }
  }

  /** Ends the pass and submits what was recorded; uniforms written first. */
  flush(): void {
    this.applyClears();
    this.endPass();
    if (this.ringDirty > 0) {
      queueWriteBuffer(this.queue, this.ring, 0, this.ringData.subarray(0, this.ringDirty));
      this.ringDirty = 0;
    }
    if (this.encoder) {
      queueSubmit(this.queue, JSON.stringify([commandEncoderFinish(this.encoder)]));
      this.encoder = null;
    }
    for (const b of this.transient) bufferDestroy(b);
    this.transient = [];
    this.ringCursor = 0;
    this.batch++;
  }

  /** A write to something read earlier in this batch must come after those reads. */
  beforeWrite(o: { batch: number }): void {
    if (o.batch === this.batch && (this.encoder || this.pass)) this.flush();
  }

  applyClears(): void {
    if (this.pendingClears.size === 0) return;
    const list = Array.from(this.pendingClears.values());
    for (const c of list) {
      this.ensurePass(c.target);
    }
    this.endPass();
  }

  ensurePass(t: Target): void {
    if (this.pass && this.passKey === t.key && !this.pendingClears.has(t.key)) return;
    this.endPass();
    const clear = this.pendingClears.get(t.key) ?? null;
    if (clear) this.pendingClears.delete(t.key);
    const colorAttachments = t.colors.map((c) => {
      const a: any = { view: c.view, storeOp: "store", loadOp: "load" };
      if (c.resolve) a.resolveTarget = c.resolve;
      if (clear && clear.color) {
        a.loadOp = "clear";
        a.clearValue = { r: clear.color[0], g: clear.color[1], b: clear.color[2], a: clear.color[3] };
      }
      return a;
    });
    const desc: any = { colorAttachments };
    if (t.depth) {
      const d: any = { view: t.depth.view };
      if (t.depth.hasDepth) {
        d.depthStoreOp = "store";
        d.depthLoadOp = clear && clear.depth !== null ? "clear" : "load";
        if (clear && clear.depth !== null) d.depthClearValue = clear.depth;
      }
      if (t.depth.stencil) {
        d.stencilStoreOp = "store";
        d.stencilLoadOp = clear && clear.stencil !== null ? "clear" : "load";
        if (clear && clear.stencil !== null) d.stencilClearValue = clear.stencil;
      }
      desc.depthStencilAttachment = d;
    }
    if (t.key.startsWith("default")) this.drawn = true;
    this.pass = commandEncoderBeginRenderPass(this.enc(), desc);
    this.passKey = t.key;
    this.passTarget = t;
    this.cur = freshCur();
  }

  // ─── Default framebuffer ──────────────────────────────────────────

  resizeDefault(): void {
    const w = Math.max(1, Math.floor(this.canvas.width || this.drawingBufferWidth));
    const h = Math.max(1, Math.floor(this.canvas.height || this.drawingBufferHeight));
    if (w === this.fbWidth && h === this.fbHeight && this.fbColor) return;
    // what was recorded may draw to the old buffers: submit it before they go
    if (this.encoder) this.flush();
    // a clear still waiting for the old buffers is moot: the new ones start cleared
    for (const k of Array.from(this.pendingClears.keys())) if (k.startsWith("default:")) this.pendingClears.delete(k);
    if (this.fbColor) textureDestroy(this.fbColor);
    if (this.fbDepth) textureDestroy(this.fbDepth);
    this.fbWidth = w;
    this.fbHeight = h;
    this.drawingBufferWidth = w;
    this.drawingBufferHeight = h;
    this.fbGen++;
    this.fbColor = deviceCreateTexture(this.device, {
      size: { width: w, height: h },
      format: "rgba8unorm",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
    } as any);
    this.fbDepth = null;
    if (this.attrs.depth || this.attrs.stencil) {
      this.fbDepth = deviceCreateTexture(this.device, {
        size: { width: w, height: h },
        format: this.attrs.stencil ? "depth24plus-stencil8" : "depth24plus",
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      } as any);
    }
    // A new drawing buffer is cleared.
    this.pendingClears.set(this.defaultKey(), { color: [0, 0, 0, 0], depth: 1, stencil: this.attrs.stencil ? 0 : null, target: this.defaultTarget() });
  }

  defaultKey(): string {
    return `default:${this.fbGen}`;
  }

  defaultTarget(): Target {
    const key = this.defaultKey();
    if (this.defTarget && this.defTarget.key === key) return this.defTarget;
    const df = this.attrs.stencil ? "depth24plus-stencil8" : "depth24plus";
    this.defTarget = {
      key,
      colors: [{ view: textureCreateView(this.fbColor), format: "rgba8unorm", resolve: null }],
      depth: this.fbDepth ? { view: textureCreateView(this.fbDepth), format: df, stencil: this.attrs.stencil, hasDepth: true } : null,
      width: this.fbWidth,
      height: this.fbHeight,
      samples: 1,
      fmtKey: `rgba8unorm|${this.fbDepth ? df : ""}|1`,
    };
    return this.defTarget;
  }

  /** The target draws go to now. */
  drawTarget(): Target | null {
    const fb = this.drawFramebuffer;
    if (!fb) {
      if (this.canvas.width !== this.fbWidth || this.canvas.height !== this.fbHeight) this.resizeDefault();
      return this.defaultTarget();
    }
    // The same attachments, none of them made again: the target worked out last time.
    const c = fb.cache;
    if (c && c.version === fb.version) {
      // The same attachments (a change bumps the version): an array, not the map's iterator.
      const atts = c.atts;
      let same = true;
      for (let i = 0; i < atts.length; i++) {
        const a = atts[i];
        const g = a.texture ? a.texture.gen : a.renderbuffer ? a.renderbuffer.gen : -1;
        if (c.gens[i] !== g) {
          same = false;
          break;
        }
      }
      if (same) return c.target;
    }
    const target = this.framebufferTarget(fb, true);
    if (target) {
      const atts = [...fb.attachments.values()];
      const gens = atts.map((a) => (a.texture ? a.texture.gen : a.renderbuffer ? a.renderbuffer.gen : -1));
      fb.cache = { version: fb.version, atts, gens, target };
    }
    return target;
  }

  attachmentView(a: Attachment): { view: any; format: string; width: number; height: number; samples: number; fmt: TexFormat; key: string } | null {
    if (a.renderbuffer) {
      const r = a.renderbuffer;
      if (!r.gpu || !r.fmt) return null;
      return { view: r.view, format: r.fmt.gpu, width: r.width, height: r.height, samples: r.samples, fmt: r.fmt, key: `r${r.id}.${r.gen}` };
    }
    const t = a.texture;
    if (!t || !t.gpu || !t.fmt) return null;
    const vk = `att:${a.level}:${a.layer}`;
    let view = t.views.get(vk);
    if (!view) {
      const d: any = { dimension: "2d", baseMipLevel: a.level, mipLevelCount: 1, baseArrayLayer: t.target === GL.TEXTURE_3D ? 0 : a.layer, arrayLayerCount: 1 };
      if (t.target === GL.TEXTURE_3D) {
        d.dimension = "3d";
        d.baseArrayLayer = 0;
      }
      view = textureCreateView(t.gpu, d);
      t.views.set(vk, view);
    }
    const w = Math.max(1, t.width >> a.level);
    const h = Math.max(1, t.height >> a.level);
    return { view, format: t.fmt.gpu, width: w, height: h, samples: 1, fmt: t.fmt, key: `t${t.id}.${t.gen}.${a.level}.${a.layer}` };
  }

  framebufferTarget(fb: WebGLFramebuffer, draw: boolean): Target | null {
    const colors: { view: any; format: string; resolve: any }[] = [];
    let key = `fb${fb.id}`;
    let width = 0;
    let height = 0;
    let samples = 1;
    const list = draw ? fb.drawBuffers : [fb.readBuffer];
    for (const b of list) {
      if (b === GL.NONE) continue;
      const a = fb.attachments.get(b);
      if (!a) continue;
      const v = this.attachmentView(a);
      if (!v) continue;
      colors.push({ view: v.view, format: v.format, resolve: null });
      key += `|${v.key}`;
      width = v.width;
      height = v.height;
      samples = v.samples;
    }
    let depth: Target["depth"] = null;
    const da = fb.attachments.get(GL.DEPTH_STENCIL_ATTACHMENT) ?? fb.attachments.get(GL.DEPTH_ATTACHMENT) ?? fb.attachments.get(GL.STENCIL_ATTACHMENT);
    if (da) {
      const v = this.attachmentView(da);
      if (v) {
        depth = { view: v.view, format: v.format, stencil: v.fmt.stencil, hasDepth: v.fmt.depth };
        key += `|d${v.key}`;
        if (!width) {
          width = v.width;
          height = v.height;
          samples = v.samples;
        }
      }
    }
    if (!width) return null;
    const fmtKey = `${colors.map((c) => c.format).join(",")}|${depth ? depth.format : ""}|${samples}`;
    return { key, colors, depth, width, height, samples, fmtKey };
  }

  /** Shows the default framebuffer in the surface (when there is one) and starts the next frame. */
  commit(): void {
    if (!this.surface) {
      this.flush();
      return;
    }
    this.applyClears();
    this.endPass();
    const tex = surfaceGetCurrentTexture(this.surface);
    if (tex) {
      const pipe = this.blitPipeline(this.surfaceFormat, true, !this.attrs.alpha);
      const group = deviceCreateBindGroup(this.device, {
        layout: renderPipelineGetBindGroupLayout(pipe, 0),
        entries: [
          { binding: 0, resource: textureCreateView(this.fbColor) },
          { binding: 1, resource: this.blitSampler() },
        ],
      });
      const p = commandEncoderBeginRenderPass(this.enc(), {
        colorAttachments: [{ view: textureCreateView(tex), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      });
      renderPassSetPipeline(p, pipe);
      renderPassSetBindGroup(p, 0, group);
      renderPassDraw(p, 3);
      renderPassEnd(p);
    }
    this.flush();
    if (tex) surfacePresent(this.surface);
    if (!this.attrs.preserveDrawingBuffer) {
      this.pendingClears.set(this.defaultKey(), { color: [0, 0, 0, 0], depth: 1, stencil: this.attrs.stencil ? 0 : null, target: this.defaultTarget() });
    }
  }

  /**
   * For a page that shows this canvas itself (with its other content): submits what was drawn
   * and returns the drawing buffer to show, rows from the bottom. A canvas that drew nothing since
   * it was last shown keeps its picture, as in a browser. Call frameShown() once it is on screen.
   */
  compositeTexture(): { texture: any; view: any; width: number; height: number; generation: number } {
    this.resizeDefault();
    const key = this.defaultKey();
    const kept = this.drawn ? null : this.pendingClears.get(key) ?? null;
    if (kept) this.pendingClears.delete(key);
    this.flush();
    if (kept) this.pendingClears.set(key, kept);
    if (this.fbView === null || this.fbViewGen !== this.fbGen) {
      this.fbView = textureCreateView(this.fbColor);
      this.fbViewGen = this.fbGen;
    }
    return { texture: this.fbColor, view: this.fbView, width: this.fbWidth, height: this.fbHeight, generation: this.fbGen };
  }

  /** The composited frame is on screen: the drawing buffer is cleared before the next drawing (unless preserveDrawingBuffer). */
  frameShown(): void {
    if (this.drawn && !this.attrs.preserveDrawingBuffer) {
      this.pendingClears.set(this.defaultKey(), { color: [0, 0, 0, 0], depth: 1, stencil: this.attrs.stencil ? 0 : null, target: this.defaultTarget() });
    }
    this.drawn = false;
  }

  /** readPixels without blocking: the default framebuffer, or the bound read framebuffer. Rows from the bottom, as in WebGL. */
  async readPixelsAsync(x: number, y: number, w: number, h: number): Promise<Uint8Array> {
    let tex: any = this.fbColor;
    let bytes = 4;
    const fb = this.readFramebuffer;
    let level = 0;
    let layer = 0;
    if (fb) {
      const a = fb.attachments.get(fb.readBuffer);
      if (!a || !a.texture || !a.texture.gpu) throw new Error("readPixelsAsync: no texture to read");
      tex = a.texture.gpu;
      bytes = a.texture.fmt ? a.texture.fmt.bytes : 4;
      level = a.level;
      layer = a.layer;
    }
    this.flush();
    const row = Math.ceil((w * bytes) / 256) * 256;
    const buf = deviceCreateBuffer(this.device, { size: row * h, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const e = deviceCreateCommandEncoder(this.device);
    commandEncoderCopyTextureToBuffer(e, {
      source: { texture: tex, mipLevel: level, origin: { x, y, z: layer } },
      destination: { buffer: buf, bytesPerRow: row, rowsPerImage: h },
      size: { width: w, height: h },
    } as any);
    queueSubmit(this.queue, JSON.stringify([commandEncoderFinish(e)]));
    await bufferMapAsync(buf, 1);
    const m = bufferGetMappedRange(buf);
    const out = new Uint8Array(w * h * bytes);
    for (let r = 0; r < h; r++) out.set(m.subarray(r * row, r * row + w * bytes), r * w * bytes);
    bufferUnmap(buf);
    bufferDestroy(buf);
    return out;
  }

  readPixels(): void {
    unsupported("readPixels (synchronous); use readPixelsAsync");
  }

  blitSampler(): any {
    if (!this.linearSampler) this.linearSampler = deviceCreateSampler(this.device, { magFilter: "linear", minFilter: "linear" });
    return this.linearSampler;
  }

  blitPipeline(format: string, flip: boolean, opaque: boolean): any {
    const key = `${format}:${flip}:${opaque}`;
    let p = this.blitPipelines.get(key);
    if (p) return p;
    if (!this.blitModule) this.blitModule = deviceCreateShaderModule(this.device, BLIT_WGSL);
    p = deviceCreateRenderPipeline(this.device, {
      layout: "auto",
      vertex: { module: this.blitModule, entryPoint: flip ? "vsFlip" : "vs" },
      fragment: { module: this.blitModule, entryPoint: opaque ? "fsOpaque" : "fs", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
    } as any);
    this.blitPipelines.set(key, p);
    return p;
  }

  // ─── State ────────────────────────────────────────────────────────

  enable(cap: number): void {
    if (this.caps.get(cap) !== true) {
      this.caps.set(cap, true);
      this.sv++;
    }
  }
  disable(cap: number): void {
    if (this.caps.get(cap) === true) {
      this.caps.set(cap, false);
      this.sv++;
    }
  }
  isEnabled(cap: number): boolean {
    return this.caps.get(cap) ?? false;
  }
  viewport(x: number, y: number, w: number, h: number): void {
    this.vpRect = [x, y, w, h];
  }
  scissor(x: number, y: number, w: number, h: number): void {
    this.scRect = [x, y, w, h];
  }
  depthRange(n: number, f: number): void {
    this.depthRangeNear = n;
    this.depthRangeFar = f;
  }
  clearColor(r: number, g: number, b: number, a: number): void {
    this.clearColorValue = [r, g, b, a];
  }
  clearDepth(d: number): void {
    this.clearDepthValue = d;
  }
  clearStencil(s: number): void {
    this.clearStencilValue = s;
  }
  colorMask(r: boolean, g: boolean, b: boolean, a: boolean): void {
    this.sv++;
    this.colorMaskValue = [r, g, b, a];
  }
  depthFunc(f: number): void {
    this.sv++;
    this.depthFuncValue = f;
  }
  depthMask(m: boolean): void {
    this.sv++;
    this.depthMaskValue = m;
  }
  cullFace(m: number): void {
    this.sv++;
    this.cullFaceValue = m;
  }
  frontFace(m: number): void {
    this.sv++;
    this.frontFaceValue = m;
  }
  blendColor(r: number, g: number, b: number, a: number): void {
    this.blendColorValue = [r, g, b, a];
  }
  blendEquation(m: number): void {
    this.sv++;
    this.blendEqRGB = m;
    this.blendEqA = m;
  }
  blendEquationSeparate(rgb: number, a: number): void {
    this.sv++;
    this.blendEqRGB = rgb;
    this.blendEqA = a;
  }
  blendFunc(s: number, d: number): void {
    this.sv++;
    this.blendSrcRGB = s;
    this.blendSrcA = s;
    this.blendDstRGB = d;
    this.blendDstA = d;
  }
  blendFuncSeparate(sr: number, dr: number, sa: number, da: number): void {
    this.sv++;
    this.blendSrcRGB = sr;
    this.blendDstRGB = dr;
    this.blendSrcA = sa;
    this.blendDstA = da;
  }
  stencilFunc(func: number, ref: number, mask: number): void {
    this.stencilFuncSeparate(GL.FRONT_AND_BACK, func, ref, mask);
  }
  stencilFuncSeparate(face: number, func: number, ref: number, mask: number): void {
    this.sv++;
    for (const i of this.faces(face)) {
      this.stencil[i].func = func;
      this.stencil[i].ref = ref;
      this.stencil[i].mask = mask;
    }
  }
  stencilOp(fail: number, zfail: number, zpass: number): void {
    this.stencilOpSeparate(GL.FRONT_AND_BACK, fail, zfail, zpass);
  }
  stencilOpSeparate(face: number, fail: number, zfail: number, zpass: number): void {
    this.sv++;
    for (const i of this.faces(face)) {
      this.stencil[i].fail = fail;
      this.stencil[i].zfail = zfail;
      this.stencil[i].zpass = zpass;
    }
  }
  stencilMask(m: number): void {
    this.stencilMaskSeparate(GL.FRONT_AND_BACK, m);
  }
  stencilMaskSeparate(face: number, m: number): void {
    this.sv++;
    for (const i of this.faces(face)) this.stencil[i].writeMask = m;
  }
  faces(face: number): number[] {
    return face === GL.FRONT ? [0] : face === GL.BACK ? [1] : [0, 1];
  }
  polygonOffset(factor: number, units: number): void {
    this.sv++;
    this.polygonOffsetFactor = factor;
    this.polygonOffsetUnits = units;
  }
  lineWidth(w: number): void {
    this.lineWidthValue = w;
  }
  pixelStorei(p: number, v: any): void {
    this.pixelStore.set(p, typeof v === "boolean" ? (v ? 1 : 0) : v);
  }
  hint(): void {}
  sampleCoverage(): void {}
  finish(): void {
    this.flush();
  }

  // ─── Clearing ─────────────────────────────────────────────────────

  clear(mask: number): void {
    const t = this.drawTarget();
    if (!t) return;
    const color = (mask & GL.COLOR_BUFFER_BIT) !== 0 && t.colors.length > 0;
    const depth = (mask & GL.DEPTH_BUFFER_BIT) !== 0 && t.depth !== null && t.depth.hasDepth && this.depthMaskValue;
    const stencil = (mask & GL.STENCIL_BUFFER_BIT) !== 0 && t.depth !== null && t.depth.stencil;
    if (!color && !depth && !stencil) return;
    const scissored = this.isEnabled(GL.SCISSOR_TEST) &&
      (this.scRect[0] > 0 || this.scRect[1] > 0 || this.scRect[0] + this.scRect[2] < t.width || this.scRect[1] + this.scRect[3] < t.height);
    const partialMask = color && !(this.colorMaskValue[0] && this.colorMaskValue[1] && this.colorMaskValue[2] && this.colorMaskValue[3]);
    if (scissored || partialMask || (stencil && (this.stencil[0].writeMask & 0xff) !== 0xff)) {
      this.clearWithDraw(t, color, depth, stencil);
      return;
    }
    if (this.pass && this.passKey === t.key) this.endPass();
    const prev = this.pendingClears.get(t.key);
    this.pendingClears.set(t.key, {
      color: color ? this.clearColorValue.slice() : prev ? prev.color : null,
      depth: depth ? this.clearDepthValue : prev ? prev.depth : null,
      stencil: stencil ? this.clearStencilValue & 0xff : prev ? prev.stencil : null,
      target: t,
    });
  }

  clearWithDraw(t: Target, color: boolean, depth: boolean, stencil: boolean): void {
    this.ensurePass(t);
    if (!this.clearModule) this.clearModule = deviceCreateShaderModule(this.device, CLEAR_WGSL);
    const mask = color ? (this.colorMaskValue[0] ? 1 : 0) | (this.colorMaskValue[1] ? 2 : 0) | (this.colorMaskValue[2] ? 4 : 0) | (this.colorMaskValue[3] ? 8 : 0) : 0;
    const key = `clear|${t.colors.map((c) => c.format).join(",")}|${t.depth ? t.depth.format : ""}|${mask}|${depth}|${stencil}|${t.samples}`;
    let pipe = this.pipelines.get(key);
    if (!pipe) {
      const d: any = {
        layout: "auto",
        vertex: { module: this.clearModule, entryPoint: "vs" },
        fragment: { module: this.clearModule, entryPoint: "fs", targets: t.colors.map((c) => ({ format: c.format, writeMask: mask })) },
        primitive: { topology: "triangle-list" },
        multisample: { count: t.samples },
      };
      if (t.depth) {
        const face = { compare: "always", failOp: "keep", depthFailOp: "keep", passOp: stencil ? "replace" : "keep" };
        d.depthStencil = { format: t.depth.format, depthWriteEnabled: depth, depthCompare: "always", stencilFront: face, stencilBack: face, stencilWriteMask: this.stencil[0].writeMask & 0xff };
      }
      pipe = deviceCreateRenderPipeline(this.device, d);
      this.pipelines.set(key, pipe);
    }
    const data = new Float32Array(8);
    data.set(this.clearColorValue, 0);
    data[4] = this.clearDepthValue;
    const buf = deviceCreateBuffer(this.device, { size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    queueWriteBuffer(this.queue, buf, 0, new Uint8Array(data.buffer));
    const group = deviceCreateBindGroup(this.device, { layout: renderPipelineGetBindGroupLayout(pipe, 0), entries: [{ binding: 0, resource: { buffer: buf } }] });
    renderPassSetPipeline(this.pass, pipe);
    renderPassSetBindGroup(this.pass, 0, group);
    this.setViewportScissor(t, true);
    if (stencil) {
      renderPassSetStencilReference(this.pass, this.clearStencilValue & 0xff);
      this.cur.stencilRef = this.clearStencilValue & 0xff;
    }
    renderPassDraw(this.pass, 3);
    this.cur = freshCur();
  }

  setViewportScissor(t: Target, fullViewport: boolean): void {
    const vp = fullViewport ? [0, 0, t.width, t.height] : this.vpRect;
    // WebGPU wants the viewport inside the target's limits and a non-zero size.
    const vx = Math.max(-t.width, vp[0]);
    const vy = Math.max(-t.height, vp[1]);
    const vw = Math.max(1, Math.min(vp[2], 2 * t.width));
    const vh = Math.max(1, Math.min(vp[3], 2 * t.height));
    const c = this.cur;
    if (vx !== c.vx || vy !== c.vy || vw !== c.vw || vh !== c.vh || this.depthRangeNear !== c.vn || this.depthRangeFar !== c.vf) {
      renderPassSetViewport(this.pass, vx, vy, vw, vh, this.depthRangeNear, this.depthRangeFar);
      c.vx = vx; c.vy = vy; c.vw = vw; c.vh = vh; c.vn = this.depthRangeNear; c.vf = this.depthRangeFar;
    }
    let sx = 0;
    let sy = 0;
    let sw = t.width;
    let sh = t.height;
    if (this.isEnabled(GL.SCISSOR_TEST)) {
      sx = Math.min(Math.max(0, this.scRect[0]), t.width);
      sy = Math.min(Math.max(0, this.scRect[1]), t.height);
      sw = Math.max(0, Math.min(this.scRect[0] + this.scRect[2], t.width) - sx);
      sh = Math.max(0, Math.min(this.scRect[1] + this.scRect[3], t.height) - sy);
    }
    if (sx !== c.sx || sy !== c.sy || sw !== c.sw || sh !== c.sh) {
      renderPassSetScissorRect(this.pass, sx, sy, sw, sh);
      c.sx = sx; c.sy = sy; c.sw = sw; c.sh = sh;
    }
  }

  // ─── Buffers ──────────────────────────────────────────────────────

  createBuffer(): WebGLBuffer {
    return new WebGLBuffer();
  }
  deleteBuffer(b: WebGLBuffer | null): void {
    if (!b || b.deleted) return;
    b.deleted = true;
    if (b.gpu) {
      if (b.batch === this.batch) this.flush();
      bufferDestroy(b.gpu);
      b.gpu = null;
      this.bufEpoch++;
    }
  }
  isBuffer(b: any): boolean {
    return b instanceof WebGLBuffer && !b.deleted;
  }
  bindBuffer(target: number, b: WebGLBuffer | null): void {
    if (target === GL.ARRAY_BUFFER) this.arrayBuffer = b;
    else if (target === GL.ELEMENT_ARRAY_BUFFER) {
      this.vao.elements = b;
      this.vao.version++;
    }
    else this.bufferBindings.set(target, b);
  }
  bound(target: number): WebGLBuffer | null {
    if (target === GL.ARRAY_BUFFER) return this.arrayBuffer;
    if (target === GL.ELEMENT_ARRAY_BUFFER) return this.vao.elements;
    return this.bufferBindings.get(target) ?? null;
  }
  bufferData(target: number, data: any, usage: number, srcOffset?: number, length?: number): void {
    const b = this.bound(target);
    if (!b) return this.setError(GL.INVALID_OPERATION);
    let bytes: Uint8Array;
    if (typeof data === "number") bytes = new Uint8Array(data);
    else if (data === null || data === undefined) bytes = new Uint8Array(0);
    else bytes = this.viewBytes(data, srcOffset, length);
    this.beforeWrite(b);
    const size = Math.max(4, Math.ceil(bytes.length / 4) * 4);
    if (!b.gpu || b.size !== size) {
      if (b.gpu) bufferDestroy(b.gpu);
      this.bufEpoch++;
      b.gpu = deviceCreateBuffer(this.device, {
        size,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE,
      });
      b.size = size;
    }
    b.data = new Uint8Array(size);
    b.data.set(bytes);
    b.gen++;
    queueWriteBuffer(this.queue, b.gpu, 0, b.data);
  }
  bufferSubData(target: number, offset: number, data: any, srcOffset?: number, length?: number): void {
    const b = this.bound(target);
    if (!b || !b.gpu) return this.setError(GL.INVALID_OPERATION);
    const bytes = this.viewBytes(data, srcOffset, length);
    if (offset + bytes.length > b.data.length) return this.setError(GL.INVALID_VALUE);
    this.beforeWrite(b);
    b.data.set(bytes, offset);
    b.gen++;
    const start = offset & ~3;
    const end = Math.min(b.data.length, (offset + bytes.length + 3) & ~3);
    queueWriteBuffer(this.queue, b.gpu, start, b.data.subarray(start, end));
  }
  getBufferSubData(target: number, srcByteOffset: number, dst: any, dstOffset?: number, length?: number): void {
    const b = this.bound(target);
    if (!b) return this.setError(GL.INVALID_OPERATION);
    const out = this.viewBytes(dst, dstOffset, length);
    out.set(b.data.subarray(srcByteOffset, srcByteOffset + out.length));
  }
  copyBufferSubData(readTarget: number, writeTarget: number, readOffset: number, writeOffset: number, size: number): void {
    const r = this.bound(readTarget);
    const w = this.bound(writeTarget);
    if (!r || !w) return this.setError(GL.INVALID_OPERATION);
    this.beforeWrite(w);
    w.data.set(r.data.subarray(readOffset, readOffset + size), writeOffset);
    w.gen++;
    const start = writeOffset & ~3;
    const end = Math.min(w.data.length, (writeOffset + size + 3) & ~3);
    queueWriteBuffer(this.queue, w.gpu, start, w.data.subarray(start, end));
  }
  /** The bytes of an ArrayBufferView, from `srcOffset` elements, `length` elements long. */
  viewBytes(data: any, srcOffset?: number, length?: number): Uint8Array {
    if (data instanceof ArrayBuffer) return new Uint8Array(data);
    const per = data.BYTES_PER_ELEMENT ?? 1;
    const off = (srcOffset ?? 0) * per;
    const len = length ? length * per : data.byteLength - off;
    return new Uint8Array(data.buffer, data.byteOffset + off, len);
  }

  // ─── Vertex arrays and attributes ─────────────────────────────────

  createVertexArray(): WebGLVertexArrayObject {
    return new WebGLVertexArrayObject();
  }
  deleteVertexArray(v: WebGLVertexArrayObject | null): void {
    if (!v) return;
    v.deleted = true;
    if (this.vao === v) this.vao = this.defaultVao;
  }
  isVertexArray(v: any): boolean {
    return v instanceof WebGLVertexArrayObject && !v.deleted;
  }
  bindVertexArray(v: WebGLVertexArrayObject | null): void {
    this.vao = v ?? this.defaultVao;
  }
  enableVertexAttribArray(i: number): void {
    this.vao.attribs[i].enabled = true;
    this.vao.version++;
  }
  disableVertexAttribArray(i: number): void {
    this.vao.attribs[i].enabled = false;
    this.vao.version++;
  }
  vertexAttribPointer(i: number, size: number, type: number, normalized: boolean, stride: number, offset: number): void {
    const a = this.vao.attribs[i];
    a.buffer = this.arrayBuffer;
    a.size = size;
    a.type = type;
    a.normalized = normalized;
    a.integer = false;
    a.stride = stride;
    a.offset = offset;
    this.vao.version++;
  }
  vertexAttribIPointer(i: number, size: number, type: number, stride: number, offset: number): void {
    this.vertexAttribPointer(i, size, type, false, stride, offset);
    this.vao.attribs[i].integer = true;
    this.vao.version++;
  }
  vertexAttribDivisor(i: number, d: number): void {
    this.vao.attribs[i].divisor = d;
    this.vao.version++;
  }
  vertexAttrib1f(i: number, x: number): void {
    this.bufEpoch++;
    this.constants[i] = [x, 0, 0, 1];
  }
  vertexAttrib2f(i: number, x: number, y: number): void {
    this.bufEpoch++;
    this.constants[i] = [x, y, 0, 1];
  }
  vertexAttrib3f(i: number, x: number, y: number, z: number): void {
    this.bufEpoch++;
    this.constants[i] = [x, y, z, 1];
  }
  vertexAttrib4f(i: number, x: number, y: number, z: number, w: number): void {
    this.bufEpoch++;
    this.constants[i] = [x, y, z, w];
  }
  vertexAttrib1fv(i: number, v: any): void {
    this.bufEpoch++;
    this.constants[i] = [v[0], 0, 0, 1];
  }
  vertexAttrib2fv(i: number, v: any): void {
    this.bufEpoch++;
    this.constants[i] = [v[0], v[1], 0, 1];
  }
  vertexAttrib3fv(i: number, v: any): void {
    this.bufEpoch++;
    this.constants[i] = [v[0], v[1], v[2], 1];
  }
  vertexAttrib4fv(i: number, v: any): void {
    this.bufEpoch++;
    this.constants[i] = [v[0], v[1], v[2], v[3]];
  }
  getVertexAttrib(i: number, p: number): any {
    const a = this.vao.attribs[i];
    switch (p) {
      case GL.VERTEX_ATTRIB_ARRAY_ENABLED: return a.enabled;
      case GL.VERTEX_ATTRIB_ARRAY_SIZE: return a.size;
      case GL.VERTEX_ATTRIB_ARRAY_TYPE: return a.type;
      case GL.VERTEX_ATTRIB_ARRAY_NORMALIZED: return a.normalized;
      case GL.VERTEX_ATTRIB_ARRAY_STRIDE: return a.stride;
      case GL.VERTEX_ATTRIB_ARRAY_BUFFER_BINDING: return a.buffer;
      case GL.VERTEX_ATTRIB_ARRAY_DIVISOR: return a.divisor;
      case GL.VERTEX_ATTRIB_ARRAY_INTEGER: return a.integer;
      case GL.CURRENT_VERTEX_ATTRIB: return new Float32Array(this.constants[i]);
    }
    return null;
  }

  // ─── Shaders and programs ─────────────────────────────────────────

  createShader(type: number): WebGLShader {
    return new WebGLShader(type);
  }
  deleteShader(s: WebGLShader | null): void {
    if (s) s.deleted = true;
  }
  isShader(s: any): boolean {
    return s instanceof WebGLShader && !s.deleted;
  }
  shaderSource(s: WebGLShader, src: string): void {
    s.source = src;
    s.compiled = false;
  }
  compileShader(s: WebGLShader): void {
    // Translated with its partner at link time.
    s.compiled = true;
  }
  getShaderParameter(s: WebGLShader, p: number): any {
    if (p === GL.COMPILE_STATUS) return s.compiled;
    if (p === GL.SHADER_TYPE) return s.type;
    if (p === GL.DELETE_STATUS) return s.deleted;
    if (p === 0x91b1) return true;
    return null;
  }
  getShaderInfoLog(_s: WebGLShader): string {
    return "";
  }
  getShaderSource(s: WebGLShader): string {
    return s.source;
  }
  createProgram(): WebGLProgram {
    return new WebGLProgram();
  }
  deleteProgram(p: WebGLProgram | null): void {
    if (p) p.deleted = true;
  }
  isProgram(p: any): boolean {
    return p instanceof WebGLProgram && !p.deleted;
  }
  attachShader(p: WebGLProgram, s: WebGLShader): void {
    if (!p.shaders.includes(s)) p.shaders.push(s);
  }
  detachShader(p: WebGLProgram, s: WebGLShader): void {
    p.shaders = p.shaders.filter((x) => x !== s);
  }
  getAttachedShaders(p: WebGLProgram): WebGLShader[] {
    return p.shaders.slice();
  }
  bindAttribLocation(_p: WebGLProgram, _i: number, _name: string): void {
    // Locations are the translator's: getAttribLocation gives them.
  }
  linkProgram(p: WebGLProgram): void {
    const vs = p.shaders.find((s) => s.type === GL.VERTEX_SHADER);
    const fs = p.shaders.find((s) => s.type === GL.FRAGMENT_SHADER);
    p.linked = false;
    p.variants = [null, null];
    if (!vs || !fs) {
      p.log = "a program needs a vertex and a fragment shader";
      return;
    }
    p.vsSource = vs.source;
    p.fsSource = fs.source;
    const t = JSON.parse(glslToWgsl(vs.source, fs.source, 0));
    if (t.error !== undefined) {
      p.log = t.error;
      return;
    }
    p.log = "";
    p.linked = true;
    p.uniformSize = Math.max(16, t.uniformSize);
    p.data = new ArrayBuffer(p.uniformSize);
    p.f32 = new Float32Array(p.data);
    p.i32 = new Int32Array(p.data);
    p.u8 = new Uint8Array(p.data);
    p.uniforms = t.uniforms;
    for (const u of p.uniforms) {
      const s = shapeOf(u.type);
      u.kind = u.type === "bool" || u.type.startsWith("bvec") ? 2 : u.type === "int" || u.type === "uint" || u.type.startsWith("ivec") || u.type.startsWith("uvec") ? 1 : 0;
      u.comps = s.comps;
      u.cols = s.cols;
      u.rows = s.rows;
    }
    p.attributes = t.attributes;
    p.textures = t.textures;
    p.units = new Map();
    p.active = [];
    for (const u of p.uniforms) p.active.push(new WebGLActiveInfo(u.name, u.count, GL_TYPES[u.type] ?? GL.FLOAT));
    // Samplers: an array's elements are listed one by one; WebGL lists `name[0]` with its size.
    const seen = new Map<string, WebGLActiveInfo>();
    for (const x of p.textures) {
      const base = x.name.replace(/\[\d+\]$/, "");
      const isArray = base !== x.name;
      const existing = seen.get(base);
      if (existing) {
        existing.size++;
        continue;
      }
      const info = new WebGLActiveInfo(isArray ? `${base}[0]` : base, 1, GL_TYPES[x.type] ?? GL.SAMPLER_2D);
      seen.set(base, info);
      p.active.push(info);
      p.units.set(x.name, 0);
    }
    for (const x of p.textures) p.units.set(x.name, 0);
    p.variants[0] = this.makeVariant(t, false);
  }
  makeVariant(t: any, points: boolean): Variant {
    const attrs: VAttr[] = [];
    for (const a of t.attributes) {
      const ty: string = a.type;
      const mat = ty.startsWith("mat");
      const last = Number(ty.charAt(ty.length - 1));
      attrs.push({
        location: a.location,
        cols: mat ? Number(ty.charAt(3)) : 1,
        comps: Number.isNaN(last) ? 1 : last,
        intShader: ty === "int" || ty === "uint" || ty.startsWith("ivec") || ty.startsWith("uvec"),
      });
    }
    const texs: VTex[] = [];
    for (const x of t.textures) {
      const ty: string = x.type;
      texs.push({
        name: x.name,
        type: ty,
        textureBinding: x.textureBinding,
        samplerBinding: x.samplerBinding,
        target: ty.includes("Cube") ? GL.TEXTURE_CUBE_MAP : ty.includes("Array") ? GL.TEXTURE_2D_ARRAY : ty.includes("3D") ? GL.TEXTURE_3D : GL.TEXTURE_2D,
        shadow: ty.includes("Shadow"),
      });
    }
    const size = Math.max(16, t.uniformSize, points && t.pointViewportOffset !== undefined ? t.pointViewportOffset + 8 : 0);
    return {
      id: nextId++,
      points,
      t,
      vs: deviceCreateShaderModule(this.device, t.vertex),
      fs: deviceCreateShaderModule(this.device, t.fragment),
      layouts: new Map(),
      attrs,
      texs,
      ringSize: Math.ceil(size / 16) * 16,
      ringAlloc: Math.ceil(size / UNIFORM_ALIGN) * UNIFORM_ALIGN,
      pc: null,
      group: null,
      groupTarget: "",
      layoutKey: "",
      pl: null,
      sig: [],
    };
  }
  variant(p: WebGLProgram, points: boolean): Variant | null {
    const i = points ? 1 : 0;
    if (!p.variants[i]) {
      const t = JSON.parse(glslToWgsl(p.vsSource, p.fsSource, i));
      if (t.error !== undefined) return null;
      p.variants[i] = this.makeVariant(t, points);
    }
    return p.variants[i];
  }
  getProgramParameter(p: WebGLProgram, n: number): any {
    switch (n) {
      case GL.LINK_STATUS: return p.linked;
      case GL.VALIDATE_STATUS: return p.linked;
      case GL.DELETE_STATUS: return p.deleted;
      case GL.ATTACHED_SHADERS: return p.shaders.length;
      case GL.ACTIVE_UNIFORMS: return p.active.length;
      case GL.ACTIVE_ATTRIBUTES: return p.attributes.length;
      case GL.ACTIVE_UNIFORM_BLOCKS: return 0;
      case GL.TRANSFORM_FEEDBACK_VARYINGS: return 0;
      case 0x91b1: return true;
    }
    return null;
  }
  getProgramInfoLog(p: WebGLProgram): string {
    return p.log;
  }
  validateProgram(_p: WebGLProgram): void {}
  useProgram(p: WebGLProgram | null): void {
    this.program = p;
  }
  getActiveUniform(p: WebGLProgram, i: number): WebGLActiveInfo | null {
    return p.active[i] ?? null;
  }
  getActiveAttrib(p: WebGLProgram, i: number): WebGLActiveInfo | null {
    const a = p.attributes[i];
    return a ? new WebGLActiveInfo(a.name, 1, GL_TYPES[a.type] ?? GL.FLOAT) : null;
  }
  getAttribLocation(p: WebGLProgram, name: string): number {
    const a = p.attributes.find((x) => x.name === name);
    return a ? a.location : -1;
  }
  getFragDataLocation(_p: WebGLProgram, _name: string): number {
    return 0;
  }
  getUniformLocation(p: WebGLProgram, name: string): WebGLUniformLocation | null {
    if (!p.linked) return null;
    // `a[2]` is element 2 of `a[0]`; `a` is `a[0]`.
    let index = 0;
    let base = name;
    const m = /^(.*)\[(\d+)\]$/.exec(name);
    if (m) {
      base = m[1];
      index = Number(m[2]);
    }
    for (const u of p.uniforms) {
      if (u.name === name || (u.count > 1 && (u.name === `${base}[0]`))) {
        return new WebGLUniformLocation(p, u, null, u.name === name ? 0 : index);
      }
      if (u.count === 1 && u.name === `${name}[0]`) return new WebGLUniformLocation(p, u, null, 0);
    }
    for (const x of p.textures) {
      if (x.name === name || x.name === `${name}[0]`) return new WebGLUniformLocation(p, null, x.name.replace(/\[\d+\]$/, ""), index);
      if (x.name === `${base}[${index}]`) return new WebGLUniformLocation(p, null, base, index);
    }
    return null;
  }
  getUniform(p: WebGLProgram, loc: WebGLUniformLocation): any {
    if (!loc.info) return p.units.get(loc.sampler ?? "") ?? 0;
    const u = loc.info;
    const s = shapeOf(u.type);
    const at = (u.offset + loc.index * u.stride) / 4;
    if (s.comps === 1) return u.type === "bool" ? p.i32[at] !== 0 : u.type === "int" || u.type === "uint" ? p.i32[at] : p.f32[at];
    return p.f32.slice(at, at + s.comps);
  }

  // Uniform writes go into the program's copy; each draw uploads it.
  writeUniform(loc: WebGLUniformLocation | null, v: ArrayLike<number>, isInt: boolean, transpose = false): void {
    if (!loc) return;
    const p = loc.program;
    if (p !== this.program) return this.setError(GL.INVALID_OPERATION);
    if (!loc.info) {
      // Samplers: texture units.
      const base = loc.sampler ?? "";
      for (let k = 0; k < v.length; k++) {
        const name = p.textures.some((x) => x.name === `${base}[${loc.index + k}]`) ? `${base}[${loc.index + k}]` : base;
        p.units.set(name, v[k]);
      }
      return;
    }
    const u = loc.info;
    const comps = u.comps;
    let elems = Math.floor(v.length / comps);
    if (elems < 1) elems = 1;
    if (elems > u.count - loc.index) elems = u.count - loc.index;
    const f32 = p.f32;
    if (u.cols > 1) {
      const cs = u.columnStride >> 2;
      const rows = u.rows;
      const cols = u.cols;
      const src: Float32Array = v instanceof Float32Array ? v : new Float32Array(v as any);
      // Columns packed as given: copied in one go.
      if (!transpose && cs === rows && u.stride === comps * 4) {
        const base = (u.offset + loc.index * u.stride) >> 2;
        f32.set(elems * comps === src.length ? src : src.subarray(0, elems * comps), base);
        return;
      }
      for (let e = 0; e < elems; e++) {
        const base = (u.offset + (loc.index + e) * u.stride) >> 2;
        const so = e * comps;
        for (let c = 0; c < cols; c++) {
          for (let r = 0; r < rows; r++) {
            f32[base + c * cs + r] = src[so + (transpose ? r * cols + c : c * rows + r)];
          }
        }
      }
      return;
    }
    if (u.kind === 0) {
      const src: Float32Array = v instanceof Float32Array ? v : new Float32Array(v as any);
      if (u.stride === comps * 4 || elems === 1) {
        const base = (u.offset + loc.index * u.stride) >> 2;
        if (elems === 1) {
          for (let c = 0; c < comps; c++) f32[base + c] = src[c];
        } else {
          f32.set(src.subarray(0, elems * comps), base);
        }
        return;
      }
      for (let e = 0; e < elems; e++) {
        const base = (u.offset + (loc.index + e) * u.stride) >> 2;
        for (let c = 0; c < comps; c++) f32[base + c] = src[e * comps + c];
      }
      return;
    }
    const i32 = p.i32;
    for (let e = 0; e < elems; e++) {
      const base = (u.offset + (loc.index + e) * u.stride) >> 2;
      for (let c = 0; c < comps; c++) {
        const x = v[e * comps + c];
        i32[base + c] = u.kind === 2 ? (x ? 1 : 0) : isInt ? x : Math.trunc(x);
      }
    }
  }
  uniform1f(l: WebGLUniformLocation | null, x: number): void { this.writeUniform(l, [x], false); }
  uniform2f(l: WebGLUniformLocation | null, x: number, y: number): void { this.writeUniform(l, [x, y], false); }
  uniform3f(l: WebGLUniformLocation | null, x: number, y: number, z: number): void { this.writeUniform(l, [x, y, z], false); }
  uniform4f(l: WebGLUniformLocation | null, x: number, y: number, z: number, w: number): void { this.writeUniform(l, [x, y, z, w], false); }
  uniform1i(l: WebGLUniformLocation | null, x: number): void { this.writeUniform(l, [x], true); }
  uniform2i(l: WebGLUniformLocation | null, x: number, y: number): void { this.writeUniform(l, [x, y], true); }
  uniform3i(l: WebGLUniformLocation | null, x: number, y: number, z: number): void { this.writeUniform(l, [x, y, z], true); }
  uniform4i(l: WebGLUniformLocation | null, x: number, y: number, z: number, w: number): void { this.writeUniform(l, [x, y, z, w], true); }
  uniform1ui(l: WebGLUniformLocation | null, x: number): void { this.writeUniform(l, [x], true); }
  uniform2ui(l: WebGLUniformLocation | null, x: number, y: number): void { this.writeUniform(l, [x, y], true); }
  uniform3ui(l: WebGLUniformLocation | null, x: number, y: number, z: number): void { this.writeUniform(l, [x, y, z], true); }
  uniform4ui(l: WebGLUniformLocation | null, x: number, y: number, z: number, w: number): void { this.writeUniform(l, [x, y, z, w], true); }
  uniform1fv(l: WebGLUniformLocation | null, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), false); }
  uniform2fv(l: WebGLUniformLocation | null, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), false); }
  uniform3fv(l: WebGLUniformLocation | null, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), false); }
  uniform4fv(l: WebGLUniformLocation | null, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), false); }
  uniform1iv(l: WebGLUniformLocation | null, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), true); }
  uniform2iv(l: WebGLUniformLocation | null, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), true); }
  uniform3iv(l: WebGLUniformLocation | null, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), true); }
  uniform4iv(l: WebGLUniformLocation | null, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), true); }
  uniform1uiv(l: WebGLUniformLocation | null, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), true); }
  uniform2uiv(l: WebGLUniformLocation | null, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), true); }
  uniform3uiv(l: WebGLUniformLocation | null, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), true); }
  uniform4uiv(l: WebGLUniformLocation | null, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), true); }
  uniformMatrix2fv(l: WebGLUniformLocation | null, t: boolean, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), false, t); }
  uniformMatrix3fv(l: WebGLUniformLocation | null, t: boolean, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), false, t); }
  uniformMatrix4fv(l: WebGLUniformLocation | null, t: boolean, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), false, t); }
  uniformMatrix2x3fv(l: WebGLUniformLocation | null, t: boolean, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), false, t); }
  uniformMatrix2x4fv(l: WebGLUniformLocation | null, t: boolean, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), false, t); }
  uniformMatrix3x2fv(l: WebGLUniformLocation | null, t: boolean, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), false, t); }
  uniformMatrix3x4fv(l: WebGLUniformLocation | null, t: boolean, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), false, t); }
  uniformMatrix4x2fv(l: WebGLUniformLocation | null, t: boolean, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), false, t); }
  uniformMatrix4x3fv(l: WebGLUniformLocation | null, t: boolean, v: any, o?: number, n?: number): void { this.writeUniform(l, this.slice(v, o, n), false, t); }
  slice(v: any, o?: number, n?: number): ArrayLike<number> {
    if (o === undefined && n === undefined) return v;
    const start = o ?? 0;
    return Array.prototype.slice.call(v, start, n ? start + n : undefined);
  }

  // ─── Textures ─────────────────────────────────────────────────────

  createTexture(): WebGLTexture {
    return new WebGLTexture();
  }
  deleteTexture(t: WebGLTexture | null): void {
    if (!t || t.deleted) return;
    t.deleted = true;
    if (t.gpu) {
      if (t.batch === this.batch) this.flush();
      textureDestroy(t.gpu);
      t.gpu = null;
    }
    this.dropGroups(t);
    for (const u of this.units) for (const [k, v] of u) if (v === t) u.set(k, null);
  }
  isTexture(t: any): boolean {
    return t instanceof WebGLTexture && !t.deleted;
  }
  activeTexture(unit: number): void {
    this.activeUnit = unit - GL.TEXTURE0;
  }
  bindTexture(target: number, t: WebGLTexture | null): void {
    if (t && !t.target) t.target = target;
    this.units[this.activeUnit].set(target, t);
  }
  boundTexture(target: number): WebGLTexture | null {
    const key = target >= GL.TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL.TEXTURE_CUBE_MAP_NEGATIVE_Z ? GL.TEXTURE_CUBE_MAP : target;
    return this.units[this.activeUnit].get(key) ?? null;
  }
  texParameteri(target: number, p: number, v: number): void {
    const t = this.boundTexture(target);
    if (!t) return this.setError(GL.INVALID_OPERATION);
    switch (p) {
      case GL.TEXTURE_MIN_FILTER: t.minFilter = v; break;
      case GL.TEXTURE_MAG_FILTER: t.magFilter = v; break;
      case GL.TEXTURE_WRAP_S: t.wrapS = v; break;
      case GL.TEXTURE_WRAP_T: t.wrapT = v; break;
      case GL.TEXTURE_WRAP_R: t.wrapR = v; break;
      case GL.TEXTURE_COMPARE_MODE: t.compareMode = v; break;
      case GL.TEXTURE_COMPARE_FUNC: t.compareFunc = v; break;
      case GL.TEXTURE_BASE_LEVEL: t.baseLevel = v; break;
      case GL.TEXTURE_MAX_LEVEL: t.maxLevel = v; break;
      case GL.TEXTURE_MIN_LOD: t.minLod = v; break;
      case GL.TEXTURE_MAX_LOD: t.maxLod = v; break;
      case 0x84fe: t.anisotropy = v; break;
    }
    t.pgen++;
  }
  texParameterf(target: number, p: number, v: number): void {
    this.texParameteri(target, p, v);
  }
  getTexParameter(target: number, p: number): any {
    const t = this.boundTexture(target);
    if (!t) return null;
    switch (p) {
      case GL.TEXTURE_MIN_FILTER: return t.minFilter;
      case GL.TEXTURE_MAG_FILTER: return t.magFilter;
      case GL.TEXTURE_WRAP_S: return t.wrapS;
      case GL.TEXTURE_WRAP_T: return t.wrapT;
      case GL.TEXTURE_WRAP_R: return t.wrapR;
      case GL.TEXTURE_IMMUTABLE_FORMAT: return t.immutable;
      case GL.TEXTURE_IMMUTABLE_LEVELS: return t.immutable ? t.levels : 0;
    }
    return null;
  }

  /** (Re)creates a texture's GPU storage. */
  allocTexture(t: WebGLTexture, fmt: TexFormat, internal: number, w: number, h: number, d: number, levels: number): void {
    if (t.gpu && t.fmt && t.fmt.gpu === fmt.gpu && t.width === w && t.height === h && t.depth === d && t.levels >= levels) return;
    if (t.gpu) {
      if (t.batch === this.batch) this.flush();
      textureDestroy(t.gpu);
    }
    t.fmt = fmt;
    t.internal = internal;
    t.width = w;
    t.height = h;
    t.depth = d;
    t.levels = levels;
    t.layers = t.target === GL.TEXTURE_CUBE_MAP ? 6 : t.target === GL.TEXTURE_2D_ARRAY ? d : 1;
    let usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC;
    if (fmt.renderable) usage |= GPUTextureUsage.RENDER_ATTACHMENT;
    t.gpu = deviceCreateTexture(this.device, {
      size: { width: w, height: h, depthOrArrayLayers: t.target === GL.TEXTURE_3D || t.target === GL.TEXTURE_2D_ARRAY ? d : t.layers },
      mipLevelCount: levels,
      dimension: t.target === GL.TEXTURE_3D ? "3d" : "2d",
      format: fmt.gpu,
      usage,
    } as any);
    t.views = new Map();
    t.gen++;
    this.dropGroups(t);
  }

  dropGroups(t: WebGLTexture): void {
    for (const k of t.groupKeys) this.groups.delete(k);
    t.groupKeys = [];
  }

  /** Mip levels a texture of this size can have. */
  fullLevels(w: number, h: number, d: number): number {
    return Math.floor(Math.log2(Math.max(w, h, d))) + 1;
  }

  texImage2D(target: number, level: number, internal: number, a: any, b: any, c: any, d?: any, e?: any, f?: any, g?: any): void {
    // texImage2D(target, level, internal, width, height, border, format, type, pixels[, offset])
    // texImage2D(target, level, internal, format, type, source)
    if (d === undefined) {
      const src = this.imageSource(c);
      this.texImage(target, level, internal, src.width, src.height, 1, a, b, src.data, 0, true);
      return;
    }
    this.texImage(target, level, internal, a, b, 1, d, e, f ?? null, g ?? 0, false);
  }
  texImage3D(target: number, level: number, internal: number, w: number, h: number, depth: number, _border: number, format: number, type: number, pixels: any, offset?: number): void {
    this.texImage(target, level, internal, w, h, depth, format, type, pixels ?? null, offset ?? 0, false);
  }
  texStorage2D(target: number, levels: number, internal: number, w: number, h: number): void {
    // GLsizei arguments go through WebIDL's integer conversion, as in a browser: three passes
    // log2(size) + 1 unrounded.
    levels = toInt(levels); w = toInt(w); h = toInt(h);
    if (levels < 1 || w < 1 || h < 1) return this.setError(GL.INVALID_VALUE);
    if (levels > this.fullLevels(w, h, 1)) return this.setError(GL.INVALID_OPERATION);
    const t = this.boundTexture(target);
    if (!t) return this.setError(GL.INVALID_OPERATION);
    const fmt = texFormat(internal, this.formatOf(internal), this.typeOf(internal), this.features.has("float32-filterable"));
    if (!fmt) return unsupported(`texture format 0x${internal.toString(16)}`);
    this.allocTexture(t, fmt, internal, w, h, 1, levels);
    t.immutable = true;
  }
  texStorage3D(target: number, levels: number, internal: number, w: number, h: number, depth: number): void {
    levels = toInt(levels); w = toInt(w); h = toInt(h); depth = toInt(depth);
    if (levels < 1 || w < 1 || h < 1 || depth < 1) return this.setError(GL.INVALID_VALUE);
    if (levels > this.fullLevels(w, h, target === GL.TEXTURE_3D ? depth : 1)) return this.setError(GL.INVALID_OPERATION);
    const t = this.boundTexture(target);
    if (!t) return this.setError(GL.INVALID_OPERATION);
    const fmt = texFormat(internal, this.formatOf(internal), this.typeOf(internal), this.features.has("float32-filterable"));
    if (!fmt) return unsupported(`texture format 0x${internal.toString(16)}`);
    this.allocTexture(t, fmt, internal, w, h, depth, levels);
    t.immutable = true;
  }
  texSubImage2D(target: number, level: number, x: number, y: number, a: any, b: any, c: any, d?: any, e?: any, f?: any): void {
    // texSubImage2D(target, level, x, y, width, height, format, type, pixels[, offset])
    // texSubImage2D(target, level, x, y, format, type, source)
    const t = this.boundTexture(target);
    if (!t || !t.gpu || !t.fmt) return this.setError(GL.INVALID_OPERATION);
    if (d === undefined) {
      const src = this.imageSource(c);
      this.upload(t, target, level, x, y, 0, src.width, src.height, 1, src.data, 0, true);
      return;
    }
    this.upload(t, target, level, x, y, 0, a, b, 1, e, f ?? 0, false);
  }
  texSubImage3D(target: number, level: number, x: number, y: number, z: number, w: number, h: number, depth: number, _format: number, _type: number, pixels: any, offset?: number): void {
    const t = this.boundTexture(target);
    if (!t || !t.gpu || !t.fmt) return this.setError(GL.INVALID_OPERATION);
    this.upload(t, target, level, x, y, z, w, h, depth, pixels, offset ?? 0, false);
  }
  compressedTexImage2D(): void {
    unsupported("compressed textures");
  }
  compressedTexSubImage2D(): void {
    unsupported("compressed textures");
  }
  copyTexImage2D(): void {
    unsupported("copyTexImage2D");
  }
  copyTexSubImage2D(): void {
    unsupported("copyTexSubImage2D");
  }

  formatOf(internal: number): number {
    switch (internal) {
      case GL.DEPTH_COMPONENT16: case GL.DEPTH_COMPONENT24: case GL.DEPTH_COMPONENT32F: return GL.DEPTH_COMPONENT;
      case GL.DEPTH24_STENCIL8: case GL.DEPTH32F_STENCIL8: return GL.DEPTH_STENCIL;
      default: return GL.RGBA;
    }
  }
  typeOf(internal: number): number {
    switch (internal) {
      case GL.RGBA16F: case GL.RGB16F: case GL.R16F: case GL.RG16F: case GL.R11F_G11F_B10F: return GL.HALF_FLOAT;
      case GL.RGBA32F: case GL.RGB32F: case GL.R32F: case GL.RG32F: case GL.DEPTH_COMPONENT32F: return GL.FLOAT;
      case GL.DEPTH_COMPONENT16: return GL.UNSIGNED_SHORT;
      case GL.DEPTH_COMPONENT24: return GL.UNSIGNED_INT;
      case GL.DEPTH24_STENCIL8: return GL.UNSIGNED_INT_24_8;
      default: return GL.UNSIGNED_BYTE;
    }
  }

  /** Pixels of an image-like source: `{ width, height, data }` (RGBA8, rows from the top, as ImageData). */
  imageSource(src: any): { width: number; height: number; data: Uint8Array } {
    if (!src) return unsupported("a texture source of null");
    if (typeof src.getImageDataForWebGL === "function") return src.getImageDataForWebGL();
    if (src.data && src.width !== undefined) {
      const d = src.data;
      return { width: src.width, height: src.height, data: new Uint8Array(d.buffer, d.byteOffset, d.byteLength) };
    }
    return unsupported(`texture source ${src.constructor ? src.constructor.name : typeof src}`);
  }

  texImage(target: number, level: number, internal: number, w: number, h: number, depth: number, format: number, type: number, pixels: any, offset: number, isImage: boolean): void {
    const t = this.boundTexture(target);
    if (!t) return this.setError(GL.INVALID_OPERATION);
    const fmt = texFormat(internal, format, type, this.features.has("float32-filterable"));
    if (!fmt) return unsupported(`texture format 0x${internal.toString(16)} / 0x${format.toString(16)} / 0x${type.toString(16)}`);
    if (level === 0) {
      const levels = t.immutable ? t.levels : fmt.renderable && !fmt.depth ? this.fullLevels(w, h, t.target === GL.TEXTURE_3D ? depth : 1) : 1;
      this.allocTexture(t, fmt, internal, w, h, depth, levels);
    } else if (!t.gpu) {
      return this.setError(GL.INVALID_OPERATION);
    }
    if (pixels) this.upload(t, target, level, 0, 0, 0, w, h, depth, pixels, offset, isImage);
  }

  /** Writes texels: converted to the WebGPU format, flipped and premultiplied as UNPACK_* says. */
  upload(t: WebGLTexture, target: number, level: number, x: number, y: number, z: number, w: number, h: number, depth: number, pixels: any, offset: number, isImage: boolean): void {
    const fmt = t.fmt;
    if (!fmt || w === 0 || h === 0) return;
    if (level >= t.levels) return;
    this.beforeWrite(t);
    const src = isImage ? (pixels as Uint8Array) : this.viewBytes(pixels, offset);
    const srcBytes = isImage ? 4 : fmt.srcBytes;
    const align = isImage ? 1 : this.pixelStore.get(GL.UNPACK_ALIGNMENT) ?? 4;
    const rowLen = (this.pixelStore.get(GL.UNPACK_ROW_LENGTH) || w) * srcBytes;
    const srcRow = Math.ceil(rowLen / align) * align;
    const flip = (this.pixelStore.get(GL.UNPACK_FLIP_Y_WEBGL) ?? 0) !== 0;
    const premul = (this.pixelStore.get(GL.UNPACK_PREMULTIPLY_ALPHA_WEBGL) ?? 0) !== 0 && fmt.gpu.startsWith("rgba8");
    const dstRow = w * fmt.bytes;
    const out = new Uint8Array(dstRow * h * depth);
    for (let layer = 0; layer < depth; layer++) {
      for (let r = 0; r < h; r++) {
        // An image's rows start at its top: WebGL puts its first row at the bottom unless flipped.
        const sr = flip ? h - 1 - r : r;
        const so = layer * srcRow * h + sr * srcRow;
        const d = (layer * h + r) * dstRow;
        if (fmt.convert && !isImage) fmt.convert(src, so, out, d, w);
        else out.set(src.subarray(so, so + dstRow), d);
        if (premul) {
          for (let i = d; i < d + dstRow; i += 4) {
            const a = out[i + 3] / 255;
            out[i] = Math.round(out[i] * a);
            out[i + 1] = Math.round(out[i + 1] * a);
            out[i + 2] = Math.round(out[i + 2] * a);
          }
        }
      }
    }
    const face = target >= GL.TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL.TEXTURE_CUBE_MAP_NEGATIVE_Z ? target - GL.TEXTURE_CUBE_MAP_POSITIVE_X : 0;
    queueWriteTexture(
      this.queue,
      {
        destination: { texture: t.gpu, mipLevel: level, origin: { x, y, z: t.target === GL.TEXTURE_CUBE_MAP ? face : z } },
        dataLayout: { offset: 0, bytesPerRow: dstRow, rowsPerImage: h },
        size: { width: w, height: h, depthOrArrayLayers: depth },
      } as any,
      out,
    );
  }

  generateMipmap(target: number): void {
    const t = this.boundTexture(target);
    if (!t || !t.gpu || !t.fmt) return this.setError(GL.INVALID_OPERATION);
    if (!t.fmt.renderable || !t.fmt.filterable || t.levels < 2 || t.target === GL.TEXTURE_3D) return;
    this.flush();
    const pipe = this.blitPipeline(t.fmt.gpu, false, false);
    const e = this.enc();
    for (let layer = 0; layer < t.layers; layer++) {
      for (let l = 1; l < t.levels; l++) {
        const src = textureCreateView(t.gpu, { dimension: "2d", baseMipLevel: l - 1, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1 } as any);
        const dst = textureCreateView(t.gpu, { dimension: "2d", baseMipLevel: l, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1 } as any);
        const group = deviceCreateBindGroup(this.device, {
          layout: renderPipelineGetBindGroupLayout(pipe, 0),
          entries: [{ binding: 0, resource: src }, { binding: 1, resource: this.blitSampler() }],
        });
        const p = commandEncoderBeginRenderPass(e, { colorAttachments: [{ view: dst, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } }] });
        renderPassSetPipeline(p, pipe);
        renderPassSetBindGroup(p, 0, group);
        renderPassDraw(p, 3);
        renderPassEnd(p);
      }
    }
    t.batch = this.batch;
  }

  // ─── Samplers ─────────────────────────────────────────────────────

  createSampler(): WebGLSampler {
    return new WebGLSampler();
  }
  deleteSampler(s: WebGLSampler | null): void {
    if (s) s.deleted = true;
  }
  isSampler(s: any): boolean {
    return s instanceof WebGLSampler && !s.deleted;
  }
  bindSampler(unit: number, s: WebGLSampler | null): void {
    this.samplers[unit] = s;
  }
  samplerParameteri(s: WebGLSampler, p: number, v: number): void {
    s.params.set(p, v);
    s.gen++;
  }
  samplerParameterf(s: WebGLSampler, p: number, v: number): void {
    s.params.set(p, v);
    s.gen++;
  }
  getSamplerParameter(s: WebGLSampler, p: number): any {
    return s.params.get(p) ?? null;
  }

  /** The WebGPU sampler for a texture on a unit (a bound WebGLSampler wins). */
  gpuSampler(t: WebGLTexture, unit: number, comparison: boolean, filterable: boolean): any {
    const s = this.samplers[unit];
    const g = (p: number, d: number): number => (s && s.params.has(p) ? (s.params.get(p) as number) : d);
    const min = g(GL.TEXTURE_MIN_FILTER, t.minFilter);
    const mag = g(GL.TEXTURE_MAG_FILTER, t.magFilter);
    const linear = (f: number): boolean => f === GL.LINEAR || f === GL.LINEAR_MIPMAP_LINEAR || f === GL.LINEAR_MIPMAP_NEAREST;
    const mips = min !== GL.NEAREST && min !== GL.LINEAR;
    const mipLinear = min === GL.LINEAR_MIPMAP_LINEAR || min === GL.NEAREST_MIPMAP_LINEAR;
    const d: any = {
      addressModeU: WRAP[g(GL.TEXTURE_WRAP_S, t.wrapS)] ?? "repeat",
      addressModeV: WRAP[g(GL.TEXTURE_WRAP_T, t.wrapT)] ?? "repeat",
      addressModeW: WRAP[g(GL.TEXTURE_WRAP_R, t.wrapR)] ?? "repeat",
      magFilter: filterable && linear(mag) ? "linear" : "nearest",
      minFilter: filterable && linear(min) ? "linear" : "nearest",
      mipmapFilter: filterable && mips && mipLinear ? "linear" : "nearest",
      lodMinClamp: Math.max(0, g(GL.TEXTURE_MIN_LOD, t.minLod)),
      lodMaxClamp: mips ? Math.min(32, g(GL.TEXTURE_MAX_LOD, t.maxLod)) : 0,
    };
    if (comparison) d.compare = COMPARE[g(GL.TEXTURE_COMPARE_FUNC, t.compareFunc)] ?? "less-equal";
    const an = g(0x84fe, t.anisotropy);
    if (an > 1 && d.magFilter === "linear" && d.minFilter === "linear" && d.mipmapFilter === "linear") d.maxAnisotropy = Math.min(16, Math.floor(an));
    const key = JSON.stringify(d);
    let smp = this.samplerCache.get(key);
    if (!smp) {
      smp = deviceCreateSampler(this.device, d);
      this.samplerCache.set(key, smp);
    }
    return smp;
  }

  // ─── Framebuffers and renderbuffers ───────────────────────────────

  createFramebuffer(): WebGLFramebuffer {
    return new WebGLFramebuffer();
  }
  deleteFramebuffer(f: WebGLFramebuffer | null): void {
    if (!f) return;
    f.deleted = true;
    if (this.drawFramebuffer === f) this.drawFramebuffer = null;
    if (this.readFramebuffer === f) this.readFramebuffer = null;
  }
  isFramebuffer(f: any): boolean {
    return f instanceof WebGLFramebuffer && !f.deleted;
  }
  bindFramebuffer(target: number, f: WebGLFramebuffer | null): void {
    if (target === GL.FRAMEBUFFER || target === GL.DRAW_FRAMEBUFFER) this.drawFramebuffer = f;
    if (target === GL.FRAMEBUFFER || target === GL.READ_FRAMEBUFFER) this.readFramebuffer = f;
  }
  boundFramebuffer(target: number): WebGLFramebuffer | null {
    return target === GL.READ_FRAMEBUFFER ? this.readFramebuffer : this.drawFramebuffer;
  }
  framebufferTexture2D(target: number, attachment: number, texTarget: number, t: WebGLTexture | null, level: number): void {
    const f = this.boundFramebuffer(target);
    if (!f) return this.setError(GL.INVALID_OPERATION);
    f.version++;
    if (!t) {
      f.attachments.delete(attachment);
      return;
    }
    const layer = texTarget >= GL.TEXTURE_CUBE_MAP_POSITIVE_X && texTarget <= GL.TEXTURE_CUBE_MAP_NEGATIVE_Z ? texTarget - GL.TEXTURE_CUBE_MAP_POSITIVE_X : 0;
    f.attachments.set(attachment, { texture: t, renderbuffer: null, level, layer });
    f.version++;
  }
  framebufferTextureLayer(target: number, attachment: number, t: WebGLTexture | null, level: number, layer: number): void {
    const f = this.boundFramebuffer(target);
    if (!f) return this.setError(GL.INVALID_OPERATION);
    f.version++;
    if (!t) {
      f.attachments.delete(attachment);
      return;
    }
    f.attachments.set(attachment, { texture: t, renderbuffer: null, level, layer });
    f.version++;
  }
  framebufferRenderbuffer(target: number, attachment: number, _rbTarget: number, r: WebGLRenderbuffer | null): void {
    const f = this.boundFramebuffer(target);
    if (!f) return this.setError(GL.INVALID_OPERATION);
    f.version++;
    if (!r) {
      f.attachments.delete(attachment);
      return;
    }
    f.attachments.set(attachment, { texture: null, renderbuffer: r, level: 0, layer: 0 });
    f.version++;
  }
  checkFramebufferStatus(target: number): number {
    const f = this.boundFramebuffer(target);
    if (!f) return GL.FRAMEBUFFER_COMPLETE;
    return f.attachments.size > 0 ? GL.FRAMEBUFFER_COMPLETE : GL.FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT;
  }
  drawBuffers(list: number[]): void {
    const f = this.drawFramebuffer;
    if (!f) return;
    f.drawBuffers = Array.from(list);
    f.version++;
  }
  readBuffer(src: number): void {
    if (this.readFramebuffer) {
      this.readFramebuffer.readBuffer = src;
      this.readFramebuffer.version++;
    }
  }
  invalidateFramebuffer(): void {}
  invalidateSubFramebuffer(): void {}
  getFramebufferAttachmentParameter(target: number, attachment: number, p: number): any {
    const f = this.boundFramebuffer(target);
    const a = f ? f.attachments.get(attachment) : null;
    if (!a) return p === GL.FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE ? GL.NONE : null;
    if (p === GL.FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE) return a.texture ? GL.TEXTURE : GL.RENDERBUFFER;
    if (p === GL.FRAMEBUFFER_ATTACHMENT_OBJECT_NAME) return a.texture ?? a.renderbuffer;
    if (p === GL.FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL) return a.level;
    return null;
  }

  createRenderbuffer(): WebGLRenderbuffer {
    return new WebGLRenderbuffer();
  }
  deleteRenderbuffer(r: WebGLRenderbuffer | null): void {
    if (!r) return;
    r.deleted = true;
    if (r.gpu) {
      this.flush();
      textureDestroy(r.gpu);
      r.gpu = null;
    }
  }
  isRenderbuffer(r: any): boolean {
    return r instanceof WebGLRenderbuffer && !r.deleted;
  }
  bindRenderbuffer(_target: number, r: WebGLRenderbuffer | null): void {
    this.renderbuffer = r;
  }
  renderbufferStorage(target: number, internal: number, w: number, h: number): void {
    this.renderbufferStorageMultisample(target, 0, internal, w, h);
  }
  renderbufferStorageMultisample(_target: number, samples: number, internal: number, w: number, h: number): void {
    const r = this.renderbuffer;
    if (!r) return this.setError(GL.INVALID_OPERATION);
    const fmt = texFormat(internal, this.formatOf(internal), this.typeOf(internal), true);
    if (!fmt) return unsupported(`renderbuffer format 0x${internal.toString(16)}`);
    if (r.gpu) {
      this.flush();
      textureDestroy(r.gpu);
    }
    r.fmt = fmt;
    r.internal = internal;
    r.width = w;
    r.height = h;
    r.samples = samples > 1 ? 4 : 1;
    r.gpu = deviceCreateTexture(this.device, {
      size: { width: w, height: h },
      format: fmt.gpu,
      sampleCount: r.samples,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | (r.samples === 1 ? GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING : 0),
    } as any);
    r.view = textureCreateView(r.gpu);
    r.gen++;
  }
  getRenderbufferParameter(_target: number, p: number): any {
    const r = this.renderbuffer;
    if (!r) return null;
    switch (p) {
      case GL.RENDERBUFFER_WIDTH: return r.width;
      case GL.RENDERBUFFER_HEIGHT: return r.height;
      case GL.RENDERBUFFER_SAMPLES: return r.samples > 1 ? r.samples : 0;
      case GL.RENDERBUFFER_INTERNAL_FORMAT: return r.internal;
    }
    return null;
  }
  getInternalformatParameter(_target: number, _internal: number, p: number): any {
    return p === GL.SAMPLES ? new Int32Array([4]) : null;
  }

  blitFramebuffer(sx0: number, sy0: number, sx1: number, sy1: number, dx0: number, dy0: number, dx1: number, dy1: number, mask: number, _filter: number): void {
    const read = this.readFramebuffer;
    const src = read ? this.framebufferTarget(read, false) : null;
    const dst = this.drawTarget();
    if (!dst) return;
    if (!read || !src) return unsupported("blitFramebuffer from the default framebuffer");
    const sameSize = sx1 - sx0 === dx1 - dx0 && sy1 - sy0 === dy1 - dy0 && sx0 === 0 && sy0 === 0 && dx0 === 0 && dy0 === 0;
    if ((mask & GL.COLOR_BUFFER_BIT) && src.colors.length && dst.colors.length) {
      if (src.samples > 1) {
        if (!sameSize) return unsupported("a scaled blit from a multisampled framebuffer");
        // A resolve: a pass that only resolves the multisampled image into the destination.
        this.applyClears();
        this.endPass();
        const p = commandEncoderBeginRenderPass(this.enc(), { colorAttachments: [{ view: src.colors[0].view, resolveTarget: dst.colors[0].view, loadOp: "load", storeOp: "store" }] });
        renderPassEnd(p);
      } else {
        const a = read.attachments.get(read.readBuffer);
        const tex = a ? a.texture ?? null : null;
        if (!tex || !tex.gpu) return unsupported("blitFramebuffer from a renderbuffer");
        this.ensurePass(dst);
        const pipe = this.blitPipeline(dst.colors[0].format, false, false);
        const view = textureCreateView(tex.gpu, { dimension: "2d", baseMipLevel: a!.level, mipLevelCount: 1, baseArrayLayer: a!.layer, arrayLayerCount: 1 } as any);
        const group = deviceCreateBindGroup(this.device, {
          layout: renderPipelineGetBindGroupLayout(pipe, 0),
          entries: [{ binding: 0, resource: view }, { binding: 1, resource: this.blitSampler() }],
        });
        renderPassSetPipeline(this.pass, pipe);
        renderPassSetBindGroup(this.pass, 0, group);
        renderPassSetViewport(this.pass, Math.min(dx0, dx1), Math.min(dy0, dy1), Math.abs(dx1 - dx0), Math.abs(dy1 - dy0), 0, 1);
        renderPassSetScissorRect(this.pass, 0, 0, dst.width, dst.height);
        renderPassDraw(this.pass, 3);
        this.cur = freshCur();
        tex.batch = this.batch;
      }
    }
  }

  // ─── Queries, sync, transform feedback, uniform blocks ────────────

  createQuery(): WebGLQuery { return unsupported("queries"); }
  createTransformFeedback(): WebGLTransformFeedback { return unsupported("transform feedback"); }
  fenceSync(): WebGLSync { return unsupported("fenceSync"); }
  getUniformBlockIndex(): number { return GL.INVALID_INDEX; }
  uniformBlockBinding(): void { unsupported("uniform blocks"); }
  bindBufferBase(target: number, _index: number, b: WebGLBuffer | null): void {
    if (target === GL.UNIFORM_BUFFER || target === GL.TRANSFORM_FEEDBACK_BUFFER) return unsupported("uniform blocks");
    this.bufferBindings.set(target, b);
  }
  bindBufferRange(): void { unsupported("uniform blocks"); }

  // ─── Drawing ──────────────────────────────────────────────────────

  drawArrays(mode: number, first: number, count: number): void {
    this.draw(mode, first, count, false, 0, 0, 1);
  }
  drawArraysInstanced(mode: number, first: number, count: number, instances: number): void {
    this.draw(mode, first, count, false, 0, 0, instances);
  }
  drawElements(mode: number, count: number, type: number, offset: number): void {
    this.draw(mode, 0, count, true, type, offset, 1);
  }
  drawElementsInstanced(mode: number, count: number, type: number, offset: number, instances: number): void {
    this.draw(mode, 0, count, true, type, offset, instances);
  }
  drawRangeElements(mode: number, _start: number, _end: number, count: number, type: number, offset: number): void {
    this.draw(mode, 0, count, true, type, offset, 1);
  }

  /** A buffer to bind for a disabled attribute: its constant value, read with stride 0. */
  constantBuffer(i: number): any {
    const key = `const:${this.constants[i].join(",")}`;
    let b = this.dummies.get(key) as any;
    if (!b) {
      const buf = new WebGLBuffer();
      buf.gpu = deviceCreateBuffer(this.device, { size: 16, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      queueWriteBuffer(this.queue, buf.gpu, 0, new Uint8Array(new Float32Array(this.constants[i]).buffer));
      this.dummies.set(key, buf as any);
      b = buf;
    }
    return b.gpu;
  }

  /** An attribute WebGPU cannot read as given (bytes as floats, 3 bytes): its data as float32 per vertex. */
  convertedAttrib(a: Attrib, components: number): { gpu: any; stride: number } {
    const b = a.buffer!;
    const key = `${a.type}:${a.size}:${a.normalized}:${a.stride}:${a.offset}`;
    const d = b.derived.get(key);
    if (d && d.gen === b.gen) return { gpu: d.gpu, stride: 16 };
    const per = typeBytes(a.type);
    const stride = a.stride || a.size * per;
    const n = Math.max(0, Math.floor((b.data.length - a.offset) / stride) + (((b.data.length - a.offset) % stride) >= a.size * per ? 1 : 0));
    const out = new Float32Array(n * 4);
    const dv = new DataView(b.data.buffer, b.data.byteOffset, b.data.byteLength);
    for (let v = 0; v < n; v++) {
      for (let c = 0; c < 4; c++) {
        if (c >= a.size || c >= components) { out[v * 4 + c] = c === 3 ? 1 : 0; continue; }
        const o = a.offset + v * stride + c * per;
        let x = 0;
        switch (a.type) {
          case GL.UNSIGNED_BYTE: x = dv.getUint8(o); if (a.normalized) x /= 255; break;
          case GL.BYTE: x = dv.getInt8(o); if (a.normalized) x = Math.max(-1, x / 127); break;
          case GL.UNSIGNED_SHORT: x = dv.getUint16(o, true); if (a.normalized) x /= 65535; break;
          case GL.SHORT: x = dv.getInt16(o, true); if (a.normalized) x = Math.max(-1, x / 32767); break;
          case GL.UNSIGNED_INT: x = dv.getUint32(o, true); break;
          case GL.INT: x = dv.getInt32(o, true); break;
          default: x = dv.getFloat32(o, true);
        }
        out[v * 4 + c] = x;
      }
    }
    const gpu = deviceCreateBuffer(this.device, { size: Math.max(16, out.byteLength), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    queueWriteBuffer(this.queue, gpu, 0, new Uint8Array(out.buffer));
    if (d) bufferDestroy(d.gpu);
    b.derived.set(key, { gen: b.gen, gpu });
    return { gpu, stride: 16 };
  }

  /** A texture to sample when a unit has none: 1×1, black (alpha 1). */
  dummy(type: string): WebGLTexture {
    let t = this.dummies.get(type);
    if (t) return t;
    t = new WebGLTexture();
    const cube = type.includes("Cube");
    const arr = type.includes("Array");
    const three = type.includes("3D");
    const depth = type.includes("Shadow");
    t.target = cube ? GL.TEXTURE_CUBE_MAP : arr ? GL.TEXTURE_2D_ARRAY : three ? GL.TEXTURE_3D : GL.TEXTURE_2D;
    const fmt = depth ? texFormat(GL.DEPTH_COMPONENT32F, GL.DEPTH_COMPONENT, GL.FLOAT, false)! : type.startsWith("u") ? texFormat(GL.RGBA8UI, GL.RGBA_INTEGER, GL.UNSIGNED_BYTE, false)! : texFormat(GL.RGBA8, GL.RGBA, GL.UNSIGNED_BYTE, false)!;
    this.allocTexture(t, fmt, 0, 1, 1, 1, 1);
    if (!depth) {
      for (let layer = 0; layer < t.layers; layer++) {
        queueWriteTexture(this.queue, { destination: { texture: t.gpu, origin: { x: 0, y: 0, z: layer } }, dataLayout: { bytesPerRow: 4 }, size: { width: 1, height: 1 } } as any, new Uint8Array([0, 0, 0, 255]));
      }
    }
    this.dummies.set(type, t);
    return t;
  }

  /** The view a shader samples: the levels from TEXTURE_BASE_LEVEL to TEXTURE_MAX_LEVEL. */
  sampleView(t: WebGLTexture, type: string): any {
    const base = Math.min(t.baseLevel, t.levels - 1);
    const count = Math.max(1, Math.min(t.levels - base, t.maxLevel - base + 1));
    const dim = t.target === GL.TEXTURE_CUBE_MAP ? "cube" : t.target === GL.TEXTURE_2D_ARRAY ? "2d-array" : t.target === GL.TEXTURE_3D ? "3d" : "2d";
    const key = `s:${base}:${count}:${dim}`;
    let v = t.views.get(key);
    if (!v) {
      const d: any = { dimension: dim, baseMipLevel: base, mipLevelCount: count };
      if (t.fmt && t.fmt.depth && t.fmt.stencil) d.aspect = "depth-only";
      v = textureCreateView(t.gpu, d);
      t.views.set(key, v);
    }
    return v;
  }

  draw(mode: number, first: number, count: number, indexed: boolean, indexType: number, offset: number, instances: number): void {
    const p = this.program;
    if (!p || !p.linked) return this.setError(GL.INVALID_OPERATION);
    if (count <= 0 || instances <= 0) return;
    if (this.caps.get(GL.RASTERIZER_DISCARD) === true) return;
    if (mode >= GL.TRIANGLES && this.cullFaceValue === GL.FRONT_AND_BACK && this.caps.get(GL.CULL_FACE) === true) return;
    const points = mode === GL.POINTS;
    if (points && (indexed || instances > 1)) return unsupported("indexed or instanced points");
    const v = this.variant(p, points);
    if (!v) return this.setError(GL.INVALID_OPERATION);
    const t = this.drawTarget();
    if (!t) return;

    // Primitive: fans and loops as lists.
    let topology = "triangle-list";
    let ibuf: any = null;
    let iformat = "";
    let ifirst = 0;
    let icount = count;
    switch (mode) {
      case GL.POINTS: topology = "triangle-list"; break;
      case GL.LINES: topology = "line-list"; break;
      case GL.LINE_STRIP: topology = "line-strip"; break;
      case GL.TRIANGLES: topology = "triangle-list"; break;
      case GL.TRIANGLE_STRIP: topology = "triangle-strip"; break;
      case GL.LINE_LOOP: case GL.TRIANGLE_FAN: {
        const src = indexed ? this.readIndices(indexType, offset, count) : null;
        const list: number[] = [];
        const at = (k: number): number => (src ? src[k] : first + k);
        if (mode === GL.LINE_LOOP) {
          for (let k = 0; k < count; k++) list.push(at(k), at((k + 1) % count));
          topology = "line-list";
        } else {
          for (let k = 1; k + 1 < count; k++) list.push(at(0), at(k), at(k + 1));
        }
        ibuf = deviceCreateBuffer(this.device, { size: Math.max(4, list.length * 4), usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
        queueWriteBuffer(this.queue, ibuf, 0, new Uint8Array(new Uint32Array(list).buffer));
        this.transient.push(ibuf);
        iformat = "uint32";
        icount = list.length;
        indexed = true;
        break;
      }
      default: return this.setError(GL.INVALID_ENUM);
    }
    if (indexed && !ibuf) {
      const eb = this.vao.elements;
      if (!eb || !eb.gpu) return this.setError(GL.INVALID_OPERATION);
      if (indexType === GL.UNSIGNED_BYTE) {
        const key = `u8:${offset}:${count}`;
        let d = eb.derived.get(key);
        if (!d || d.gen !== eb.gen) {
          const src = eb.data.subarray(offset, offset + count);
          const out = new Uint16Array(count + (count & 1));
          out.set(src);
          const gpu = deviceCreateBuffer(this.device, { size: out.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
          queueWriteBuffer(this.queue, gpu, 0, new Uint8Array(out.buffer));
          if (d) this.transient.push(d.gpu);
          d = { gen: eb.gen, gpu };
          eb.derived.set(key, d);
        }
        ibuf = d.gpu;
        iformat = "uint16";
      } else {
        const size = indexType === GL.UNSIGNED_INT ? 4 : 2;
        ibuf = eb.gpu;
        iformat = size === 4 ? "uint32" : "uint16";
        ifirst = offset / size;
        eb.batch = this.batch;
      }
    }

    const vs = this.vertexSlots(v);
    const bufs = vs.buffers;
    for (let i = 0; i < bufs.length; i++) bufs[i].batch = this.batch;
    const tb = this.textureBindings(p, v, t);

    // The pipeline: the last one this variant used, while nothing it depends on changed.
    let pipe: any = null;
    const pc = v.pc;
    if (pc && pc.sv === this.sv && pc.slots === vs.key && pc.fmt === t.fmtKey && pc.layout === tb.layoutKey && pc.topology === topology && pc.iformat === iformat) {
      pipe = pc.pipe;
    } else {
      const pkey = this.pipelineKey(p, points, topology, iformat, vs.key, t, tb.layoutKey);
      pipe = this.pipelines.get(pkey);
      if (!pipe) {
        pipe = this.makePipeline(v, tb.pl, points, topology, iformat, vs.slots, t);
        this.pipelines.set(pkey, pipe);
      }
      v.pc = { sv: this.sv, slots: vs.key, fmt: t.fmtKey, layout: tb.layoutKey, topology, iformat, pipe };
    }

    // Uniforms into the ring.
    const alloc = v.ringAlloc;
    if (this.ringCursor + alloc > RING_SIZE) this.flush();
    const roff = this.ringCursor;
    this.ringCursor += alloc;
    this.ringData.set(p.u8, roff);
    if (points && v.t.pointViewportOffset !== undefined) {
      const fo = (roff + v.t.pointViewportOffset) >> 2;
      this.ringF32[fo] = Math.max(1, this.vpRect[2]);
      this.ringF32[fo + 1] = Math.max(1, this.vpRect[3]);
    }
    if (this.ringCursor > this.ringDirty) this.ringDirty = this.ringCursor;

    // Record.
    this.ensurePass(t);
    const cur = this.cur;
    if (cur.pipeline !== pipe) {
      renderPassSetPipeline(this.pass, pipe);
      cur.pipeline = pipe;
    }
    const oi = roff / UNIFORM_ALIGN;
    let os = this.offsetStrings[oi];
    if (os === undefined) {
      os = `[${roff}]`;
      this.offsetStrings[oi] = os;
    }
    renderPassSetBindGroupDyn(this.pass, 0, tb.group, os);
    this.setViewportScissor(t, false);
    const bc = this.blendColorValue;
    if (bc[0] !== cur.bc[0] || bc[1] !== cur.bc[1] || bc[2] !== cur.bc[2] || bc[3] !== cur.bc[3]) {
      const ca = this.blendSrcRGB === GL.CONSTANT_ALPHA || this.blendDstRGB === GL.CONSTANT_ALPHA || this.blendSrcRGB === GL.ONE_MINUS_CONSTANT_ALPHA || this.blendDstRGB === GL.ONE_MINUS_CONSTANT_ALPHA;
      if (ca) renderPassSetBlendConstant(this.pass, bc[3], bc[3], bc[3], bc[3]);
      else renderPassSetBlendConstant(this.pass, bc[0], bc[1], bc[2], bc[3]);
      cur.bc = bc.slice();
    }
    if (t.depth && t.depth.stencil && cur.stencilRef !== (this.stencil[0].ref & 0xff)) {
      renderPassSetStencilReference(this.pass, this.stencil[0].ref & 0xff);
      cur.stencilRef = this.stencil[0].ref & 0xff;
    }
    const slots = vs.slots;
    for (let i = 0; i < slots.length; i++) {
      const s = slots[i];
      if (cur.vb[i] !== s.gpu || cur.vbo[i] !== s.offset) {
        renderPassSetVertexBuffer(this.pass, i, s.gpu, s.offset);
        cur.vb[i] = s.gpu;
        cur.vbo[i] = s.offset;
      }
    }
    if (points) {
      renderPassDraw(this.pass, 6, count, 0, first);
    } else if (ibuf) {
      if (cur.ib !== ibuf || cur.ibf !== iformat) {
        renderPassSetIndexBuffer(this.pass, ibuf, iformat);
        cur.ib = ibuf;
        cur.ibf = iformat;
      }
      renderPassDrawIndexed(this.pass, icount, instances, ifirst, 0, 0);
    } else {
      renderPassDraw(this.pass, count, instances, first, 0);
    }
  }

  /** Have the buffers read through converted copies kept their data? */
  sameGens(c: VertexSlots): boolean {
    const bs = c.converted;
    for (let i = 0; i < bs.length; i++) if (bs[i].gen !== c.gens[i]) return false;
    return true;
  }

  /** The vertex buffers a variant reads from the bound vertex array: worked out again only when either changed. */
  vertexSlots(v: Variant): VertexSlots {
    const vao = this.vao;
    const c = vao.cache.get(v);
    if (c && c.version === vao.version && c.epoch === this.bufEpoch && this.sameGens(c)) return c;
    const points = v.points;
    const slots: Slot[] = [];
    const buffers: WebGLBuffer[] = [];
    const converted: WebGLBuffer[] = [];
    for (const attr of v.attrs) {
      for (let col = 0; col < attr.cols; col++) {
        const loc = attr.location + col;
        const a = vao.attribs[loc];
        let gpu: any;
        let stride: number;
        let off: number;
        let format: string | null;
        let step = points ? "instance" : a.divisor > 0 ? "instance" : "vertex";
        if (!a.enabled || !a.buffer || !a.buffer.gpu) {
          if (attr.intShader) return unsupported("a disabled integer attribute");
          gpu = this.constantBuffer(loc);
          stride = 0;
          off = 0;
          format = "float32x4";
          step = "vertex";
        } else {
          const per = typeBytes(a.type);
          stride = a.stride || a.size * per;
          off = a.offset;
          const wide = a.size === 3 && per < 4 ? 4 : a.size;
          format = attr.intShader === a.integer || a.type === GL.FLOAT || a.type === GL.HALF_FLOAT ? vertexFormat(wide, a.type, a.normalized, attr.intShader) : null;
          // Three bytes or shorts are read as four: the fourth is ignored by a 3-component input.
          if (format && a.size === 3 && per < 4 && off + 4 * per > stride && stride !== 0) format = null;
          if (!format || stride % 4 !== 0 || off % Math.min(4, per * wide) !== 0) {
            if (attr.intShader) return unsupported(`integer attribute data of type 0x${a.type.toString(16)}`);
            const conv = this.convertedAttrib(a, attr.comps);
            gpu = conv.gpu;
            stride = conv.stride;
            off = 0;
            format = "float32x4";
            if (!converted.includes(a.buffer)) converted.push(a.buffer);
          } else {
            gpu = a.buffer.gpu;
          }
          if (!buffers.includes(a.buffer)) buffers.push(a.buffer);
        }
        // Group with a slot of the same buffer, stride and step whose span holds this attribute.
        let slot: Slot | null = null;
        for (const s of slots) {
          if (s.gpu === gpu && s.stride === stride && s.step === step && stride > 0 && off >= s.offset && off - s.offset < stride) {
            slot = s;
            break;
          }
        }
        if (!slot) {
          slot = { gpu, offset: off, stride, step, attributes: [] };
          slots.push(slot);
        }
        slot.attributes.push({ shaderLocation: loc, format, offset: off - slot.offset });
      }
    }
    // WebGPU wants each attribute inside the stride.
    let key = "";
    for (const s of slots) {
      key += `${s.stride}/${s.step}/`;
      for (const at of s.attributes) {
        if (s.stride > 0 && at.offset >= s.stride) at.offset = at.offset % s.stride;
        key += `${at.shaderLocation}:${at.format}:${at.offset},`;
      }
      key += "|";
    }
    // A converted attribute follows its buffer's contents: worked out again when they change.
    const r: VertexSlots = { variant: v, version: vao.version, epoch: this.bufEpoch, converted, gens: converted.map((b) => b.gen), slots, key, buffers };
    vao.cache.set(v, r);
    return r;
  }

  /** The bind group for a draw: the last one this variant used, while the same textures and samplers are bound. */
  textureBindings(p: WebGLProgram, v: Variant, t: Target): { group: any; layoutKey: string; pl: any } {
    const texs = v.texs;
    const n = texs.length;
    const sig = this.sigScratch;
    let same = v.group !== null && v.groupTarget === t.key;
    for (let i = 0; i < n; i++) {
      const tx = texs[i];
      const unit = p.units.get(tx.name) ?? 0;
      let tex = this.units[unit] ? this.units[unit].get(tx.target) ?? null : null;
      if (!tex || !tex.gpu || !tex.fmt || tex.deleted || (tex.target === GL.TEXTURE_2D && tex.layers !== 1)) tex = this.dummy(tx.type);
      tex.batch = this.batch;
      const smp = this.samplers[unit];
      const k = i * 4;
      sig[k] = tex.id;
      sig[k + 1] = tex.gen;
      sig[k + 2] = tex.pgen;
      sig[k + 3] = smp ? smp.id * 65536 + smp.gen : 0;
      this.texScratch[i] = tex;
      this.unitScratch[i] = unit;
      if (same && (v.sig[k] !== sig[k] || v.sig[k + 1] !== sig[k + 1] || v.sig[k + 2] !== sig[k + 2] || v.sig[k + 3] !== sig[k + 3])) same = false;
    }
    if (same) return { group: v.group, layoutKey: v.layoutKey, pl: v.pl };

    // The keys first: a group made before needs no views or samplers looked up.
    let layoutKey = "";
    let groupKey = `${v.id}:`;
    for (let i = 0; i < n; i++) {
      const tx = texs[i];
      const tex = this.texScratch[i];
      if (this.feedback(tex, t)) return unsupported("sampling a texture that is being drawn into");
      const fmt = tex.fmt!;
      const filterable = fmt.filterable && !fmt.depth;
      const sampleType = tx.shadow ? "depth" : fmt.sample === "depth" ? "unfilterable-float" : fmt.sample === "float" ? (filterable ? "float" : "unfilterable-float") : fmt.sample;
      const samplerType = tx.shadow ? "comparison" : filterable ? "filtering" : "non-filtering";
      layoutKey += `${tx.textureBinding}:${sampleType}:${samplerType};`;
      groupKey += `${tex.id}.${tex.gen}.${tex.pgen}.${sig[i * 4 + 3]};`;
    }
    const layout = this.layoutFor(v, layoutKey);
    groupKey += layoutKey;
    let group = this.groups.get(groupKey);
    if (!group) {
      const entries: any[] = [{ binding: 0, resource: { buffer: this.ring, offset: 0, size: v.ringSize } }];
      for (let i = 0; i < n; i++) {
        const tx = texs[i];
        const tex = this.texScratch[i];
        const fmt = tex.fmt!;
        const filterable = fmt.filterable && !fmt.depth;
        entries.push({ binding: tx.textureBinding, resource: this.sampleView(tex, tx.type) });
        entries.push({ binding: tx.samplerBinding, resource: this.gpuSampler(tex, this.unitScratch[i], tx.shadow, filterable) });
      }
      group = deviceCreateBindGroup(this.device, { layout: layout.bgl, entries });
      this.groups.set(groupKey, group);
      for (let i = 0; i < n; i++) this.texScratch[i].groupKeys.push(groupKey);
    }
    v.group = group;
    v.groupTarget = t.key;
    v.layoutKey = layoutKey;
    v.pl = layout.pl;
    for (let i = 0; i < n * 4; i++) v.sig[i] = sig[i];
    return { group, layoutKey, pl: layout.pl };
  }

  /** Does the draw sample a texture it renders into? */
  feedback(tex: WebGLTexture, t: Target): boolean {
    return t.key.includes(`|t${tex.id}.`) || t.key.includes(`|dt${tex.id}.`);
  }

  readIndices(type: number, offset: number, count: number): number[] {
    const eb = this.vao.elements;
    if (!eb) return [];
    const out: number[] = [];
    const dv = new DataView(eb.data.buffer, eb.data.byteOffset, eb.data.byteLength);
    const size = type === GL.UNSIGNED_INT ? 4 : type === GL.UNSIGNED_SHORT ? 2 : 1;
    for (let k = 0; k < count; k++) {
      const o = offset + k * size;
      out.push(size === 4 ? dv.getUint32(o, true) : size === 2 ? dv.getUint16(o, true) : dv.getUint8(o));
    }
    return out;
  }

  layoutFor(v: Variant, key: string): { bgl: any; pl: any } {
    let l = v.layouts.get(key);
    if (l) return l;
    const vis = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    const entries: any[] = [{ binding: 0, visibility: vis, buffer: { type: "read-only-storage", hasDynamicOffset: true } }];
    const parts = key.split(";").filter((s) => s.length > 0);
    for (const tx of v.t.textures) {
      const part = parts.find((s) => s.startsWith(`${tx.textureBinding}:`))!.split(":");
      const dim = tx.type.includes("Cube") ? "cube" : tx.type.includes("Array") ? "2d-array" : tx.type.includes("3D") ? "3d" : "2d";
      entries.push({ binding: tx.textureBinding, visibility: vis, texture: { sampleType: part[1], viewDimension: dim } });
      entries.push({ binding: tx.samplerBinding, visibility: vis, sampler: { type: part[2] } });
    }
    const bgl = deviceCreateBindGroupLayout(this.device, { entries });
    const pl = deviceCreatePipelineLayout(this.device, { bindGroupLayouts: [bgl] });
    l = { bgl, pl };
    v.layouts.set(key, l);
    return l;
  }

  pipelineKey(p: WebGLProgram, points: boolean, topology: string, indexFormat: string, slotKey: string, t: Target, layoutKey: string): string {
    const blend = this.isEnabled(GL.BLEND) ? `${this.blendSrcRGB},${this.blendDstRGB},${this.blendSrcA},${this.blendDstA},${this.blendEqRGB},${this.blendEqA}` : "-";
    const depth = t.depth ? `${this.isEnabled(GL.DEPTH_TEST)},${this.depthFuncValue},${this.depthMaskValue},${this.isEnabled(GL.POLYGON_OFFSET_FILL) ? this.polygonOffsetFactor + "," + this.polygonOffsetUnits : "-"}` : "-";
    const st = t.depth && t.depth.stencil && this.isEnabled(GL.STENCIL_TEST) ? JSON.stringify(this.stencil.map((s) => [s.func, s.mask & 0xff, s.fail, s.zfail, s.zpass, s.writeMask & 0xff])) : "-";
    const cull = this.isEnabled(GL.CULL_FACE) ? `${this.cullFaceValue}` : "-";
    return [p.id, points, topology, indexFormat, slotKey, t.fmtKey, blend, this.colorMaskValue.join(","), depth, st, cull, this.frontFaceValue, this.isEnabled(GL.SAMPLE_ALPHA_TO_COVERAGE), layoutKey].join("#");
  }

  makePipeline(v: Variant, layout: any, points: boolean, topology: string, indexFormat: string, slots: any[], t: Target): any {
    const blend = this.isEnabled(GL.BLEND)
      ? {
        color: { srcFactor: BLEND[this.blendSrcRGB], dstFactor: BLEND[this.blendDstRGB], operation: EQUATION[this.blendEqRGB] },
        alpha: { srcFactor: BLEND[this.blendSrcA], dstFactor: BLEND[this.blendDstA], operation: EQUATION[this.blendEqA] },
      }
      : undefined;
    if (blend) {
      // WebGPU's min and max take no factors.
      if (blend.color.operation === "min" || blend.color.operation === "max") { blend.color.srcFactor = "one"; blend.color.dstFactor = "one"; }
      if (blend.alpha.operation === "min" || blend.alpha.operation === "max") { blend.alpha.srcFactor = "one"; blend.alpha.dstFactor = "one"; }
    }
    const m = this.colorMaskValue;
    const writeMask = (m[0] ? 1 : 0) | (m[1] ? 2 : 0) | (m[2] ? 4 : 0) | (m[3] ? 8 : 0);
    const targets = t.colors.map((c) => {
      const x: any = { format: c.format, writeMask };
      if (blend && !c.format.includes("int") && !c.format.endsWith("32float")) x.blend = blend;
      return x;
    });
    const primitive: any = { topology };
    if (topology.endsWith("strip") && indexFormat) primitive.stripIndexFormat = indexFormat;
    // Rows are drawn upside down, so the winding WebGL calls front is the other one here.
    primitive.frontFace = this.frontFaceValue === GL.CCW ? "cw" : "ccw";
    primitive.cullMode = this.isEnabled(GL.CULL_FACE) && !points && topology.startsWith("triangle") ? (this.cullFaceValue === GL.FRONT ? "front" : "back") : "none";
    if (points) primitive.frontFace = "cw";
    const d: any = {
      layout,
      vertex: {
        module: v.vs,
        entryPoint: "main",
        buffers: slots.map((s) => ({ arrayStride: s.stride, stepMode: s.step, attributes: s.attributes })),
      },
      fragment: { module: v.fs, entryPoint: "main", targets },
      primitive,
      multisample: { count: t.samples, alphaToCoverageEnabled: t.samples > 1 && this.isEnabled(GL.SAMPLE_ALPHA_TO_COVERAGE) },
    };
    if (t.depth) {
      const test = this.isEnabled(GL.DEPTH_TEST);
      const ds: any = {
        format: t.depth.format,
        depthWriteEnabled: test && this.depthMaskValue && t.depth.hasDepth,
        depthCompare: test && t.depth.hasDepth ? COMPARE[this.depthFuncValue] : "always",
      };
      if (this.isEnabled(GL.POLYGON_OFFSET_FILL)) {
        ds.depthBias = Math.round(this.polygonOffsetUnits);
        ds.depthBiasSlopeScale = this.polygonOffsetFactor;
      }
      if (t.depth.stencil && this.isEnabled(GL.STENCIL_TEST)) {
        // The front face is WebGL's front face, whatever WebGPU calls it.
        const face = (s: any): any => ({ compare: COMPARE[s.func], failOp: STENCIL_OP[s.fail], depthFailOp: STENCIL_OP[s.zfail], passOp: STENCIL_OP[s.zpass] });
        ds.stencilFront = face(this.stencil[0]);
        ds.stencilBack = face(this.stencil[1]);
        ds.stencilReadMask = this.stencil[0].mask & 0xff;
        ds.stencilWriteMask = this.stencil[0].writeMask & 0xff;
      }
      d.depthStencil = ds;
    }
    return deviceCreateRenderPipeline(this.device, d);
  }
}

// The constants are the prototype's, as in a browser: an index signature or 553 fields of
// each instance would put every method call on perry's slow, by-name path.
for (const k in GL) (WebGL2RenderingContext.prototype as any)[k] = (GL as any)[k];

/** A device for WebGL 2: the features that widen what it can do, where the adapter has them. */
export async function requestWebGL2Device(surface?: any): Promise<{ adapter: any; device: any; queue: any; features: string[] }> {
  const adapter = await requestAdapter(surface);
  const offered: string[] = JSON.parse(adapterGetFeatures(adapter));
  const wanted = ["float32-filterable", "texture-compression-bc", "texture-compression-etc2", "texture-compression-astc", "depth32float-stencil8", "rg11b10ufloat-renderable"];
  const features = wanted.filter((f) => offered.includes(f));
  const { device, queue } = await adapterRequestDevice(adapter, { requiredFeatures: features } as any);
  return { adapter, device, queue, features };
}

/** requestWebGL2Device, returning at once (requestAdapterSync): for a program that needs the device while its modules load. */
export function requestWebGL2DeviceSync(surface?: any): { adapter: any; device: any; queue: any; features: string[] } {
  const a = JSON.parse(requestAdapterJson(surface));
  if (a.error !== undefined) throw new Error(a.error);
  const adapter = a.adapter;
  const offered: string[] = JSON.parse(adapterGetFeatures(adapter));
  const wanted = ["float32-filterable", "texture-compression-bc", "texture-compression-etc2", "texture-compression-astc", "depth32float-stencil8", "rg11b10ufloat-renderable"];
  const features = wanted.filter((f) => offered.includes(f));
  const d = JSON.parse(adapterRequestDeviceJson(adapter, { requiredFeatures: features } as any));
  if (d.error !== undefined) throw new Error(d.error);
  return { adapter, device: d.device, queue: d.queue, features };
}

export function createWebGL2Context(o: WebGL2Options): WebGL2RenderingContext {
  return new WebGL2RenderingContext(o);
}

export { toHalf };

/** Makes the context's classes globals, as a browser has them: three.js checks `gl.constructor.name` and `instanceof`. */
export function installWebGL2Globals(): void {
  const g: any = globalThis;
  g.WebGL2RenderingContext = WebGL2RenderingContext;
  g.WebGLBuffer = WebGLBuffer;
  g.WebGLTexture = WebGLTexture;
  g.WebGLFramebuffer = WebGLFramebuffer;
  g.WebGLRenderbuffer = WebGLRenderbuffer;
  g.WebGLProgram = WebGLProgram;
  g.WebGLShader = WebGLShader;
  g.WebGLUniformLocation = WebGLUniformLocation;
  g.WebGLVertexArrayObject = WebGLVertexArrayObject;
  g.WebGLSampler = WebGLSampler;
  g.WebGLActiveInfo = WebGLActiveInfo;
}
