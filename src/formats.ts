// WebGL texture and vertex formats as WebGPU formats, and the conversions
// WebGPU needs where it has no matching format (RGB without alpha, luminance,
// packed 16-bit texels, half floats given as floats).
import { GL } from "./constants.ts";

export interface TexFormat {
  /** The WebGPU texture format. */
  gpu: string;
  /** Bytes per texel in the WebGPU format. */
  bytes: number;
  /** Bytes per texel in the data WebGL is given (format + type). */
  srcBytes: number;
  /** Converts one row of source texels to the WebGPU format, or null to copy. */
  convert: ((src: Uint8Array, so: number, dst: Uint8Array, d: number, texels: number) => void) | null;
  renderable: boolean;
  filterable: boolean;
  depth: boolean;
  stencil: boolean;
  /** "float", "sint", "uint" or "depth": how a shader samples it. */
  sample: string;
}

function f(gpu: string, bytes: number, srcBytes: number, opts: Partial<TexFormat> = {}): TexFormat {
  return {
    gpu,
    bytes,
    srcBytes,
    convert: opts.convert ?? null,
    renderable: opts.renderable ?? true,
    filterable: opts.filterable ?? true,
    depth: opts.depth ?? false,
    stencil: opts.stencil ?? false,
    sample: opts.sample ?? (opts.depth ? "depth" : "float"),
  };
}

const halfBuf = new Float32Array(1);
const halfInt = new Uint32Array(halfBuf.buffer);
/** A float as an IEEE half (round to nearest even is not needed for textures). */
export function toHalf(v: number): number {
  halfBuf[0] = v;
  const x = halfInt[0];
  const sign = (x >>> 16) & 0x8000;
  let e = ((x >>> 23) & 0xff) - 127 + 15;
  let m = x & 0x7fffff;
  if (((x >>> 23) & 0xff) === 0xff) return sign | 0x7c00 | (m ? 0x200 : 0);
  if (e >= 0x1f) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    m = (m | 0x800000) >> (1 - e);
    return sign | ((m + 0x1000) >> 13);
  }
  return sign | (e << 10) | ((m + 0x1000) >> 13);
}

// Row converters.
function rgbToRgba8(src: Uint8Array, so: number, dst: Uint8Array, d: number, n: number): void {
  for (let i = 0; i < n; i++) {
    dst[d] = src[so]; dst[d + 1] = src[so + 1]; dst[d + 2] = src[so + 2]; dst[d + 3] = 255;
    so += 3; d += 4;
  }
}
function lumToRgba8(src: Uint8Array, so: number, dst: Uint8Array, d: number, n: number): void {
  for (let i = 0; i < n; i++) {
    const l = src[so++];
    dst[d] = l; dst[d + 1] = l; dst[d + 2] = l; dst[d + 3] = 255; d += 4;
  }
}
function alphaToRgba8(src: Uint8Array, so: number, dst: Uint8Array, d: number, n: number): void {
  for (let i = 0; i < n; i++) {
    dst[d] = 0; dst[d + 1] = 0; dst[d + 2] = 0; dst[d + 3] = src[so++]; d += 4;
  }
}
function lumAlphaToRgba8(src: Uint8Array, so: number, dst: Uint8Array, d: number, n: number): void {
  for (let i = 0; i < n; i++) {
    const l = src[so];
    dst[d] = l; dst[d + 1] = l; dst[d + 2] = l; dst[d + 3] = src[so + 1]; so += 2; d += 4;
  }
}
function packed(bits: number[]): (src: Uint8Array, so: number, dst: Uint8Array, d: number, n: number) => void {
  // bits: per channel widths, high bits first (r, g, b[, a]).
  return (src, so, dst, d, n) => {
    for (let i = 0; i < n; i++) {
      const v = src[so] | (src[so + 1] << 8);
      so += 2;
      let shift = 16;
      for (let c = 0; c < 4; c++) {
        if (c >= bits.length) { dst[d + c] = 255; continue; }
        const w = bits[c];
        shift -= w;
        const max = (1 << w) - 1;
        dst[d + c] = Math.round((((v >> shift) & max) * 255) / max);
      }
      d += 4;
    }
  };
}
function floatsToHalves(channels: number, outChannels: number): (src: Uint8Array, so: number, dst: Uint8Array, d: number, n: number) => void {
  return (src, so, dst, d, n) => {
    const fs = new Float32Array(src.buffer, src.byteOffset + so, n * channels);
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < outChannels; c++) {
        const h = c < channels ? toHalf(fs[i * channels + c]) : c === 3 ? 0x3c00 : 0;
        dst[d] = h & 0xff; dst[d + 1] = h >> 8; d += 2;
      }
    }
  };
}
function widen(channels: number, outChannels: number, bytesPer: number, one: number[]): (src: Uint8Array, so: number, dst: Uint8Array, d: number, n: number) => void {
  // Adds channels (alpha = `one`, the bytes of 1 in the type) to wider texels.
  return (src, so, dst, d, n) => {
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < outChannels; c++) {
        for (let b = 0; b < bytesPer; b++) {
          dst[d++] = c < channels ? src[so + c * bytesPer + b] : c === 3 ? one[b] : 0;
        }
      }
      so += channels * bytesPer;
    }
  };
}

/** The WebGPU format for a texture WebGL is given, or null if there is none. */
export function texFormat(internal: number, format: number, type: number, float32Filterable: boolean): TexFormat | null {
  const ub = type === GL.UNSIGNED_BYTE;
  const fl = type === GL.FLOAT;
  const hf = type === GL.HALF_FLOAT;
  switch (internal) {
    case GL.RGBA8: case GL.RGBA:
      if (ub) return f("rgba8unorm", 4, 4);
      if (type === GL.UNSIGNED_SHORT_4_4_4_4) return f("rgba8unorm", 4, 2, { convert: packed([4, 4, 4, 4]) });
      if (type === GL.UNSIGNED_SHORT_5_5_5_1) return f("rgba8unorm", 4, 2, { convert: packed([5, 5, 5, 1]) });
      if (fl && internal === GL.RGBA) return f("rgba32float", 16, 16, { filterable: float32Filterable });
      if (hf && internal === GL.RGBA) return f("rgba16float", 8, 8);
      return null;
    case GL.SRGB8_ALPHA8: return ub ? f("rgba8unorm-srgb", 4, 4) : null;
    case GL.SRGB8: return ub ? f("rgba8unorm-srgb", 4, 3, { convert: rgbToRgba8 }) : null;
    case GL.RGB8: case GL.RGB:
      if (ub) return f("rgba8unorm", 4, 3, { convert: rgbToRgba8 });
      if (type === GL.UNSIGNED_SHORT_5_6_5) return f("rgba8unorm", 4, 2, { convert: packed([5, 6, 5]) });
      if (fl && internal === GL.RGB) return f("rgba32float", 16, 12, { filterable: float32Filterable, convert: widen(3, 4, 4, [0, 0, 0x80, 0x3f]) });
      if (hf && internal === GL.RGB) return f("rgba16float", 8, 6, { convert: widen(3, 4, 2, [0, 0x3c]) });
      return null;
    case GL.LUMINANCE: return ub ? f("rgba8unorm", 4, 1, { convert: lumToRgba8 }) : null;
    case GL.ALPHA: return ub ? f("rgba8unorm", 4, 1, { convert: alphaToRgba8 }) : null;
    case GL.LUMINANCE_ALPHA: return ub ? f("rgba8unorm", 4, 2, { convert: lumAlphaToRgba8 }) : null;
    case GL.R8: return ub ? f("r8unorm", 1, 1) : null;
    case GL.RG8: return ub ? f("rg8unorm", 2, 2) : null;
    case GL.R16F: return hf ? f("r16float", 2, 2) : fl ? f("r16float", 2, 4, { convert: floatsToHalves(1, 1) }) : null;
    case GL.RG16F: return hf ? f("rg16float", 4, 4) : fl ? f("rg16float", 4, 8, { convert: floatsToHalves(2, 2) }) : null;
    case GL.RGBA16F: return hf ? f("rgba16float", 8, 8) : fl ? f("rgba16float", 8, 16, { convert: floatsToHalves(4, 4) }) : null;
    case GL.RGB16F: return hf ? f("rgba16float", 8, 6, { convert: widen(3, 4, 2, [0, 0x3c]) }) : fl ? f("rgba16float", 8, 12, { convert: floatsToHalves(3, 4) }) : null;
    case GL.R32F: return fl ? f("r32float", 4, 4, { filterable: float32Filterable }) : null;
    case GL.RG32F: return fl ? f("rg32float", 8, 8, { filterable: float32Filterable }) : null;
    case GL.RGBA32F: return fl ? f("rgba32float", 16, 16, { filterable: float32Filterable }) : null;
    case GL.RGB32F: return fl ? f("rgba32float", 16, 12, { filterable: float32Filterable, convert: widen(3, 4, 4, [0, 0, 0x80, 0x3f]) }) : null;
    case GL.R11F_G11F_B10F: return f("rgba16float", 8, fl ? 12 : 6, { convert: fl ? floatsToHalves(3, 4) : widen(3, 4, 2, [0, 0x3c]) });
    case GL.RGB10_A2: return f("rgb10a2unorm", 4, 4);
    case GL.R8UI: return f("r8uint", 1, 1, { filterable: false, sample: "uint" });
    case GL.R16UI: return f("r16uint", 2, 2, { filterable: false, sample: "uint" });
    case GL.R32UI: return f("r32uint", 4, 4, { filterable: false, sample: "uint" });
    case GL.R32I: return f("r32sint", 4, 4, { filterable: false, sample: "sint" });
    case GL.RGBA8UI: return f("rgba8uint", 4, 4, { filterable: false, sample: "uint" });
    case GL.RGBA32UI: return f("rgba32uint", 16, 16, { filterable: false, sample: "uint" });
    case GL.DEPTH_COMPONENT16: return f("depth16unorm", 2, 2, { depth: true, filterable: false });
    case GL.DEPTH_COMPONENT24: return f("depth24plus", 4, 4, { depth: true, filterable: false });
    case GL.DEPTH_COMPONENT32F: return f("depth32float", 4, 4, { depth: true, filterable: false });
    case GL.DEPTH_COMPONENT:
      return type === GL.UNSIGNED_SHORT ? f("depth16unorm", 2, 2, { depth: true, filterable: false }) : f(type === GL.FLOAT ? "depth32float" : "depth24plus", 4, 4, { depth: true, filterable: false });
    case GL.DEPTH24_STENCIL8: case GL.DEPTH_STENCIL:
      return f("depth24plus-stencil8", 4, 4, { depth: true, stencil: true, filterable: false });
    case GL.DEPTH32F_STENCIL8: return f("depth32float-stencil8", 8, 8, { depth: true, stencil: true, filterable: false });
    case GL.STENCIL_INDEX8: return f("stencil8", 1, 1, { stencil: true, filterable: false, sample: "uint" });
  }
  return null;
}

/** The internal format WebGL 2 picks for an unsized one (texImage2D with RGBA, ...). */
export function sizedFormat(internal: number, type: number): number {
  return internal;
}

/** A vertex attribute's WebGPU format; `padded` reads 4 components where 3 are given. */
export function vertexFormat(size: number, type: number, normalized: boolean, integer: boolean): string | null {
  const n = size === 1 ? "" : `x${size}`;
  switch (type) {
    case GL.FLOAT: return `float32${n}`;
    case GL.HALF_FLOAT: return size === 1 ? "float16" : size === 2 ? "float16x2" : "float16x4";
    case GL.UNSIGNED_BYTE: {
      const k = size === 1 ? "" : size === 2 ? "x2" : "x4";
      return integer ? `uint8${k}` : normalized ? `unorm8${k}` : null;
    }
    case GL.BYTE: {
      const k = size === 1 ? "" : size === 2 ? "x2" : "x4";
      return integer ? `sint8${k}` : normalized ? `snorm8${k}` : null;
    }
    case GL.UNSIGNED_SHORT: {
      const k = size === 1 ? "" : size === 2 ? "x2" : "x4";
      return integer ? `uint16${k}` : normalized ? `unorm16${k}` : null;
    }
    case GL.SHORT: {
      const k = size === 1 ? "" : size === 2 ? "x2" : "x4";
      return integer ? `sint16${k}` : normalized ? `snorm16${k}` : null;
    }
    case GL.UNSIGNED_INT: return integer ? `uint32${n}` : null;
    case GL.INT: return integer ? `sint32${n}` : null;
  }
  return null;
}

export function typeBytes(type: number): number {
  switch (type) {
    case GL.BYTE: case GL.UNSIGNED_BYTE: return 1;
    case GL.SHORT: case GL.UNSIGNED_SHORT: case GL.HALF_FLOAT: return 2;
    default: return 4;
  }
}
