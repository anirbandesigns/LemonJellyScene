// @ts-nocheck
// WebGPU renderer + interaction for Citrus Jelly.
import {
  STEP, NN, SHADOW_NODES, createSim, buildSurface, buildMembranes, buildBubbles,
  evalMesh, evalBubbles, raycast,
} from './jellySim';

export type PresetName = 'orange' | 'blood' | 'lemon';

const PRESETS = {
  orange: { deep: [0.95, 0.2, 0.012], light: [1.0, 0.52, 0.09], rind: [0.86, 0.25, 0.02], pith: [0.95, 0.8, 0.52] },
  blood: { deep: [0.6, 0.03, 0.03], light: [0.92, 0.17, 0.09], rind: [0.6, 0.13, 0.03], pith: [0.9, 0.62, 0.44] },
  lemon: { deep: [0.93, 0.62, 0.02], light: [1.0, 0.86, 0.22], rind: [0.93, 0.68, 0.04], pith: [0.98, 0.92, 0.62] },
};

const COMMON = /* wgsl */ `
struct Uni {
  vp: mat4x4f,
  cam: vec4f,
  deep: vec4f,
  light: vec4f,
  rind: vec4f,
  pith: vec4f,
  misc: vec4f,   // time, width, height, 0
  gb: vec4f,     // ground quad: minx, minz, maxx, maxz
};
@group(0) @binding(0) var<uniform> U: Uni;
@group(0) @binding(1) var<storage, read> SH: array<vec4f>;

fn srgb(c: vec3f) -> vec3f { return pow(max(c, vec3f(0.0)), vec3f(1.0 / 2.2)); }
fn tonemap(c: vec3f) -> vec3f {
  let x = c * 0.92;
  return x * (vec3f(1.0) + x / 5.0) / (vec3f(1.0) + x);
}
const L1 = vec3f(-0.5, 0.78, 0.62);
const L2 = vec3f(0.85, 0.3, 0.35);

fn env(d: vec3f) -> vec3f {
  var c = mix(vec3f(0.55, 0.5, 0.43), vec3f(0.9, 0.86, 0.78), clamp(d.y * 0.5 + 0.5, 0.0, 1.0));
  let k = smoothstep(0.84, 0.95, dot(d, normalize(L1)));
  let s = smoothstep(0.78, 0.92, dot(d, normalize(L2)));
  c += vec3f(1.0, 0.97, 0.92) * k * 1.8 + vec3f(0.85, 0.92, 1.0) * s * 0.7;
  return c;
}
fn irradiance(N: vec3f, wp: vec3f) -> vec3f {
  let wrap = 0.55;
  let d1 = clamp((dot(N, normalize(L1)) + wrap) / (1.0 + wrap), 0.0, 1.0);
  let d2 = clamp((dot(N, normalize(L2)) + 0.3) / 1.3, 0.0, 1.0);
  let hemi = mix(0.5, 0.9, N.y * 0.5 + 0.5);
  let ao = mix(0.62, 1.0, smoothstep(0.0, 0.4, wp.y));
  return (vec3f(1.0, 0.96, 0.9) * d1 * 1.0 + vec3f(0.85, 0.9, 1.0) * d2 * 0.32 + vec3f(1.0, 0.93, 0.82) * hemi * 0.42) * ao;
}

fn hash22(p: vec2f) -> vec2f {
  var q = vec3f(p.x, p.y, p.x) * vec3f(0.1031, 0.1030, 0.0973);
  q = fract(q);
  q += dot(q, q.yzx + 33.33);
  return fract((q.xx + q.yz) * q.zy);
}
fn hash21(p: vec2f) -> f32 {
  var q = fract(p * vec2f(123.34, 456.21));
  q += dot(q, q + 45.32);
  return fract(q.x * q.y);
}
fn voro(p: vec2f) -> vec3f {
  let ip = floor(p);
  let fp = fract(p);
  var f1 = 8.0;
  var f2 = 8.0;
  var id = 0.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let g = vec2f(f32(x), f32(y));
      let o = hash22(ip + g);
      let d = length(g + o - fp);
      if (d < f1) { f2 = f1; f1 = d; id = hash21(ip + g); }
      else if (d < f2) { f2 = d; }
    }
  }
  return vec3f(f1, f2, id);
}
`;

const SHADER = COMMON + /* wgsl */ `
struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) n: vec3f,
  @location(2) m: vec3f,
  @location(3) a: vec3f,
};
@vertex fn vs(@location(0) p: vec3f, @location(1) n: vec3f, @location(2) m: vec3f, @location(3) a: vec3f) -> VOut {
  var o: VOut;
  o.pos = U.vp * vec4f(p, 1.0);
  o.wp = p; o.n = n; o.m = m; o.a = a;
  return o;
}

@fragment fn fs(in: VOut, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
  var N = normalize(in.n);
  if (!ff) { N = -N; }
  let face = in.a.x;
  let thick = in.a.y;
  let stretch = clamp(in.a.z, 0.6, 2.4);
  let r = in.m.x;
  let th = in.m.y;
  let zf = in.m.z;
  let V = normalize(U.cam.xyz - in.wp);
  let ndv0 = clamp(dot(N, V), 0.0, 1.0);

  // material zones (rest-space radius): rind, pith, flesh, core
  let rindW = smoothstep(0.935, 0.955, r);
  let pithW = (1.0 - rindW) * smoothstep(0.83, 0.865, r);
  let coreW = 1.0 - smoothstep(0.29, 0.34, r);

  // juice vesicles (elongated radially), rind pores
  let P1 = select(vec2f(th * r * 15.0, r * 7.0), vec2f(r * 9.0, zf * 3.0), face > 2.5);
  let v1 = voro(P1);
  var P2 = vec2f(th * r * 42.0, r * 22.0);
  if (face > 0.5 && face < 2.5) { P2 = vec2f(th * 42.0, zf * 16.0); }
  if (face > 2.5) { P2 = vec2f(r * 42.0, zf * 16.0); }
  let v2 = voro(P2);
  let hFlesh = smoothstep(0.0, 0.6, v1.y - v1.x);
  let hPore = -(1.0 - smoothstep(0.0, 0.3, v2.x)) * 0.7;

  let segAng = 3.14159265 / 8.0;
  let f = fract(th / segAng);
  let fm = min(f, 1.0 - f) * segAng * r;
  let memLine = 1.0 - smoothstep(0.004, 0.017, fm);
  let fleshZone = (1.0 - rindW) * (1.0 - pithW) * (1.0 - coreW) * select(1.0, 0.0, face > 0.5 && face < 2.5);

  var h = mix(hFlesh * 0.9, hPore, rindW);
  h = h * (1.0 - pithW * 0.7) - memLine * 0.8 * fleshZone;

  // bump mapping from screen-space derivatives
  let dpx = dpdx(in.wp);
  let dpy = dpdy(in.wp);
  let dhx = dpdx(h);
  let dhy = dpdy(h);
  let r1 = cross(dpy, N);
  let r2 = cross(N, dpx);
  let det = dot(dpx, r1);
  let grad = sign(det) * (dhx * r1 + dhy * r2);
  let Nb = normalize(abs(det) * N - 0.011 * grad);

  // depth-dependent colour: thicker => deeper, stretched => thinner and lighter
  let path = thick / (stretch * stretch) / max(ndv0, 0.4);
  let dep = 1.0 - exp(-path * 3.0);
  var base = mix(U.light.rgb, U.deep.rgb, dep);
  base = base * mix(0.88, 1.1, v1.z);
  base = mix(base, U.light.rgb * 1.05, hFlesh * 0.22 * (1.0 - rindW));
  base = mix(base, vec3f(1.0, 0.86, 0.52) * 0.95, memLine * 0.65 * fleshZone);
  let pithCol = U.pith.rgb * mix(0.93, 1.04, v2.z);
  base = mix(base, pithCol, max(pithW, coreW * 0.9));
  let rindCol = U.rind.rgb * mix(0.82, 1.12, v2.z) * (1.0 + hPore * 0.25);
  base = mix(base, rindCol, rindW);

  let irr = irradiance(Nb, in.wp);
  let back = pow(clamp(dot(V, -normalize(L1)), 0.0, 1.0), 1.5);
  let sss = mix(base, U.light.rgb, 0.5) * (back * 0.5 + 0.2) * (1.0 - rindW * 0.7);
  let ao = mix(0.62, 1.0, smoothstep(0.0, 0.4, in.wp.y));
  var col = base * irr + sss * ao;

  let ndv = clamp(dot(Nb, V), 0.0, 1.0);
  let fres = 0.04 + 0.96 * pow(1.0 - ndv, 5.0);
  let Hh = normalize(normalize(L1) + V);
  let nh = max(dot(Nb, Hh), 0.0);
  let shin = mix(110.0, 45.0, rindW);
  let spec = pow(nh, shin) * (shin + 8.0) / 40.0;
  let refl = env(reflect(-V, Nb));
  col += refl * fres * 0.9 + vec3f(1.0, 0.97, 0.92) * spec * 0.35 + vec3f(1.0, 0.95, 0.88) * pow(nh, 7.0) * 0.05;

  var alpha = mix(0.8, 0.96, rindW);
  alpha = mix(alpha, 0.92, pithW);
  alpha = clamp(alpha + fres * 0.15, 0.0, 1.0);
  if (!ff) {
    col = base * mix(U.deep.rgb * 1.0, vec3f(1.0), 0.35) * irr * 0.8 + sss * ao * 0.8;
    alpha = 1.0;
  }
  return vec4f(srgb(tonemap(col)), alpha);
}

@fragment fn fsMem(in: VOut) -> @location(0) vec4f {
  var N = normalize(in.n);
  let V = normalize(U.cam.xyz - in.wp);
  if (dot(N, V) < 0.0) { N = -N; }
  let fib = hash21(vec2f(floor(in.m.x * 40.0), floor(in.m.z * 8.0)));
  let col = vec3f(1.0, 0.86, 0.55) * (irradiance(N, in.wp) * 0.8 + 0.25) * mix(0.9, 1.05, fib);
  return vec4f(srgb(tonemap(col)), 0.5);
}

struct BOut {
  @builtin(position) pos: vec4f,
  @location(0) wp: vec3f,
  @location(1) n: vec3f,
};
@vertex fn vsB(@location(0) p: vec3f, @location(1) cr: vec4f, @location(2) c0: vec4f, @location(3) c1: vec4f, @location(4) c2: vec4f) -> BOut {
  let F = mat3x3f(c0.xyz, c1.xyz, c2.xyz);
  let wp = cr.xyz + F * (p * cr.w);
  var o: BOut;
  o.pos = U.vp * vec4f(wp, 1.0);
  o.wp = wp;
  o.n = normalize(F * p);
  return o;
}
@fragment fn fsB(in: BOut) -> @location(0) vec4f {
  let N = normalize(in.n);
  let V = normalize(U.cam.xyz - in.wp);
  let ndv = clamp(dot(N, V), 0.0, 1.0);
  let fres = pow(1.0 - ndv, 3.0);
  let nh = max(dot(N, normalize(normalize(L1) + V)), 0.0);
  let base = mix(U.light.rgb, vec3f(1.0, 0.95, 0.85), 0.55);
  var col = base * (irradiance(N, in.wp) * 0.7 + 0.2) + vec3f(1.0, 0.97, 0.9) * (fres * 0.45 + pow(nh, 60.0) * 0.9);
  return vec4f(srgb(tonemap(col)), 0.42 + fres * 0.45);
}

struct GOut { @builtin(position) pos: vec4f, @location(0) xz: vec2f };
@vertex fn vsG(@builtin(vertex_index) vi: u32) -> GOut {
  var c = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 0.0), vec2f(1.0, 1.0), vec2f(0.0, 1.0));
  let q = c[vi];
  let xz = mix(U.gb.xy, U.gb.zw, q);
  var o: GOut;
  o.pos = U.vp * vec4f(xz.x, 0.0, xz.y, 1.0);
  o.xz = xz;
  return o;
}
@fragment fn fsG(in: GOut) -> @location(0) vec4f {
  var acc = 0.0;
  let n = arrayLength(&SH);
  for (var i = 0u; i < n; i++) {
    let q = SH[i];
    let h = q.y;
    let sp = vec2f(q.x + h * 0.2, q.z - h * 0.12);
    let sg = 0.13 + 0.32 * h;
    let d = in.xz - sp;
    acc += exp(-dot(d, d) / (2.0 * sg * sg)) / (1.0 + 5.0 * h) * 0.55;
  }
  let e = min(in.xz - U.gb.xy, U.gb.zw - in.xz);
  let fade = smoothstep(0.0, 0.7, min(e.x, e.y));
  let a = (1.0 - exp(-acc * 0.6)) * 0.6 * fade;
  return vec4f(vec3f(0.34, 0.23, 0.14), a);
}

struct BgOut { @builtin(position) pos: vec4f };
@vertex fn vsBg(@builtin(vertex_index) vi: u32) -> BgOut {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var o: BgOut;
  o.pos = vec4f(p[vi], 0.5, 1.0);
  return o;
}
@fragment fn fsBg(in: BgOut) -> @location(0) vec4f {
  let uv = in.pos.xy / U.misc.yz;
  var col = mix(vec3f(0.985, 0.962, 0.915), vec3f(0.935, 0.9, 0.83), smoothstep(0.4, 1.0, uv.y));
  let d = (uv - vec2f(0.5, 0.55)) * vec2f(1.0, 0.8);
  col *= 1.0 - 0.07 * dot(d, d) * 2.0;
  return vec4f(col, 1.0);
}

struct LOut { @builtin(position) pos: vec4f };
@vertex fn vsL(@location(0) p: vec3f) -> LOut {
  var o: LOut;
  o.pos = U.vp * vec4f(p, 1.0);
  return o;
}
@fragment fn fsL(in: LOut) -> @location(0) vec4f {
  return vec4f(0.32, 0.12, 0.02, 0.32);
}
`;

function sphereMesh(nu = 12, nv = 8) {
  const v: number[] = [], idx: number[] = [];
  for (let j = 0; j <= nv; j++) {
    const ph = (j / nv) * Math.PI;
    for (let i = 0; i <= nu; i++) {
      const th = (i / nu) * Math.PI * 2;
      v.push(Math.sin(ph) * Math.cos(th), Math.cos(ph), Math.sin(ph) * Math.sin(th));
    }
  }
  for (let j = 0; j < nv; j++)
    for (let i = 0; i < nu; i++) {
      const a = j * (nu + 1) + i, b = a + nu + 1;
      idx.push(a, a + 1, b, a + 1, b + 1, b);
    }
  return { v: new Float32Array(v), i: new Uint32Array(idx) };
}

function mul(a: number[], b: number[]) {
  const o = new Array(16).fill(0);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
  return o;
}
const norm3 = (v: number[]) => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
const cr3 = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

export async function createJelly(canvas: HTMLCanvasElement) {
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No suitable GPU adapter was found.');
  const device = await adapter.requestDevice();
  device.addEventListener?.('uncapturederror', (e) => console.error('WebGPU:', e.error?.message));
  const ctx = canvas.getContext('webgpu');
  if (!ctx) throw new Error('Could not create a WebGPU canvas context.');
  const format = navigator.gpu.getPreferredCanvasFormat();
  ctx.configure({ device, format, alphaMode: 'opaque' });

  const module = device.createShaderModule({ code: SHADER });
  const info = await module.getCompilationInfo();
  const errs = info.messages.filter((m) => m.type === 'error');
  if (errs.length) throw new Error('Shader error: ' + errs.map((m) => `${m.lineNum}: ${m.message}`).join(' | '));

  // ---- simulation + geometry
  const sim = createSim();
  const surf = buildSurface();
  const mem = buildMembranes();
  const bub = buildBubbles();
  const sph = sphereMesh();
  sim.updateStrain(sim.pos);
  evalMesh(surf, sim.pos, sim.nodeStrain);

  const mk = (size: number, usage: number, data?: ArrayBufferView) => {
    const b = device.createBuffer({ size: Math.ceil(size / 4) * 4, usage: usage | GPUBufferUsage.COPY_DST });
    if (data) device.queue.writeBuffer(b, 0, data);
    return b;
  };
  const surfV = mk(surf.data.byteLength, GPUBufferUsage.VERTEX);
  const surfI = mk(surf.index.byteLength, GPUBufferUsage.INDEX, surf.index);
  const memV = mk(mem.data.byteLength, GPUBufferUsage.VERTEX);
  const memI = mk(mem.index.byteLength, GPUBufferUsage.INDEX, mem.index);
  const sphV = mk(sph.v.byteLength, GPUBufferUsage.VERTEX, sph.v);
  const sphI = mk(sph.i.byteLength, GPUBufferUsage.INDEX, sph.i);
  const bubB = mk(bub.data.byteLength, GPUBufferUsage.VERTEX);
  const nodeV = mk(NN * 12, GPUBufferUsage.VERTEX);
  const lineI = mk(sim.axisEdges.byteLength, GPUBufferUsage.INDEX, sim.axisEdges);
  const uniB = mk(176, GPUBufferUsage.UNIFORM);
  const shadowData = new Float32Array(SHADOW_NODES.length * 4);
  const shadowB = mk(shadowData.byteLength, GPUBufferUsage.STORAGE);
  const nodeF = new Float32Array(NN * 3);

  const bgl = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
    ],
  });
  const bind = device.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: { buffer: uniB } }, { binding: 1, resource: { buffer: shadowB } }] });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });

  const alphaBlend = {
    color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
  };
  const meshAttrs = [
    { shaderLocation: 0, offset: 0, format: 'float32x3' },
    { shaderLocation: 1, offset: 12, format: 'float32x3' },
    { shaderLocation: 2, offset: 24, format: 'float32x3' },
    { shaderLocation: 3, offset: 36, format: 'float32x3' },
  ];
  const meshBuf = { arrayStride: 48, attributes: meshAttrs };
  const ms = { count: 4 };
  const depth = (write: boolean, cmp = 'less') => ({ format: 'depth24plus', depthWriteEnabled: write, depthCompare: cmp });
  const pipe = (o: any) => device.createRenderPipeline({ layout, multisample: ms, ...o });

  const pBg = pipe({
    vertex: { module, entryPoint: 'vsBg' },
    fragment: { module, entryPoint: 'fsBg', targets: [{ format }] },
    depthStencil: depth(false, 'always'),
  });
  const pGround = pipe({
    vertex: { module, entryPoint: 'vsG' },
    fragment: { module, entryPoint: 'fsG', targets: [{ format, blend: alphaBlend }] },
    depthStencil: depth(false, 'always'),
  });
  const pBack = pipe({
    vertex: { module, entryPoint: 'vs', buffers: [meshBuf] },
    fragment: { module, entryPoint: 'fs', targets: [{ format }] },
    primitive: { cullMode: 'front' },
    depthStencil: depth(true),
  });
  const pFront = pipe({
    vertex: { module, entryPoint: 'vs', buffers: [meshBuf] },
    fragment: { module, entryPoint: 'fs', targets: [{ format, blend: alphaBlend }] },
    primitive: { cullMode: 'back' },
    depthStencil: depth(true),
  });
  const pMem = pipe({
    vertex: { module, entryPoint: 'vs', buffers: [meshBuf] },
    fragment: { module, entryPoint: 'fsMem', targets: [{ format, blend: alphaBlend }] },
    primitive: { cullMode: 'none' },
    depthStencil: depth(false),
  });
  const pBub = pipe({
    vertex: {
      module, entryPoint: 'vsB',
      buffers: [
        { arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] },
        {
          arrayStride: 64, stepMode: 'instance',
          attributes: [
            { shaderLocation: 1, offset: 0, format: 'float32x4' },
            { shaderLocation: 2, offset: 16, format: 'float32x4' },
            { shaderLocation: 3, offset: 32, format: 'float32x4' },
            { shaderLocation: 4, offset: 48, format: 'float32x4' },
          ],
        },
      ],
    },
    fragment: { module, entryPoint: 'fsB', targets: [{ format, blend: alphaBlend }] },
    primitive: { cullMode: 'back' },
    depthStencil: depth(false),
  });
  const pLine = pipe({
    vertex: { module, entryPoint: 'vsL', buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }] },
    fragment: { module, entryPoint: 'fsL', targets: [{ format, blend: alphaBlend }] },
    primitive: { topology: 'line-list' },
    depthStencil: depth(false, 'always'),
  });

  // ---- targets
  let msaaTex, depthTex, W = 1, Hh = 1;
  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(2, Math.floor(canvas.clientWidth * dpr));
    const h = Math.max(2, Math.floor(canvas.clientHeight * dpr));
    if (w === W && h === Hh && msaaTex) return;
    W = w; Hh = h;
    canvas.width = w; canvas.height = h;
    msaaTex?.destroy(); depthTex?.destroy();
    msaaTex = device.createTexture({ size: [w, h], sampleCount: 4, format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    depthTex = device.createTexture({ size: [w, h], sampleCount: 4, format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT });
  }
  const ro = new ResizeObserver(resize);
  ro.observe(canvas);
  resize();

  // ---- camera
  const FOV = (30 * Math.PI) / 180;
  const tanH = Math.tan(FOV / 2);
  let eye = [0, 1, 5], right = [1, 0, 0], up = [0, 1, 0], fwd = [0, 0, -1], vp = [];
  function updateCamera() {
    const aspect = W / Hh;
    const dist = Math.max(5.4, 4.7 / aspect);
    const portrait = aspect < 0.9;
    const target = [0, portrait ? -0.35 : 0.55, 0];
    const dir = norm3([0.14, 0.3, 1]);
    eye = [target[0] + dir[0] * dist, target[1] + dir[1] * dist, target[2] + dir[2] * dist];
    const z = norm3([eye[0] - target[0], eye[1] - target[1], eye[2] - target[2]]);
    const x = norm3(cr3([0, 1, 0], z));
    const y = cr3(z, x);
    right = x; up = y; fwd = [-z[0], -z[1], -z[2]];
    const view = [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
      -(x[0] * eye[0] + x[1] * eye[1] + x[2] * eye[2]), -(y[0] * eye[0] + y[1] * eye[1] + y[2] * eye[2]), -(z[0] * eye[0] + z[1] * eye[1] + z[2] * eye[2]), 1];
    const f = 1 / tanH, n = 0.1, fa = 60;
    const proj = [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, fa / (n - fa), -1, 0, 0, (n * fa) / (n - fa), 0];
    vp = mul(proj, view);
  }
  function pointerRay(ev: PointerEvent) {
    const r = canvas.getBoundingClientRect();
    const nx = ((ev.clientX - r.left) / r.width) * 2 - 1;
    const ny = 1 - ((ev.clientY - r.top) / r.height) * 2;
    const aspect = r.width / r.height;
    const d = norm3([
      fwd[0] + nx * tanH * aspect * right[0] + ny * tanH * up[0],
      fwd[1] + nx * tanH * aspect * right[1] + ny * tanH * up[1],
      fwd[2] + nx * tanH * aspect * right[2] + ny * tanH * up[2],
    ]);
    return d;
  }

  // ---- interaction
  let grabbing = false, grabPlane = null;
  function planePoint(d: number[]) {
    const t = ((grabPlane.p[0] - eye[0]) * fwd[0] + (grabPlane.p[1] - eye[1]) * fwd[1] + (grabPlane.p[2] - eye[2]) * fwd[2]) /
      (d[0] * fwd[0] + d[1] * fwd[1] + d[2] * fwd[2]);
    return [eye[0] + d[0] * t, eye[1] + d[1] * t, eye[2] + d[2] * t];
  }
  canvas.addEventListener('pointerdown', (ev) => {
    const d = pointerRay(ev);
    const hit = raycast(surf, eye, d);
    if (!hit) return;
    canvas.setPointerCapture(ev.pointerId);
    grabbing = true;
    grabPlane = { p: hit.world };
    sim.startGrab(hit.rest, hit.world);
    grabPlane.start = planePoint(d);
    canvas.style.cursor = 'grabbing';
    ev.preventDefault();
  });
  canvas.addEventListener('pointermove', (ev) => {
    const d = pointerRay(ev);
    if (grabbing) {
      const p = planePoint(d);
      sim.moveGrab([p[0] - grabPlane.start[0] + grabPlane.p[0], p[1] - grabPlane.start[1] + grabPlane.p[1], p[2] - grabPlane.start[2] + grabPlane.p[2]]);
    } else if (ev.pointerType === 'mouse') {
      canvas.style.cursor = raycast(surf, eye, d) ? 'grab' : 'default';
    }
  });
  const release = (ev) => {
    if (!grabbing) return;
    grabbing = false;
    sim.endGrab();
    canvas.style.cursor = 'grab';
    try { canvas.releasePointerCapture(ev.pointerId); } catch {}
  };
  canvas.addEventListener('pointerup', release);
  canvas.addEventListener('pointercancel', release);

  // ---- state + loop
  let paused = false, slow = false, showMesh = false, running = true;
  let preset: PresetName = 'orange';
  const cur = JSON.parse(JSON.stringify(PRESETS.orange));
  let acc = 0, last = performance.now(), alpha = 1;
  const uni = new Float32Array(44);

  function frame(now: number) {
    if (!running) return;
    requestAnimationFrame(frame);
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    resize();
    if (!paused) {
      acc += dt * (slow ? 0.25 : 1);
      let n = 0;
      while (acc >= STEP && n < 3) { sim.step(); acc -= STEP; n++; }
      if (n === 3) acc = 0;
      alpha = acc / STEP;
    }
    const src = sim.interpolate(alpha);
    sim.updateStrain(src);
    evalMesh(surf, src, sim.nodeStrain);
    evalMesh(mem, src, sim.nodeStrain);
    evalBubbles(bub, src);
    for (let i = 0; i < NN * 3; i++) nodeF[i] = src[i];

    // contact shadow samples + ground quad bounds
    let minx = 1e9, minz = 1e9, maxx = -1e9, maxz = -1e9;
    for (let s = 0; s < SHADOW_NODES.length; s++) {
      const o = SHADOW_NODES[s] * 3;
      const x = src[o], y = Math.max(0, src[o + 1]), z = src[o + 2];
      shadowData[s * 4] = x; shadowData[s * 4 + 1] = y; shadowData[s * 4 + 2] = z;
      if (x < minx) minx = x; if (x > maxx) maxx = x; if (z < minz) minz = z; if (z > maxz) maxz = z;
    }
    for (const k of Object.keys(cur)) for (let c = 0; c < 3; c++) cur[k][c] += (PRESETS[preset][k][c] - cur[k][c]) * 0.12;

    updateCamera();
    uni.set(vp, 0);
    uni.set([eye[0], eye[1], eye[2], 0], 16);
    uni.set([...cur.deep, 0], 20); uni.set([...cur.light, 0], 24);
    uni.set([...cur.rind, 0], 28); uni.set([...cur.pith, 0], 32);
    uni.set([now / 1000, W, Hh, 0], 36);
    uni.set([minx - 1.8, minz - 1.8, maxx + 1.8 + 0.4, maxz + 1.8], 40);
    device.queue.writeBuffer(uniB, 0, uni);
    device.queue.writeBuffer(shadowB, 0, shadowData);
    device.queue.writeBuffer(surfV, 0, surf.data);
    device.queue.writeBuffer(memV, 0, mem.data);
    device.queue.writeBuffer(bubB, 0, bub.data);
    if (showMesh) device.queue.writeBuffer(nodeV, 0, nodeF);

    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view: msaaTex.createView(), resolveTarget: ctx.getCurrentTexture().createView(), clearValue: { r: 0.96, g: 0.93, b: 0.86, a: 1 }, loadOp: 'clear', storeOp: 'discard' }],
      depthStencilAttachment: { view: depthTex.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
    });
    pass.setBindGroup(0, bind);
    pass.setPipeline(pBg); pass.draw(3);
    pass.setPipeline(pGround); pass.draw(6);
    pass.setVertexBuffer(0, surfV); pass.setIndexBuffer(surfI, 'uint32');
    pass.setPipeline(pBack); pass.drawIndexed(surf.index.length);
    pass.setVertexBuffer(0, memV); pass.setIndexBuffer(memI, 'uint32');
    pass.setPipeline(pMem); pass.drawIndexed(mem.index.length);
    pass.setPipeline(pBub);
    pass.setVertexBuffer(0, sphV); pass.setVertexBuffer(1, bubB); pass.setIndexBuffer(sphI, 'uint32');
    pass.drawIndexed(sph.i.length, bub.n);
    pass.setVertexBuffer(0, surfV); pass.setIndexBuffer(surfI, 'uint32');
    pass.setPipeline(pFront); pass.drawIndexed(surf.index.length);
    if (showMesh) {
      pass.setPipeline(pLine);
      pass.setVertexBuffer(0, nodeV); pass.setIndexBuffer(lineI, 'uint32');
      pass.drawIndexed(sim.axisEdges.length);
    }
    pass.end();
    device.queue.submit([enc.finish()]);
  }
  canvas.style.cursor = 'default';
  canvas.style.touchAction = 'none';
  requestAnimationFrame(frame);

  return {
    setFirmness: (v: number) => sim.setFirmness(v),
    setDamping: (v: number) => sim.setDamping(v),
    nudge: () => sim.nudge(),
    reset: () => { sim.endGrab(); grabbing = false; sim.reset(); acc = 0; alpha = 1; },
    setPaused: (b: boolean) => { paused = b; },
    setMesh: (b: boolean) => { showMesh = b; },
    setSlow: (b: boolean) => { slow = b; },
    setPreset: (p: PresetName) => { preset = p; },
    stats: () => sim.stats(),
    destroy: () => { running = false; ro.disconnect(); device.destroy(); },
  };
}
