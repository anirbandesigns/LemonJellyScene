// Soft-body simulation for the Citrus Jelly slice (no DOM / GPU dependencies).
// A polar hexahedral lattice (radial x angular x depth) is split into tetrahedra and
// solved with small-step XPBD: distance constraints + per-tet volume preservation.
// Render geometry (surface, membranes, bubbles) is embedded in lattice cells so it
// deforms with the flesh.

export const NR = 9;
export const NA = 16;
export const NZ = 3;
export const R = 1;
export const RI = 0.25;
export const T = 0.2;
const SJ = NR + 1;
const SK = SJ * (NA + 1);
export const NN = SK * (NZ + 1);
export const nid = (i: number, j: number, k: number) => k * SK + j * SJ + i;
const COFF = [0, 1, SJ, SJ + 1, SK, SK + 1, SK + SJ, SK + SJ + 1];

export const STEP = 1 / 60;
export const SUB = 8;
const H = STEP / SUB;
const GRAV = 7.5;
const MAX_STRETCH = 2.0;
const MIN_STRETCH = 0.5;

function restAt(fi: number, fj: number, fk: number): [number, number, number] {
  const r = RI + (fi * (R - RI)) / NR;
  const th = (fj * Math.PI) / NA;
  return [r * Math.cos(th), r * Math.sin(th), ((fk / NZ) * 2 - 1) * T];
}

// ---------------------------------------------------------------- cell embedding
const S = new Float64Array(13);
function evalCell(src: ArrayLike<number>, base: number, u: number, v: number, w: number, str?: ArrayLike<number>) {
  let px = 0, py = 0, pz = 0, ux = 0, uy = 0, uz = 0, vx = 0, vy = 0, vz = 0, wx = 0, wy = 0, wz = 0, s = 0;
  for (let m = 0; m < 8; m++) {
    const a = m & 1, b = (m >> 1) & 1, c = m >> 2;
    const n = base + COFF[m];
    const o = n * 3;
    const fu = a ? u : 1 - u, fv = b ? v : 1 - v, fw = c ? w : 1 - w;
    const gu = a ? 1 : -1, gv = b ? 1 : -1, gw = c ? 1 : -1;
    const x = src[o], y = src[o + 1], z = src[o + 2];
    const wt = fu * fv * fw;
    px += wt * x; py += wt * y; pz += wt * z;
    const wU = gu * fv * fw; ux += wU * x; uy += wU * y; uz += wU * z;
    const wV = fu * gv * fw; vx += wV * x; vy += wV * y; vz += wV * z;
    const wW = fu * fv * gw; wx += wW * x; wy += wW * y; wz += wW * z;
    if (str) s += wt * str[n];
  }
  S[0] = px; S[1] = py; S[2] = pz;
  S[3] = ux; S[4] = uy; S[5] = uz;
  S[6] = vx; S[7] = vy; S[8] = vz;
  S[9] = wx; S[10] = wy; S[11] = wz;
  S[12] = s;
}

function cross(a: number[], b: number[]) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

// Inverse of the cell Jacobian (rows) at rest for a point, returned as 9 numbers + det
function invJac(restArr: ArrayLike<number>, base: number, u: number, v: number, w: number) {
  evalCell(restArr, base, u, v, w);
  const a = [S[3], S[4], S[5]], b = [S[6], S[7], S[8]], c = [S[9], S[10], S[11]];
  const bc = cross(b, c), ca = cross(c, a), ab = cross(a, b);
  const det = dot(a, bc);
  const id = 1 / det;
  return [bc[0] * id, bc[1] * id, bc[2] * id, ca[0] * id, ca[1] * id, ca[2] * id, ab[0] * id, ab[1] * id, ab[2] * id];
}

// ---------------------------------------------------------------- render meshes
export interface Mesh {
  n: number;
  base: Int32Array;
  uvw: Float32Array;
  coff: Float32Array;
  weld: Int32Array;
  nWeld: number;
  index: Uint32Array;
  data: Float32Array; // 12 floats / vertex: pos3 nrm3 mat3 face thick strain
  restPos: Float32Array;
}

function roundRest(p: number[], rho: number) {
  const q = [p[0], p[1], p[2]];
  q[2] = Math.max(-(T - rho), Math.min(T - rho, q[2]));
  for (let it = 0; it < 4; it++) {
    const r = Math.hypot(q[0], q[1]) || 1e-6;
    const rc = Math.max(RI + rho, Math.min(R - rho, r));
    q[0] *= rc / r; q[1] *= rc / r;
    if (q[1] < rho) q[1] = rho;
  }
  const d = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
  const len = Math.hypot(d[0], d[1], d[2]);
  if (len < 1e-6) return p;
  return [q[0] + (d[0] / len) * rho, q[1] + (d[1] / len) * rho, q[2] + (d[2] / len) * rho];
}

const smooth = (a: number, b: number, x: number) => {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

interface PatchSpec {
  face: number;
  nA: number;
  nB: number;
  at: (a: number, b: number) => [number, number, number]; // fractional lattice coords
  outward?: (p: number[]) => number[];
  rounded: boolean;
}

function buildMesh(patches: PatchSpec[]): Mesh {
  const verts: any[] = [];
  const idx: number[] = [];
  const weldMap = new Map<string, number>();
  let nWeld = 0;
  const SEG = Math.PI / 8;

  for (const P of patches) {
    const start = verts.length;
    for (let b = 0; b <= P.nB; b++) {
      for (let a = 0; a <= P.nA; a++) {
        const [fi, fj, fk] = P.at(a / P.nA, b / P.nB);
        const ci = Math.min(Math.floor(fi + 1e-9), NR - 1);
        const cj = Math.min(Math.floor(fj + 1e-9), NA - 1);
        const ck = Math.min(Math.floor(fk + 1e-9), NZ - 1);
        const u = fi - ci, v = fj - cj, w = fk - ck;
        const baseRest = restAt(fi, fj, fk);
        let rp: number[] = baseRest;
        const r = Math.hypot(baseRest[0], baseRest[1]);
        const th = Math.atan2(baseRest[1], baseRest[0]);
        if (P.rounded) {
          rp = roundRest(baseRest, 0.055);
          if (P.face === 0) {
            // lobes on the cut faces: each juice segment puffs outward slightly
            const f = (th / SEG) % 1;
            const bump = Math.pow(Math.sin(Math.PI * Math.min(1, Math.max(0, f))), 0.7);
            const wr = smooth(0.3, 0.42, r) * (1 - smooth(0.78, 0.9, r));
            rp = [rp[0], rp[1], rp[2] + Math.sign(baseRest[2]) * 0.03 * bump * wr];
          }
        }
        const base = nid(ci, cj, ck);
        const key = P.rounded
          ? `${Math.round(baseRest[0] * 400)},${Math.round(baseRest[1] * 400)},${Math.round(baseRest[2] * 400)}`
          : `u${verts.length}`;
        let wd = weldMap.get(key);
        if (wd === undefined) { wd = nWeld++; weldMap.set(key, wd); }
        const dEdge = Math.min(r - RI, R - r, baseRest[1]);
        verts.push({ base, u, v, w, rp, baseRest, r, th, wd, face: P.face, dEdge, ck });
      }
    }
    // triangles, oriented outward using the unrounded rest geometry
    const W = P.nA + 1;
    const tris: number[] = [];
    for (let b = 0; b < P.nB; b++) {
      for (let a = 0; a < P.nA; a++) {
        const i00 = start + b * W + a, i10 = i00 + 1, i01 = i00 + W, i11 = i01 + 1;
        tris.push(i00, i10, i11, i00, i11, i01);
      }
    }
    let flip = false;
    if (P.outward) {
      const mb = Math.floor(P.nB / 2), ma = Math.floor(P.nA / 2);
      const i00 = start + mb * W + ma;
      const p0 = verts[i00].baseRest, p1 = verts[i00 + 1].baseRest, p2 = verts[i00 + W + 1].baseRest;
      const nrm = cross([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]], [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]]);
      flip = dot(nrm, P.outward(p0)) < 0;
    }
    for (let t = 0; t < tris.length; t += 3) {
      if (flip) idx.push(tris[t], tris[t + 2], tris[t + 1]);
      else idx.push(tris[t], tris[t + 1], tris[t + 2]);
    }
  }

  const n = verts.length;
  const mesh: Mesh = {
    n,
    base: new Int32Array(n),
    uvw: new Float32Array(n * 3),
    coff: new Float32Array(n * 3),
    weld: new Int32Array(n),
    nWeld,
    index: new Uint32Array(idx),
    data: new Float32Array(n * 12),
    restPos: new Float32Array(n * 3),
  };
  const restLat = latticeRest;
  for (let i = 0; i < n; i++) {
    const V = verts[i];
    mesh.base[i] = V.base;
    mesh.uvw.set([V.u, V.v, V.w], i * 3);
    mesh.weld[i] = V.wd;
    mesh.restPos.set(V.rp, i * 3);
    // offset between true rest point and trilinear rest point, in cell parameter space
    evalCell(restLat, V.base, V.u, V.v, V.w);
    const off = [V.rp[0] - S[0], V.rp[1] - S[1], V.rp[2] - S[2]];
    const inv = invJac(restLat, V.base, V.u, V.v, V.w);
    mesh.coff.set([dot(inv.slice(0, 3), off), dot(inv.slice(3, 6), off), dot(inv.slice(6, 9), off)], i * 3);
    const d = mesh.data;
    const o = i * 12;
    d[o + 6] = V.r; d[o + 7] = V.th; d[o + 8] = V.baseRest[2] / T;
    d[o + 9] = V.face;
    d[o + 10] = 0.4 * (0.35 + 0.65 * smooth(0, 0.15, V.dEdge));
    d[o + 11] = 1;
  }
  return mesh;
}

const latticeRest = new Float32Array(NN * 3);
for (let k = 0; k <= NZ; k++)
  for (let j = 0; j <= NA; j++)
    for (let i = 0; i <= NR; i++) latticeRest.set(restAt(i, j, k), nid(i, j, k) * 3);

export function buildSurface(): Mesh {
  const sR = 3, sA = 4, sZ = 4;
  const radial = (p: number[]) => [p[0], p[1], 0];
  return buildMesh([
    { face: 0, nA: NR * sR, nB: NA * sA, at: (a, b) => [a * NR, b * NA, 0], outward: () => [0, 0, -1], rounded: true },
    { face: 0, nA: NR * sR, nB: NA * sA, at: (a, b) => [a * NR, b * NA, NZ], outward: () => [0, 0, 1], rounded: true },
    { face: 1, nA: NA * sA, nB: NZ * sZ, at: (a, b) => [NR, a * NA, b * NZ], outward: radial, rounded: true },
    { face: 2, nA: NA * sA, nB: NZ * sZ, at: (a, b) => [0, a * NA, b * NZ], outward: (p) => [-p[0], -p[1], 0], rounded: true },
    { face: 3, nA: NR * sR, nB: NZ * sZ, at: (a, b) => [a * NR, 0, b * NZ], outward: () => [0, -1, 0], rounded: true },
    { face: 3, nA: NR * sR, nB: NZ * sZ, at: (a, b) => [a * NR, NA, b * NZ], outward: () => [0, -1, 0], rounded: true },
  ]);
}

export function buildMembranes(): Mesh {
  const patches: PatchSpec[] = [];
  for (let s = 1; s < 8; s++) {
    patches.push({
      face: 4, nA: (NR - 1) * 3, nB: 8,
      at: (a, b) => [a * (NR - 1), s * 2, 0.7 + b * (NZ - 1.4)],
      rounded: false,
    });
  }
  return buildMesh(patches);
}

export function evalMesh(mesh: Mesh, src: ArrayLike<number>, strain: ArrayLike<number>) {
  const d = mesh.data;
  for (let i = 0; i < mesh.n; i++) {
    const o = i * 12;
    evalCell(src, mesh.base[i], mesh.uvw[i * 3], mesh.uvw[i * 3 + 1], mesh.uvw[i * 3 + 2], strain);
    const c0 = mesh.coff[i * 3], c1 = mesh.coff[i * 3 + 1], c2 = mesh.coff[i * 3 + 2];
    d[o] = S[0] + S[3] * c0 + S[6] * c1 + S[9] * c2;
    d[o + 1] = S[1] + S[4] * c0 + S[7] * c1 + S[10] * c2;
    d[o + 2] = S[2] + S[5] * c0 + S[8] * c1 + S[11] * c2;
    d[o + 11] = S[12];
  }
  const acc = new Float64Array(mesh.nWeld * 3);
  const ix = mesh.index;
  for (let t = 0; t < ix.length; t += 3) {
    const a = ix[t] * 12, b = ix[t + 1] * 12, c = ix[t + 2] * 12;
    const e1x = d[b] - d[a], e1y = d[b + 1] - d[a + 1], e1z = d[b + 2] - d[a + 2];
    const e2x = d[c] - d[a], e2y = d[c + 1] - d[a + 1], e2z = d[c + 2] - d[a + 2];
    const nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
    for (let q = 0; q < 3; q++) {
      const w = mesh.weld[ix[t + q]] * 3;
      acc[w] += nx; acc[w + 1] += ny; acc[w + 2] += nz;
    }
  }
  for (let i = 0; i < mesh.n; i++) {
    const w = mesh.weld[i] * 3;
    const l = Math.sqrt(acc[w] * acc[w] + acc[w + 1] * acc[w + 1] + acc[w + 2] * acc[w + 2]) || 1;
    const o = i * 12;
    d[o + 3] = acc[w] / l; d[o + 4] = acc[w + 1] / l; d[o + 5] = acc[w + 2] / l;
  }
}

// ---------------------------------------------------------------- bubbles
export interface Bubbles { n: number; base: Int32Array; uvw: Float32Array; inv: Float32Array; radius: Float32Array; data: Float32Array; }

export function buildBubbles(count = 70): Bubbles {
  let seed = 1234567;
  const rnd = () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const B: Bubbles = { n: count, base: new Int32Array(count), uvw: new Float32Array(count * 3), inv: new Float32Array(count * 9), radius: new Float32Array(count), data: new Float32Array(count * 16) };
  for (let q = 0; q < count; q++) {
    const fi = 2.4 + rnd() * (NR - 2 - 2.4 - 0.2);
    const seg = Math.floor(rnd() * 8);
    const fj = seg * 2 + 0.35 + rnd() * 1.3;
    const fk = 0.65 + rnd() * (NZ - 1.3);
    const ci = Math.floor(fi), cj = Math.floor(fj), ck = Math.floor(fk);
    B.base[q] = nid(ci, cj, ck);
    B.uvw.set([fi - ci, fj - cj, fk - ck], q * 3);
    B.inv.set(invJac(latticeRest, B.base[q], fi - ci, fj - cj, fk - ck), q * 9);
    B.radius[q] = 0.016 + Math.pow(rnd(), 2) * 0.03;
  }
  return B;
}

export function evalBubbles(B: Bubbles, src: ArrayLike<number>) {
  for (let q = 0; q < B.n; q++) {
    evalCell(src, B.base[q], B.uvw[q * 3], B.uvw[q * 3 + 1], B.uvw[q * 3 + 2]);
    const o = q * 16;
    B.data[o] = S[0]; B.data[o + 1] = S[1]; B.data[o + 2] = S[2]; B.data[o + 3] = B.radius[q];
    // F = Md * invMr ; column n = sum_m Md_m * inv[m*3+n]
    for (let n = 0; n < 3; n++) {
      for (let c = 0; c < 3; c++) {
        B.data[o + 4 + n * 4 + c] =
          S[3 + c] * B.inv[q * 9 + n] + S[6 + c] * B.inv[q * 9 + 3 + n] + S[9 + c] * B.inv[q * 9 + 6 + n];
      }
      B.data[o + 4 + n * 4 + 3] = 0;
    }
  }
}

// ---------------------------------------------------------------- picking
export function raycast(mesh: Mesh, o: number[], d: number[]) {
  const D = mesh.data, ix = mesh.index;
  let best = Infinity, bt = -1, bu = 0, bv = 0;
  for (let t = 0; t < ix.length; t += 3) {
    const a = ix[t] * 12, b = ix[t + 1] * 12, c = ix[t + 2] * 12;
    const e1x = D[b] - D[a], e1y = D[b + 1] - D[a + 1], e1z = D[b + 2] - D[a + 2];
    const e2x = D[c] - D[a], e2y = D[c + 1] - D[a + 1], e2z = D[c + 2] - D[a + 2];
    const px = d[1] * e2z - d[2] * e2y, py = d[2] * e2x - d[0] * e2z, pz = d[0] * e2y - d[1] * e2x;
    const det = e1x * px + e1y * py + e1z * pz;
    if (Math.abs(det) < 1e-12) continue;
    const id = 1 / det;
    const tx = o[0] - D[a], ty = o[1] - D[a + 1], tz = o[2] - D[a + 2];
    const u = (tx * px + ty * py + tz * pz) * id;
    if (u < 0 || u > 1) continue;
    const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x;
    const v = (d[0] * qx + d[1] * qy + d[2] * qz) * id;
    if (v < 0 || u + v > 1) continue;
    const tt = (e2x * qx + e2y * qy + e2z * qz) * id;
    if (tt > 1e-4 && tt < best) { best = tt; bt = t; bu = u; bv = v; }
  }
  if (bt < 0) return null;
  const i0 = ix[bt], i1 = ix[bt + 1], i2 = ix[bt + 2];
  const w0 = 1 - bu - bv;
  const world = [0, 0, 0], rest = [0, 0, 0];
  for (let k = 0; k < 3; k++) {
    world[k] = w0 * D[i0 * 12 + k] + bu * D[i1 * 12 + k] + bv * D[i2 * 12 + k];
    rest[k] = w0 * mesh.restPos[i0 * 3 + k] + bu * mesh.restPos[i1 * 3 + k] + bv * mesh.restPos[i2 * 3 + k];
  }
  return { t: best, world, rest };
}

// ---------------------------------------------------------------- simulation
export function createSim() {
  const rest = latticeRest;
  const pos = new Float64Array(NN * 3);
  const prev = new Float64Array(NN * 3);
  const vel = new Float64Array(NN * 3);
  const invM = new Float64Array(NN);
  const nodeStrain = new Float32Array(NN).fill(1);

  // tetrahedra (Kuhn split, conforming across the structured lattice)
  const perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
  const tetArr: number[] = [];
  const v0Arr: number[] = [];
  const mass = new Float64Array(NN);
  const edgeMap = new Map<number, number>();
  const eA: number[] = [], eB: number[] = [], eSV: number[] = [], eSVE: number[] = [];

  for (let k = 0; k < NZ; k++)
    for (let j = 0; j < NA; j++)
      for (let i = 0; i < NR; i++) {
        const cm = i === NR - 1 ? 7 : i === NR - 2 ? 2.2 : i === 0 ? 2.5 : 1;
        for (const pm of perms) {
          const v = [0, 0, 0];
          const ids = [nid(i, j, k)];
          for (const q of pm) { v[q] = 1; ids.push(nid(i + v[0], j + v[1], k + v[2])); }
          const p = (n: number) => [rest[n * 3], rest[n * 3 + 1], rest[n * 3 + 2]];
          const p0 = p(ids[0]), p1 = p(ids[1]), p2 = p(ids[2]), p3 = p(ids[3]);
          const sub = (a: number[], b: number[]) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
          let V = dot(sub(p1, p0), cross(sub(p2, p0), sub(p3, p0))) / 6;
          if (V < 0) { const t = ids[2]; ids[2] = ids[3]; ids[3] = t; V = -V; }
          tetArr.push(...ids);
          v0Arr.push(V);
          for (const n of ids) mass[n] += V / 4;
          for (let a = 0; a < 4; a++)
            for (let b = a + 1; b < 4; b++) {
              const lo = Math.min(ids[a], ids[b]), hi = Math.max(ids[a], ids[b]);
              const key = lo * NN + hi;
              let e = edgeMap.get(key);
              if (e === undefined) { e = eA.length; edgeMap.set(key, e); eA.push(lo); eB.push(hi); eSV.push(0); eSVE.push(0); }
              eSV[e] += V; eSVE[e] += V * cm;
            }
        }
      }

  const NT = v0Arr.length;
  const NE = eA.length;
  const tet = new Int32Array(tetArr);
  const V0 = new Float64Array(v0Arr);
  const ea = new Int32Array(eA), eb = new Int32Array(eB);
  const L0 = new Float64Array(NE);
  const kRel = new Float64Array(NE);
  const axis: number[] = [];
  const jOf = (n: number) => Math.floor((n % SK) / SJ);
  for (let e = 0; e < NE; e++) {
    const a = ea[e] * 3, b = eb[e] * 3;
    L0[e] = Math.hypot(rest[a] - rest[b], rest[a + 1] - rest[b + 1], rest[a + 2] - rest[b + 2]);
    let k = eSVE[e] / (L0[e] * L0[e]);
    const ja = jOf(ea[e]), jb = jOf(eb[e]);
    if (ja === jb && ja % 2 === 0 && ja > 0 && ja < NA) k *= 2.2; // firm internal membranes
    kRel[e] = k;
    const d = eb[e] - ea[e];
    if (d === 1 || d === SJ || d === SK) axis.push(ea[e], eb[e]);
  }
  for (let i = 0; i < NN; i++) invM[i] = 1 / mass[i];
  const axisEdges = new Uint32Array(axis);

  // tunable parameters
  const eAlpha = new Float64Array(NE);
  const vAlpha = new Float64Array(NT);
  let kd = 0.006;
  const GRAB_ALPHA = 0.004 / (H * H);

  function setFirmness(s: number) {
    const E = 60 * Math.pow(10, (s - 0.5) * 1.4);
    const Kv = 5 * E;
    for (let e = 0; e < NE; e++) eAlpha[e] = 1 / (E * kRel[e]) / (H * H);
    for (let t = 0; t < NT; t++) vAlpha[t] = 1 / (Kv * V0[t]) / (H * H);
  }
  function setDamping(d: number) {
    kd = 0.0015 * Math.pow(25, d);
  }
  setFirmness(0.5);
  setDamping(0.5);

  // grab state
  let gN = 0;
  const gIdx = new Int32Array(NN);
  const gW = new Float64Array(NN);
  const gTarget = [0, 0, 0];
  let gActive = false;
  let gAnchorOffset = [0, 0, 0];

  function anchor() {
    const p = [0, 0, 0];
    for (let q = 0; q < gN; q++) {
      const o = gIdx[q] * 3;
      p[0] += gW[q] * pos[o]; p[1] += gW[q] * pos[o + 1]; p[2] += gW[q] * pos[o + 2];
    }
    return p;
  }
  function startGrab(restHit: number[], worldHit: number[]) {
    const sigma = 0.11;
    gN = 0;
    let sum = 0;
    for (let n = 0; n < NN; n++) {
      const dx = rest[n * 3] - restHit[0], dy = rest[n * 3 + 1] - restHit[1], dz = rest[n * 3 + 2] - restHit[2];
      const w = Math.exp(-(dx * dx + dy * dy + dz * dz) / (2 * sigma * sigma));
      if (w > 0.03) { gIdx[gN] = n; gW[gN] = w; gN++; sum += w; }
    }
    for (let q = 0; q < gN; q++) gW[q] /= sum;
    const a = anchor();
    // offset between the anchor (weighted flesh point) and the point the user touched
    gAnchorOffset = [a[0] - worldHit[0], a[1] - worldHit[1], a[2] - worldHit[2]];
    gTarget[0] = a[0]; gTarget[1] = a[1]; gTarget[2] = a[2];
    gActive = true;
  }
  function moveGrab(p: number[]) {
    gTarget[0] = p[0] + gAnchorOffset[0];
    gTarget[1] = Math.max(0.03, p[1] + gAnchorOffset[1]);
    gTarget[2] = p[2] + gAnchorOffset[2];
  }
  function endGrab() { gActive = false; }

  const snapPrev = new Float64Array(NN * 3);
  const snapCur = new Float64Array(NN * 3);
  const render = new Float64Array(NN * 3);

  function reset() {
    const tilt = 0.09, yaw = -0.5;
    const ct = Math.cos(tilt), st = Math.sin(tilt), cy = Math.cos(yaw), sy = Math.sin(yaw);
    let minY = Infinity;
    for (let n = 0; n < NN; n++) {
      const x = rest[n * 3], y = rest[n * 3 + 1], z = rest[n * 3 + 2];
      const x1 = x * ct - y * st, y1 = x * st + y * ct;
      pos[n * 3] = x1 * cy + z * sy;
      pos[n * 3 + 1] = y1;
      pos[n * 3 + 2] = -x1 * sy + z * cy;
      minY = Math.min(minY, y1);
    }
    for (let n = 0; n < NN; n++) pos[n * 3 + 1] += 1.0 - minY;
    vel.fill(0);
    prev.set(pos);
    snapPrev.set(pos); snapCur.set(pos);
    gActive = false;
  }

  function nudge() {
    const vx = (Math.random() - 0.5) * 3.2, vz = (Math.random() - 0.5) * 1.2;
    const spin = (Math.random() - 0.5) * 5;
    let cx = 0, cz = 0;
    for (let n = 0; n < NN; n++) { cx += pos[n * 3]; cz += pos[n * 3 + 2]; }
    cx /= NN; cz /= NN;
    for (let n = 0; n < NN; n++) {
      vel[n * 3] += vx + spin * (pos[n * 3 + 1]) * 0.6;
      vel[n * 3 + 1] += 4.2;
      vel[n * 3 + 2] += vz - spin * (pos[n * 3] - cx) * 0.2;
    }
  }

  function substep() {
    const h = H;
    const gdt = -GRAV * h;
    for (let n = 0; n < NN; n++) {
      const o = n * 3;
      vel[o + 1] += gdt;
      prev[o] = pos[o]; prev[o + 1] = pos[o + 1]; prev[o + 2] = pos[o + 2];
      pos[o] += vel[o] * h; pos[o + 1] += vel[o + 1] * h; pos[o + 2] += vel[o + 2] * h;
    }
    // volume preservation
    for (let t = 0; t < NT; t++) {
      const a = tet[t * 4] * 3, b = tet[t * 4 + 1] * 3, c = tet[t * 4 + 2] * 3, d = tet[t * 4 + 3] * 3;
      const e1x = pos[b] - pos[a], e1y = pos[b + 1] - pos[a + 1], e1z = pos[b + 2] - pos[a + 2];
      const e2x = pos[c] - pos[a], e2y = pos[c + 1] - pos[a + 1], e2z = pos[c + 2] - pos[a + 2];
      const e3x = pos[d] - pos[a], e3y = pos[d + 1] - pos[a + 1], e3z = pos[d + 2] - pos[a + 2];
      const g1x = (e2y * e3z - e2z * e3y) / 6, g1y = (e2z * e3x - e2x * e3z) / 6, g1z = (e2x * e3y - e2y * e3x) / 6;
      const g2x = (e3y * e1z - e3z * e1y) / 6, g2y = (e3z * e1x - e3x * e1z) / 6, g2z = (e3x * e1y - e3y * e1x) / 6;
      const g3x = (e1y * e2z - e1z * e2y) / 6, g3y = (e1z * e2x - e1x * e2z) / 6, g3z = (e1x * e2y - e1y * e2x) / 6;
      const g0x = -(g1x + g2x + g3x), g0y = -(g1y + g2y + g3y), g0z = -(g1z + g2z + g3z);
      const vol = (e1x * g1x + e1y * g1y + e1z * g1z);
      const iv = 1 / V0[t];
      const C = vol * iv - 1;
      const w0 = invM[tet[t * 4]], w1 = invM[tet[t * 4 + 1]], w2 = invM[tet[t * 4 + 2]], w3 = invM[tet[t * 4 + 3]];
      const sw =
        (w0 * (g0x * g0x + g0y * g0y + g0z * g0z) + w1 * (g1x * g1x + g1y * g1y + g1z * g1z) +
          w2 * (g2x * g2x + g2y * g2y + g2z * g2z) + w3 * (g3x * g3x + g3y * g3y + g3z * g3z)) * iv * iv;
      const s = (-C / (sw + vAlpha[t])) * iv;
      pos[a] += w0 * s * g0x; pos[a + 1] += w0 * s * g0y; pos[a + 2] += w0 * s * g0z;
      pos[b] += w1 * s * g1x; pos[b + 1] += w1 * s * g1y; pos[b + 2] += w1 * s * g1z;
      pos[c] += w2 * s * g2x; pos[c + 1] += w2 * s * g2y; pos[c + 2] += w2 * s * g2z;
      pos[d] += w3 * s * g3x; pos[d + 1] += w3 * s * g3y; pos[d + 2] += w3 * s * g3z;
    }
    // distance constraints
    for (let e = 0; e < NE; e++) {
      const ia = ea[e], ib = eb[e];
      const a = ia * 3, b = ib * 3;
      const dx = pos[a] - pos[b], dy = pos[a + 1] - pos[b + 1], dz = pos[a + 2] - pos[b + 2];
      const len = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1e-9;
      const wa = invM[ia], wb = invM[ib];
      const s = -(len - L0[e]) / (wa + wb + eAlpha[e]) / len;
      pos[a] += wa * s * dx; pos[a + 1] += wa * s * dy; pos[a + 2] += wa * s * dz;
      pos[b] -= wb * s * dx; pos[b + 1] -= wb * s * dy; pos[b + 2] -= wb * s * dz;
    }
    // grab (soft attachment of a weighted flesh point to the pointer)
    if (gActive) {
      const p = anchor();
      const dx = gTarget[0] - p[0], dy = gTarget[1] - p[1], dz = gTarget[2] - p[2];
      const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (dist > 1e-6) {
        let denom = GRAB_ALPHA;
        for (let q = 0; q < gN; q++) denom += gW[q] * gW[q] * invM[gIdx[q]];
        const k = dist / denom / dist;
        for (let q = 0; q < gN; q++) {
          const o = gIdx[q] * 3;
          const f = invM[gIdx[q]] * gW[q] * k;
          pos[o] += f * dx; pos[o + 1] += f * dy; pos[o + 2] += f * dz;
        }
      }
    }
    // hard limits: never over-stretch / collapse an edge
    for (let e = 0; e < NE; e++) {
      const ia = ea[e], ib = eb[e];
      const a = ia * 3, b = ib * 3;
      const dx = pos[a] - pos[b], dy = pos[a + 1] - pos[b + 1], dz = pos[a + 2] - pos[b + 2];
      const len = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1e-9;
      const hi = L0[e] * MAX_STRETCH, lo = L0[e] * MIN_STRETCH;
      if (len > hi || len < lo) {
        const target = len > hi ? hi : lo;
        const wa = invM[ia], wb = invM[ib];
        const s = ((target - len) / (wa + wb) / len);
        pos[a] += wa * s * dx; pos[a + 1] += wa * s * dy; pos[a + 2] += wa * s * dz;
        pos[b] -= wb * s * dx; pos[b + 1] -= wb * s * dy; pos[b + 2] -= wb * s * dz;
      }
    }
    // ground + walls with friction
    for (let n = 0; n < NN; n++) {
      const o = n * 3;
      if (pos[o + 1] < 0) {
        pos[o + 1] = 0;
        pos[o] -= (pos[o] - prev[o]) * 0.55;
        pos[o + 2] -= (pos[o + 2] - prev[o + 2]) * 0.55;
      }
      if (pos[o] > 6) pos[o] = 6; else if (pos[o] < -6) pos[o] = -6;
      if (pos[o + 2] > 4) pos[o + 2] = 4; else if (pos[o + 2] < -4) pos[o + 2] = -4;
    }
    // velocities
    const air = Math.exp(-0.3 * h);
    for (let n = 0; n < NN * 3; n++) {
      let v = ((pos[n] - prev[n]) / h) * air;
      vel[n] = v;
    }
    for (let n = 0; n < NN; n++) {
      const o = n * 3;
      const sp = Math.sqrt(vel[o] * vel[o] + vel[o + 1] * vel[o + 1] + vel[o + 2] * vel[o + 2]);
      if (sp > 22) { const f = 22 / sp; vel[o] *= f; vel[o + 1] *= f; vel[o + 2] *= f; }
    }
    // internal damping: remove a fraction of relative velocity along each edge
    for (let e = 0; e < NE; e++) {
      const ia = ea[e], ib = eb[e];
      const a = ia * 3, b = ib * 3;
      const dx = pos[b] - pos[a], dy = pos[b + 1] - pos[a + 1], dz = pos[b + 2] - pos[a + 2];
      const len = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1e-9;
      const nx = dx / len, ny = dy / len, nz = dz / len;
      const rel = (vel[b] - vel[a]) * nx + (vel[b + 1] - vel[a + 1]) * ny + (vel[b + 2] - vel[a + 2]) * nz;
      const wa = invM[ia], wb = invM[ib];
      const j = (kd * rel) / (wa + wb);
      vel[a] += wa * j * nx; vel[a + 1] += wa * j * ny; vel[a + 2] += wa * j * nz;
      vel[b] -= wb * j * nx; vel[b + 1] -= wb * j * ny; vel[b + 2] -= wb * j * nz;
    }
  }

  function step() {
    snapPrev.set(snapCur);
    for (let s = 0; s < SUB; s++) substep();
    snapCur.set(pos);
  }

  function interpolate(alpha: number) {
    for (let i = 0; i < NN * 3; i++) render[i] = snapPrev[i] + (snapCur[i] - snapPrev[i]) * alpha;
    return render;
  }

  const cnt = new Float32Array(NN);
  function updateStrain(src: ArrayLike<number>) {
    nodeStrain.fill(0); cnt.fill(0);
    for (let e = 0; e < NE; e++) {
      const a = ea[e], b = eb[e];
      const ddx = src[a * 3] - src[b * 3], ddy = src[a * 3 + 1] - src[b * 3 + 1], ddz = src[a * 3 + 2] - src[b * 3 + 2];
      const len = Math.sqrt(ddx * ddx + ddy * ddy + ddz * ddz);
      const r = len / L0[e];
      nodeStrain[a] += r; nodeStrain[b] += r; cnt[a]++; cnt[b]++;
    }
    for (let n = 0; n < NN; n++) nodeStrain[n] = Math.max(0.6, Math.min(2.4, nodeStrain[n] / cnt[n]));
  }

  function stats() {
    let maxStretch = 0, minStretch = 9, ke = 0, minY = 1e9, maxY = -1e9, bad = 0;
    for (let e = 0; e < NE; e++) {
      const a = ea[e] * 3, b = eb[e] * 3;
      const r = Math.hypot(pos[a] - pos[b], pos[a + 1] - pos[b + 1], pos[a + 2] - pos[b + 2]) / L0[e];
      if (r > maxStretch) maxStretch = r;
      if (r < minStretch) minStretch = r;
    }
    for (let n = 0; n < NN; n++) {
      const o = n * 3;
      ke += 0.5 * (vel[o] ** 2 + vel[o + 1] ** 2 + vel[o + 2] ** 2) / invM[n];
      minY = Math.min(minY, pos[o + 1]); maxY = Math.max(maxY, pos[o + 1]);
      if (!Number.isFinite(pos[o]) || !Number.isFinite(pos[o + 1])) bad++;
    }
    let vol = 0;
    for (let t = 0; t < NT; t++) {
      const a = tet[t * 4] * 3, b = tet[t * 4 + 1] * 3, c = tet[t * 4 + 2] * 3, d = tet[t * 4 + 3] * 3;
      const e1 = [pos[b] - pos[a], pos[b + 1] - pos[a + 1], pos[b + 2] - pos[a + 2]];
      const e2 = [pos[c] - pos[a], pos[c + 1] - pos[a + 1], pos[c + 2] - pos[a + 2]];
      const e3 = [pos[d] - pos[a], pos[d + 1] - pos[a + 1], pos[d + 2] - pos[a + 2]];
      vol += dot(e1, cross(e2, e3)) / 6;
    }
    let vol0 = 0;
    for (let t = 0; t < NT; t++) vol0 += V0[t];
    return { maxStretch, minStretch, ke, minY, maxY, bad, volRatio: vol / vol0 };
  }

  reset();
  return { rest, pos, vel, nodeStrain, axisEdges, step, interpolate, updateStrain, reset, nudge, setFirmness, setDamping, startGrab, moveGrab, endGrab, stats, isGrabbing: () => gActive, NT, NE };
}

export const SHADOW_NODES: number[] = (() => {
  const out: number[] = [];
  for (const k of [0, NZ]) for (let j = 0; j <= NA; j += 2) for (const i of [0, 2, 4, 6, 8, 9]) out.push(nid(i, j, k));
  return out;
})();
