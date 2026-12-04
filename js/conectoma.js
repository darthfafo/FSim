/*
 * FSim · Conectoma — el cerebro entero de la mosca de la fruta (FlyWire 783)
 * como red de neuronas integradoras con fuga (LIF), en WebGPU.
 *
 * Modelo: Shiu et al. 2024 (Nature 634:210). Por neurona:
 *   dv/dt = (v0 − v + g) / τm,   dg/dt = −g / τ   (τm = 20 ms, τ = 5 ms)
 * espiga si v > −45 mV → v = g = 0 relativo al reposo (−52 mV), 2,2 ms refractaria.
 * Cada espiga suma w · 0,275 mV a g de cada destino 1,8 ms después
 * (w = número de sinapsis con signo). El estímulo son espigas de Poisson
 * que suben v 68,75 mV (optogenética del paper).
 *
 * Cada paso de 0,1 ms son tres despachos en la GPU:
 *   update    — integra cada neurona, umbral, entradas que llegan, reinicio;
 *               las que disparan se apuntan en una lista.
 *   prep      — pasa la cuenta de espigas a los argumentos del despacho indirecto.
 *   propagate — un grupo de trabajo por espiga recorre sus conexiones (CSR)
 *               y suma el peso con atomicAdd en un anillo de 18 pasos (el retardo).
 * Los pesos son enteros, así la suma atómica es exacta.
 */
(function () {
  'use strict';

  const $ = id => document.getElementById(id);
  const DT = 0.1;          // ms
  const DELAY = 18;        // pasos de retardo sináptico (1,8 ms)
  const NRFC = 22;         // pasos refractarios (2,2 ms)
  const WSYN = 0.275;      // mV por sinapsis
  const WPOI = WSYN * 250; // salto de una espiga de Poisson
  const TM = 20, TAU = 5;
  const ACT_TAU = 25;      // ms: cuánto dura el brillo de una espiga
  const SPEEDS = [0.1, 0.2, 0.5, 1, 2, 3, 5, 8, 12, 20, 30, 50]; // ms simulados por cuadro
  const DATA = 'datos/';

  const SC_LABEL = {
    ascending: 'Ascendentes', central: 'Centrales', descending: 'Descendentes', desconocida: 'Sin clase',
    endocrine: 'Endocrinas', motor: 'Motoras', optic: 'Lóbulo óptico', sensory: 'Sensoriales',
    sensory_ascending: 'Sensoriales ascendentes', visual_centrifugal: 'Visuales centrífugas',
    visual_projection: 'Proyección visual',
  };
  const SC_COLOR = {
    ascending: [1.0, 0.6, 0.25], central: [0.45, 0.95, 0.72], descending: [1.0, 0.33, 0.33],
    desconocida: [0.5, 0.5, 0.55], endocrine: [1.0, 0.86, 0.3], motor: [1.0, 0.35, 0.85],
    optic: [0.32, 0.55, 1.0], sensory: [1.0, 0.95, 0.55], sensory_ascending: [1.0, 0.75, 0.45],
    visual_centrifugal: [0.72, 0.5, 1.0], visual_projection: [0.55, 0.42, 1.0],
  };
  const NT_LABEL = {
    acetylcholine: 'Acetilcolina (excita)', gaba: 'GABA (inhibe)', glutamate: 'Glutamato (inhibe)',
    dopamine: 'Dopamina', serotonin: 'Serotonina', octopamine: 'Octopamina', desconocido: 'Desconocido',
  };
  const NT_COLOR = {
    acetylcholine: [0.42, 0.95, 0.6], gaba: [1.0, 0.35, 0.35], glutamate: [0.95, 0.5, 0.95],
    dopamine: [1.0, 0.8, 0.3], serotonin: [0.6, 0.55, 1.0], octopamine: [0.3, 0.8, 1.0], desconocido: [0.5, 0.5, 0.55],
  };

  // ── Carga de datos ─────────────────────────────────────────────────────────
  async function fetchBytes(url, onProgress) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`No se pudo cargar ${url} (${res.status})`);
    const total = +res.headers.get('content-length') || 0;
    const reader = res.body.getReader();
    const chunks = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.length;
      onProgress && onProgress(got, total);
    }
    let buf = new Uint8Array(got);
    let o = 0;
    for (const c of chunks) { buf.set(c, o); o += c.length; }
    // Si el servidor no lo descomprimió (Content-Encoding), lo hacemos aquí.
    if (buf[0] === 0x1f && buf[1] === 0x8b) {
      const stream = new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'));
      buf = new Uint8Array(await new Response(stream).arrayBuffer());
    }
    return buf;
  }

  function magic(u8, s) {
    for (let i = 0; i < 4; i++) if (u8[i] !== s.charCodeAt(i)) throw new Error('Formato de datos desconocido');
  }

  function parseNeurons(u8) {
    magic(u8, 'FLYN');
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    const n = dv.getUint32(8, true);
    const pos = new Float32Array(n * 4);
    const info = new Uint32Array(n);
    const sc = new Uint8Array(n), nt = new Uint8Array(n), side = new Uint8Array(n), ct = new Uint16Array(n);
    let o = 12;
    for (let i = 0; i < n; i++, o += 12) {
      pos[i * 4] = dv.getInt16(o, true) * 0.1;
      pos[i * 4 + 1] = dv.getInt16(o + 2, true) * 0.1;
      pos[i * 4 + 2] = dv.getInt16(o + 4, true) * 0.1;
      sc[i] = u8[o + 6]; nt[i] = u8[o + 7]; side[i] = u8[o + 8];
      ct[i] = dv.getUint16(o + 10, true);
      info[i] = sc[i] | (nt[i] << 8);
    }
    const roots = new BigUint64Array(u8.slice(o, o + n * 8).buffer);
    return { n, pos, info, sc, nt, side, ct, roots };
  }

  function parseSynapses(u8, n) {
    magic(u8, 'FLYS');
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    const nn = dv.getUint32(8, true), e = dv.getUint32(12, true);
    const vbLen = dv.getUint32(16, true), escN = dv.getUint32(20, true);
    if (nn !== n) throw new Error('Neuronas y sinapsis no coinciden');
    let o = 24;
    const offs = new Uint32Array(u8.slice(o, o + (n + 1) * 4).buffer); o += (n + 1) * 4;
    const vb = o; o += vbLen;
    const w8 = new Int8Array(u8.buffer, u8.byteOffset + o, e); o += e;
    const escOff = o;
    const edges = new Uint32Array(e);
    let p = vb, k = 0, esc = 0;
    for (let i = 0; i < n; i++) {
      let post = 0;
      const end = offs[i + 1];
      for (; k < end; k++) {
        let b = u8[p++], d = b & 0x7f;
        if (b & 0x80) { b = u8[p++]; d |= (b & 0x7f) << 7; if (b & 0x80) { d |= u8[p++] << 14; } }
        post += d;
        let w = w8[k];
        if (w === -128) { w = dv.getInt16(escOff + 2 * esc++, true); }
        edges[k] = (post | ((w + 8192) << 18)) >>> 0;
      }
    }
    if (esc !== escN) throw new Error('Pesos de escape inconsistentes');
    return { e, offs, edges };
  }

  // ── Matrices (columnas, como WGSL) ─────────────────────────────────────────
  function mul(a, b) {
    const r = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let rr = 0; rr < 4; rr++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + rr] * b[c * 4 + k];
      r[c * 4 + rr] = s;
    }
    return r;
  }
  function perspective(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2);
    const r = new Float32Array(16);
    r[0] = f / aspect; r[5] = f; r[10] = far / (near - far); r[11] = -1; r[14] = near * far / (near - far);
    return r;
  }
  // Vista orbital: el cerebro gira alrededor de su centro (FlyWire: x lateral, y hacia abajo, z hacia atrás).
  function viewMatrix(cam) {
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw), cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const F = new Float32Array([1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1]);  // y hacia arriba
    const Ry = new Float32Array([cy, 0, -sy, 0, 0, 1, 0, 0, sy, 0, cy, 0, 0, 0, 0, 1]);
    const Rx = new Float32Array([1, 0, 0, 0, 0, cp, sp, 0, 0, -sp, cp, 0, 0, 0, 0, 1]);
    const T = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, cam.panX, cam.panY, -cam.dist, 1]);
    return mul(T, mul(Rx, mul(Ry, F)));
  }

  // ── Shaders ────────────────────────────────────────────────────────────────
  const SIM_WGSL = /* wgsl */`
struct Neu { v: f32, g: f32, act: f32, rfc: i32 };
struct Ctl { step: u32, count: atomic<u32>, spikeN: u32, total: u32 };
struct Params {
  n: u32, nrfc: i32, seed: u32, pStim: f32,
  wsyn: f32, wpoi: f32, em: f32, eg: f32,
  A: f32, actDecay: f32, _a: f32, _b: f32,
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> neu: array<Neu>;
@group(0) @binding(2) var<storage, read> flags: array<u32>;
@group(0) @binding(3) var<storage, read_write> ring: array<atomic<i32>>;
@group(0) @binding(4) var<storage, read_write> ctl: Ctl;
@group(0) @binding(5) var<storage, read_write> list: array<u32>;
@group(0) @binding(6) var<storage, read_write> counts: array<u32>;
@group(0) @binding(7) var<storage, read> offs: array<u32>;
@group(0) @binding(8) var<storage, read> edges: array<u32>;
@group(1) @binding(0) var<storage, read_write> args: array<u32>;

const V0: f32 = -52.0;
const VTH: f32 = -45.0;
const D: u32 = ${DELAY}u;

fn hash(x0: u32) -> u32 {
  var x = x0 * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  return (x >> 22u) ^ x;
}

@compute @workgroup_size(256)
fn update(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= P.n) { return; }
  let s = ctl.step;
  var st = neu[i];
  let f = flags[i];
  let awake = st.rfc <= 0;
  if (awake) {
    let gv = P.A * st.g;
    st.v = V0 + (st.v - V0 - gv) * P.em + gv * P.eg;
    st.g = st.g * P.eg;
  }
  let spk = awake && st.v > VTH && (f & 2u) == 0u;
  st.rfc = max(st.rfc - 1, -1);
  let inc = atomicExchange(&ring[(s % D) * P.n + i], 0);
  st.g = st.g + f32(inc) * P.wsyn;
  if ((f & 1u) != 0u) {
    let r = f32(hash(i ^ hash(s ^ P.seed)) >> 8u) * (1.0 / 16777216.0);
    if (r < P.pStim) { st.v = st.v + P.wpoi; }
  }
  st.act = st.act * P.actDecay;
  if (spk) {
    st.v = V0;
    st.g = 0.0;
    st.rfc = select(P.nrfc, 0, (f & 1u) != 0u);
    st.act = min(st.act + 1.0, 3.0);
    let k = atomicAdd(&ctl.count, 1u);
    list[k] = i;
    counts[i] = counts[i] + 1u;
  }
  neu[i] = st;
}

@compute @workgroup_size(1)
fn prep() {
  let c = atomicLoad(&ctl.count);
  atomicStore(&ctl.count, 0u);
  ctl.spikeN = c;
  ctl.total = ctl.total + c;
  ctl.step = ctl.step + 1u;
  args[0] = min(c, 65535u);
  args[1] = max(1u, (c + 65534u) / 65535u);
  args[2] = 1u;
}

@compute @workgroup_size(64)
fn propagate(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32) {
  let k = wid.x + wid.y * 65535u;
  if (k >= ctl.spikeN) { return; }
  let i = list[k];
  let base = ((ctl.step - 1u) % D) * P.n;
  let e1 = offs[i + 1u];
  for (var e = offs[i] + lid; e < e1; e = e + 64u) {
    let p = edges[e];
    atomicAdd(&ring[base + (p & 0x3FFFFu)], i32(p >> 18u) - 8192);
  }
}
`;

  const DRAW_WGSL = /* wgsl */`
struct Neu { v: f32, g: f32, act: f32, rfc: i32 };
struct Cam {
  vp: mat4x4f,
  viewport: vec2f, pointPx: f32, base: f32,
  mode: u32, sel: u32, _a: u32, _b: u32,
  palette: array<vec4f, 16>,
};
@group(0) @binding(0) var<uniform> C: Cam;
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read> info: array<u32>;
@group(0) @binding(3) var<storage, read> neu: array<Neu>;
@group(0) @binding(4) var<storage, read> flags: array<u32>;

struct VOut { @builtin(position) p: vec4f, @location(0) uv: vec2f, @location(1) col: vec3f };

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var o: VOut;
  let q = array<vec2f, 4>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(1.0, 1.0));
  let corner = q[vi];
  var clip = C.vp * vec4f(pos[ii].xyz, 1.0);
  let a = min(neu[ii].act, 2.0);
  let f = flags[ii];
  var size = C.pointPx * (1.0 + 1.4 * a);
  let cls = select(info[ii] & 0xFFu, (info[ii] >> 8u) & 0xFFu, C.mode == 1u);
  var col = C.palette[cls].rgb * (C.base + 1.6 * a);
  if ((f & 1u) != 0u) { col = mix(col, vec3f(1.0, 1.0, 1.0) * (0.3 + a), 0.6); size = size * 1.6; }
  if ((f & 2u) != 0u) { col = vec3f(0.35, 0.35, 0.4); size = size * 1.6; }
  if (ii == C.sel) { col = vec3f(1.0, 1.0, 1.0); size = max(size, 9.0); }
  if (clip.w <= 0.0) { size = 0.0; }
  clip = vec4f(clip.xy + corner * size / C.viewport * clip.w, clip.zw);
  o.p = clip;
  o.uv = corner;
  o.col = col;
  return o;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4f {
  let d2 = dot(i.uv, i.uv);
  if (d2 > 1.0) { discard; }
  let k = exp(-d2 * 3.5);
  return vec4f(i.col * k, 1.0);
}
`;

  // ── Motor ──────────────────────────────────────────────────────────────────
  class Brain {
    constructor(device, neurons, syn, meta) {
      this.device = device;
      this.N = neurons;
      this.meta = meta;
      this.n = neurons.n;
      this.flags = new Uint32Array(this.n);
      this.rateHz = 150;
      this.seed = 1;
      const n = this.n;
      const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
      const mk = (size, usage, label) => device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage, label });
      const upload = (arr, usage, label) => {
        const b = mk(arr.byteLength, usage | CD, label);
        device.queue.writeBuffer(b, 0, arr);
        return b;
      };
      this.params = mk(48, GPUBufferUsage.UNIFORM | CD, 'params');
      this.neu = mk(n * 16, S | CD, 'neu');
      this.flagsBuf = mk(n * 4, S | CD, 'flags');
      this.ring = mk(DELAY * n * 4, S | CD, 'ring');
      this.ctl = mk(16, S | CD | CS, 'ctl');
      this.list = mk(n * 4, S, 'list');
      this.counts = mk(n * 4, S | CD | CS, 'counts');
      this.offs = upload(syn.offs, S, 'offs');
      this.edges = upload(syn.edges, S, 'edges');
      this.args = mk(12, S | GPUBufferUsage.INDIRECT | CD, 'args');
      this.pos = upload(neurons.pos, S, 'pos');
      this.info = upload(neurons.info, S, 'info');

      const st = s => device.createShaderModule({ code: s });
      const simMod = st(SIM_WGSL);
      const vis = GPUShaderStage.COMPUTE;
      const bgl0 = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: vis, buffer: { type: 'uniform' } },
          { binding: 1, visibility: vis, buffer: { type: 'storage' } },
          { binding: 2, visibility: vis, buffer: { type: 'read-only-storage' } },
          { binding: 3, visibility: vis, buffer: { type: 'storage' } },
          { binding: 4, visibility: vis, buffer: { type: 'storage' } },
          { binding: 5, visibility: vis, buffer: { type: 'storage' } },
          { binding: 6, visibility: vis, buffer: { type: 'storage' } },
          { binding: 7, visibility: vis, buffer: { type: 'read-only-storage' } },
          { binding: 8, visibility: vis, buffer: { type: 'read-only-storage' } },
        ],
      });
      const bgl1 = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: vis, buffer: { type: 'storage' } }] });
      const lay0 = device.createPipelineLayout({ bindGroupLayouts: [bgl0] });
      const lay01 = device.createPipelineLayout({ bindGroupLayouts: [bgl0, bgl1] });
      const pipe = (layout, entryPoint) => device.createComputePipeline({ layout, compute: { module: simMod, entryPoint } });
      this.pUpdate = pipe(lay0, 'update');
      this.pPrep = pipe(lay01, 'prep');
      this.pProp = pipe(lay0, 'propagate');
      const bufs = [this.params, this.neu, this.flagsBuf, this.ring, this.ctl, this.list, this.counts, this.offs, this.edges];
      this.bg0 = device.createBindGroup({ layout: bgl0, entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })) });
      this.bg1 = device.createBindGroup({ layout: bgl1, entries: [{ binding: 0, resource: { buffer: this.args } }] });

      this.ctlRead = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | CD });
      this.countsRead = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.MAP_READ | CD });
      this.reading = false;
      this.step = 0;
      this.total = 0;
      this.writeParams();
      this.reset();
    }

    writeParams() {
      const b = new ArrayBuffer(48), u = new Uint32Array(b), i = new Int32Array(b), f = new Float32Array(b);
      u[0] = this.n; i[1] = NRFC; u[2] = this.seed >>> 0; f[3] = this.rateHz * DT * 1e-3;
      f[4] = WSYN; f[5] = WPOI; f[6] = Math.exp(-DT / TM); f[7] = Math.exp(-DT / TAU);
      f[8] = TAU / (TAU - TM); f[9] = Math.exp(-DT / ACT_TAU);
      this.device.queue.writeBuffer(this.params, 0, b);
    }

    setRate(hz) { this.rateHz = hz; this.writeParams(); }

    writeFlags() { this.device.queue.writeBuffer(this.flagsBuf, 0, this.flags); }

    reset() {
      const n = this.n;
      const init = new Float32Array(n * 4);
      for (let k = 0; k < n; k++) init[k * 4] = -52;
      const q = this.device.queue;
      q.writeBuffer(this.neu, 0, init);
      const enc = this.device.createCommandEncoder();
      enc.clearBuffer(this.ring);
      enc.clearBuffer(this.counts);
      enc.clearBuffer(this.ctl);
      q.submit([enc.finish()]);
      this.seed = (this.seed * 1664525 + 1013904223) >>> 0;
      this.writeParams();
      this.step = 0;
      this.total = 0;
      this.snaps = [];
    }

    // Avanza `steps` pasos de 0,1 ms en un solo envío.
    encodeSteps(enc, steps) {
      const pass = enc.beginComputePass();
      pass.setBindGroup(0, this.bg0);
      pass.setBindGroup(1, this.bg1);
      const wg = Math.ceil(this.n / 256);
      for (let s = 0; s < steps; s++) {
        pass.setPipeline(this.pUpdate); pass.dispatchWorkgroups(wg);
        pass.setPipeline(this.pPrep); pass.dispatchWorkgroups(1);
        pass.setPipeline(this.pProp); pass.dispatchWorkgroupsIndirect(this.args, 0);
      }
      pass.end();
    }

    run(steps) {
      const enc = this.device.createCommandEncoder();
      this.encodeSteps(enc, steps);
      this.device.queue.submit([enc.finish()]);
    }

    // Lee el contador de pasos, de espigas y (opcional) las espigas por neurona.
    async read(withCounts) {
      if (this.reading) return null;
      this.reading = true;
      try {
        const enc = this.device.createCommandEncoder();
        enc.copyBufferToBuffer(this.ctl, 0, this.ctlRead, 0, 16);
        if (withCounts) enc.copyBufferToBuffer(this.counts, 0, this.countsRead, 0, this.n * 4);
        this.device.queue.submit([enc.finish()]);
        await this.ctlRead.mapAsync(GPUMapMode.READ);
        const c = new Uint32Array(this.ctlRead.getMappedRange().slice(0));
        this.ctlRead.unmap();
        let counts = null;
        if (withCounts) {
          await this.countsRead.mapAsync(GPUMapMode.READ);
          counts = new Uint32Array(this.countsRead.getMappedRange().slice(0));
          this.countsRead.unmap();
        }
        this.step = c[0];
        this.total = c[3];
        return { step: c[0], total: c[3], counts };
      } finally {
        this.reading = false;
      }
    }
  }

  // ── Dibujo ─────────────────────────────────────────────────────────────────
  class View {
    constructor(device, canvas, brain) {
      this.device = device;
      this.canvas = canvas;
      this.brain = brain;
      this.ctx = canvas.getContext('webgpu');
      this.format = navigator.gpu.getPreferredCanvasFormat();
      this.ctx.configure({ device, format: this.format, alphaMode: 'opaque' });
      this.cam = { yaw: 0, pitch: 0, dist: 1250, panX: 0, panY: 0 };
      this.mode = 0;
      this.dim = true;
      this.sel = 0xFFFFFFFF;
      this.ubo = device.createBuffer({ size: 64 + 32 + 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const mod = device.createShaderModule({ code: DRAW_WGSL });
      this.pipe = device.createRenderPipeline({
        layout: 'auto',
        vertex: { module: mod, entryPoint: 'vs' },
        fragment: {
          module: mod, entryPoint: 'fs',
          targets: [{ format: this.format, blend: { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } } }],
        },
        primitive: { topology: 'triangle-strip' },
      });
      this.bg = device.createBindGroup({
        layout: this.pipe.getBindGroupLayout(0),
        entries: [this.ubo, brain.pos, brain.info, brain.neu, brain.flagsBuf].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      this.setPalette(0);
    }

    setPalette(mode) {
      this.mode = mode;
      const names = mode === 0 ? this.brain.meta.superClasses : this.brain.meta.neurotransmitters;
      const colors = mode === 0 ? SC_COLOR : NT_COLOR;
      this.palette = new Float32Array(64);
      names.forEach((nm, k) => { const c = colors[nm] || [0.6, 0.6, 0.6]; this.palette.set([c[0], c[1], c[2], 1], k * 4); });
    }

    resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.round(this.canvas.clientWidth * dpr));
      const h = Math.max(1, Math.round(this.canvas.clientHeight * dpr));
      if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
      this.dpr = dpr;
    }

    vp() {
      const aspect = this.canvas.width / this.canvas.height;
      return mul(perspective(0.75, aspect, 10, 6000), viewMatrix(this.cam));
    }

    draw() {
      this.resize();
      const vp = this.vp();
      const b = new ArrayBuffer(64 + 32 + 256);
      const f = new Float32Array(b), u = new Uint32Array(b);
      f.set(vp, 0);
      f[16] = this.canvas.width; f[17] = this.canvas.height;
      // El tamaño del punto crece al acercarse.
      f[18] = Math.max(1.5, Math.min(6, 2.0 * 1250 / this.cam.dist * Math.min(1, this.canvas.clientWidth / 900))) * this.dpr;
      f[19] = this.dim ? 0.13 : 0.4;
      u[20] = this.mode; u[21] = this.sel;
      f.set(this.palette, 24);
      this.device.queue.writeBuffer(this.ubo, 0, b);
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginRenderPass({
        colorAttachments: [{ view: this.ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      });
      pass.setPipeline(this.pipe);
      pass.setBindGroup(0, this.bg);
      pass.draw(4, this.brain.n);
      pass.end();
      this.device.queue.submit([enc.finish()]);
    }

    // Neurona más cercana al punto (en píxeles CSS) o -1.
    pick(cx, cy) {
      const vp = this.vp();
      const W = this.canvas.width, H = this.canvas.height;
      const px = cx * this.dpr, py = cy * this.dpr;
      const pos = this.brain.N.pos;
      const R = 10 * this.dpr;
      let best = -1, bestD = R * R, bestZ = Infinity;
      for (let i = 0; i < this.brain.n; i++) {
        const x = pos[i * 4], y = pos[i * 4 + 1], z = pos[i * 4 + 2];
        const w = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
        if (w <= 0) continue;
        const sx = ((vp[0] * x + vp[4] * y + vp[8] * z + vp[12]) / w * 0.5 + 0.5) * W;
        const sy = (0.5 - (vp[1] * x + vp[5] * y + vp[9] * z + vp[13]) / w * 0.5) * H;
        const d = (sx - px) ** 2 + (sy - py) ** 2;
        if (d < bestD || (d < R * R && Math.abs(d - bestD) < 4 && w < bestZ)) { best = i; bestD = d; bestZ = w; }
      }
      return best;
    }
  }

  // ── Interfaz ───────────────────────────────────────────────────────────────
  function fmtInt(x) { return Math.round(x).toLocaleString('es'); }
  function css(c) { return `rgb(${(c[0] * 255) | 0},${(c[1] * 255) | 0},${(c[2] * 255) | 0})`; }

  async function main() {
    const loadText = $('loadText'), loadBar = $('loadBar');
    if (!navigator.gpu) {
      loadText.textContent = 'Este modo necesita WebGPU (Chrome, Edge o Safari 18+).';
      return;
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) { loadText.textContent = 'No hay un adaptador WebGPU disponible.'; return; }
    const device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 256 * 1024 * 1024),
        maxBufferSize: Math.min(adapter.limits.maxBufferSize, 256 * 1024 * 1024),
        maxStorageBuffersPerShaderStage: Math.min(adapter.limits.maxStorageBuffersPerShaderStage, 10),
      },
    });
    device.lost.then(info => { loadText.textContent = 'Se perdió la GPU: ' + info.message; $('loading').hidden = false; });

    const meta = await (await fetch(DATA + 'neuronas.json')).json();
    loadText.textContent = 'Cargando neuronas…';
    const neurons = parseNeurons(await fetchBytes(DATA + 'neuronas.bin.gz'));
    const synBytes = await fetchBytes(DATA + 'sinapsis.bin.gz', (got, total) => {
      loadText.textContent = `Cargando 15 millones de conexiones… ${(got / 1e6).toFixed(1)} MB`;
      if (total) loadBar.style.width = `${Math.min(100, (100 * got) / total).toFixed(1)}%`;
    });
    loadText.textContent = 'Descomprimiendo las conexiones…';
    await new Promise(r => setTimeout(r, 0));
    const syn = parseSynapses(synBytes, neurons.n);
    loadText.textContent = 'Subiendo a la GPU…';
    await new Promise(r => setTimeout(r, 0));

    const brain = new Brain(device, neurons, syn, meta);
    const view = new View(device, $('brain'), brain);
    $('loading').hidden = true;

    const scName = i => meta.superClasses[neurons.sc[i]];
    const ntName = i => meta.neurotransmitters[neurons.nt[i]];
    const typeName = i => meta.cellTypes[neurons.ct[i]] || SC_LABEL[scName(i)] || 'sin tipo';
    const colorOf = i => (view.mode === 0 ? SC_COLOR[scName(i)] : NT_COLOR[ntName(i)]) || [0.6, 0.6, 0.6];
    const landmarkOf = new Map((meta.landmarks || []).filter(l => l.idx >= 0).map(l => [l.idx, l]));
    const nameOf = i => (landmarkOf.has(i) ? `${landmarkOf.get(i).label} · ${typeName(i)}` : typeName(i));

    const ui = {
      running: true, stepOnce: 0, speed: 5, spin: false, group: meta.groups[0].id,
      stimOn: false, rates: null, ratesWindow: 0, measuring: false,
    };

    // ── Estímulo ──
    const groupSel = $('group');
    for (const g of meta.groups) {
      const o = document.createElement('option');
      o.value = g.id; o.textContent = `${g.label} · ${g.idx.length}`;
      groupSel.append(o);
    }
    const currentGroup = () => meta.groups.find(g => g.id === groupSel.value);
    const manual = { stim: new Set(), silence: new Set() };
    function applyFlags() {
      brain.flags.fill(0);
      if (ui.stimOn) for (const i of currentGroup().idx) brain.flags[i] |= 1;
      for (const i of manual.stim) brain.flags[i] |= 1;
      for (const i of manual.silence) brain.flags[i] = (brain.flags[i] & ~1) | 2;
      brain.writeFlags();
      const nStim = brain.flags.reduce((s, f) => s + (f & 1), 0);
      const nSil = manual.silence.size;
      $('btnStim').setAttribute('aria-pressed', String(ui.stimOn));
      $('btnStim').textContent = ui.stimOn ? 'Dejar de estimular' : 'Estimular';
      $('stimState').textContent = nStim || nSil
        ? `${nStim ? `${fmtInt(nStim)} neuronas estimuladas a ${brain.rateHz} Hz` : 'Sin estímulo'}${nSil ? ` · ${nSil} silenciadas` : ''}.`
        : 'Sin estímulo: el cerebro está en reposo (en este modelo no hay actividad espontánea).';
      renderSel();
    }
    groupSel.onchange = () => { $('groupHint').textContent = currentGroup().desc; applyFlags(); };
    $('groupHint').textContent = currentGroup().desc;
    $('btnStim').onclick = () => { ui.stimOn = !ui.stimOn; applyFlags(); };
    $('btnClear').onclick = () => { ui.stimOn = false; manual.stim.clear(); manual.silence.clear(); applyFlags(); };
    const rate = $('rate');
    const setRate = () => { $('rateOut').textContent = `${rate.value} Hz`; brain.setRate(+rate.value); applyFlags(); };
    rate.oninput = setRate;

    // ── Simulación ──
    const speed = $('speed');
    const setSpeed = () => { ui.speed = SPEEDS[+speed.value - 1]; $('speedOut').textContent = `${String(ui.speed).replace('.', ',')} ms`; };
    speed.oninput = setSpeed;
    $('btnPlay').onclick = () => { ui.running = !ui.running; $('btnPlay').textContent = ui.running ? 'Pausa' : 'Seguir'; };
    $('btnStep').onclick = () => { ui.stepOnce += 10; };
    $('btnReset').onclick = () => { brain.reset(); ui.rates = null; renderTop(); };

    // ── Vista ──
    function renderLegend() {
      const names = view.mode === 0 ? meta.superClasses : meta.neurotransmitters;
      const counts = new Array(names.length).fill(0);
      const arr = view.mode === 0 ? neurons.sc : neurons.nt;
      for (let i = 0; i < arr.length; i++) counts[arr[i]]++;
      const lab = view.mode === 0 ? SC_LABEL : NT_LABEL, col = view.mode === 0 ? SC_COLOR : NT_COLOR;
      $('legend').innerHTML = names.map((nm, k) => ({ nm, k, c: counts[k] })).filter(x => x.c).sort((a, b) => b.c - a.c)
        .map(x => `<li><i style="background:${css(col[x.nm] || [0.6, 0.6, 0.6])}"></i><span>${lab[x.nm] || x.nm}</span><span class="n">${fmtInt(x.c)}</span></li>`).join('');
    }
    document.querySelectorAll('#colorMode input').forEach(r => { r.onchange = () => { view.setPalette(+r.value); renderLegend(); renderTop(); }; });
    $('dim').onchange = e => { view.dim = e.target.checked; };
    $('spin').onchange = e => { ui.spin = e.target.checked; };

    // ── Cámara y selección ──
    const canvas = $('brain');
    let drag = null;
    // Con el dedo: uno gira, dos pellizcan (zoom) y arrastran (mover).
    const touches = new Map();
    let pinch = null;
    const pinchInfo = () => {
      const [a, b] = [...touches.values()];
      return { d: Math.hypot(a.x - b.x, a.y - b.y), mx: (a.x + b.x) / 2, my: (a.y + b.y) / 2 };
    };
    const endTouch = e => { touches.delete(e.pointerId); if (touches.size < 2) pinch = null; };
    canvas.addEventListener('pointerdown', e => {
      if (e.pointerType === 'touch') {
        touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
        if (touches.size >= 2) { pinch = pinchInfo(); drag = null; return; }
      }
      drag = { x: e.clientX, y: e.clientY, moved: 0, pan: e.button === 2 || e.shiftKey };
      try { canvas.setPointerCapture(e.pointerId); } catch (err) { /* puntero ya liberado */ }
      canvas.classList.add('dragging');
    });
    canvas.addEventListener('pointercancel', e => { endTouch(e); drag = null; canvas.classList.remove('dragging'); });
    canvas.addEventListener('pointermove', e => {
      if (touches.has(e.pointerId)) touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pinch && touches.size >= 2) {
        const now = pinchInfo();
        if (pinch.d > 10 && now.d > 10) view.cam.dist = Math.max(80, Math.min(4000, view.cam.dist * pinch.d / now.d));
        const k = view.cam.dist / 900;
        view.cam.panX += (now.mx - pinch.mx) * k; view.cam.panY -= (now.my - pinch.my) * k;
        pinch = now;
        return;
      }
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.x = e.clientX; drag.y = e.clientY; drag.moved += Math.abs(dx) + Math.abs(dy);
      if (drag.pan) { const k = view.cam.dist / 900; view.cam.panX += dx * k; view.cam.panY -= dy * k; }
      else { view.cam.yaw += dx * 0.006; view.cam.pitch = Math.max(-1.5, Math.min(1.5, view.cam.pitch + dy * 0.006)); }
    });
    canvas.addEventListener('pointerup', e => {
      const wasPinch = touches.size >= 2 || pinch;
      endTouch(e);
      canvas.classList.remove('dragging');
      if (wasPinch) { drag = null; return; }
      if (drag && drag.moved < 5) {
        const r = canvas.getBoundingClientRect();
        const i = view.pick(e.clientX - r.left, e.clientY - r.top);
        select(i);
      }
      drag = null;
    });
    canvas.addEventListener('contextmenu', e => e.preventDefault());
    canvas.addEventListener('wheel', e => { e.preventDefault(); view.cam.dist = Math.max(80, Math.min(4000, view.cam.dist * Math.exp(e.deltaY * 0.0012))); }, { passive: false });
    // Distancia para que el cerebro entero (≈ 820 × 400 µm) quepa en el lienzo.
    const fitDist = () => 1250 * Math.max(1, 1.35 / Math.max(0.3, canvas.clientWidth / Math.max(1, canvas.clientHeight)));
    const home = () => Object.assign(view.cam, { yaw: 0, pitch: 0, dist: fitDist(), panX: 0, panY: 0 });
    canvas.addEventListener('dblclick', home);
    // Botones de cámara (en el celular no hay rueda ni doble clic fiable).
    const vc = document.getElementById('viewCtl');
    if (vc) vc.addEventListener('click', e => {
      const b = e.target.closest('[data-v]');
      if (!b) return;
      if (b.dataset.v === 'home') home();
      else view.cam.dist = Math.max(80, Math.min(4000, view.cam.dist * (b.dataset.v === 'in' ? 1 / 1.5 : 1.5)));
    });
    home();

    let sel = -1;
    function select(i) {
      sel = i;
      view.sel = i < 0 ? 0xFFFFFFFF : i;
      renderSel();
      renderTop();
    }
    function renderSel() {
      $('selBox').hidden = sel < 0;
      if (sel < 0) return;
      const i = sel, root = neurons.roots[i].toString();
      const hz = ui.rates ? ui.rates[i] : 0;
      const lm = landmarkOf.get(i);
      $('selInfo').innerHTML = [
        ['Tipo', `${typeName(i)}${lm ? ` · <b>${lm.label}</b>` : ''}`],
        ['Clase', SC_LABEL[scName(i)] || scName(i)],
        ['Neurotransmisor', NT_LABEL[ntName(i)] || ntName(i)],
        ['Lado', { left: 'izquierdo', right: 'derecho', center: 'centro' }[meta.sides[neurons.side[i]]] || '—'],
        ['Salidas', `${fmtInt(syn.offs[i + 1] - syn.offs[i])} neuronas`],
        ['Actividad', `${hz.toFixed(1).replace('.', ',')} Hz`],
        ['FlyWire', `<a href="https://codex.flywire.ai/app/cell_details?data_version=783&root_id=${root}" target="_blank" rel="noopener">${root}</a>`],
      ].map(([k, v]) => `<span class="k">${k}</span><span class="v">${v}</span>`).join('') + (lm ? `<span class="k"></span><span class="v muted">${lm.desc}</span>` : '');
      $('btnSelStim').setAttribute('aria-pressed', String(manual.stim.has(i)));
      $('btnSelSilence').setAttribute('aria-pressed', String(manual.silence.has(i)));
    }
    const toggleSet = (set, i) => { set.has(i) ? set.delete(i) : set.add(i); };
    $('btnSelStim').onclick = () => { if (sel >= 0) { manual.silence.delete(sel); toggleSet(manual.stim, sel); applyFlags(); } };
    $('btnSelSilence').onclick = () => { if (sel >= 0) { manual.stim.delete(sel); toggleSet(manual.silence, sel); applyFlags(); } };
    $('btnSelClear').onclick = () => select(-1);

    // ── Ranking ──
    function topList(rates, k) {
      const idx = [];
      for (let i = 0; i < rates.length; i++) if (rates[i] > 0) idx.push(i);
      idx.sort((a, b) => rates[b] - rates[a]);
      return { active: idx.length, top: idx.slice(0, k) };
    }
    function rowsHtml(rates, ids) {
      return ids.map(i => `<li data-i="${i}" class="${i === sel ? 'on' : ''}"><i style="background:${css(colorOf(i))}"></i><span class="name">${nameOf(i)}<small>${SC_LABEL[scName(i)] || ''}</small></span><span class="hz">${rates[i].toFixed(0)} Hz</span></li>`).join('');
    }
    function renderTop() {
      const el = $('top');
      if (!ui.rates) { el.innerHTML = '<li class="empty">Sin actividad todavía.</li>'; $('landmarks').textContent = ''; $('topWindow').textContent = ''; return; }
      const { active, top } = topList(ui.rates, 12);
      el.innerHTML = active ? rowsHtml(ui.rates, top) : '<li class="empty">Ninguna neurona disparó en la última ventana.</li>';
      $('topWindow').textContent = `· últimos ${fmtInt(ui.ratesWindow)} ms · ${fmtInt(active)} activas`;
      $('landmarks').textContent = (meta.landmarks || []).filter(l => l.idx >= 0)
        .map(l => `${l.label}: ${ui.rates[l.idx].toFixed(0)} Hz`).join(' · ');
    }
    const onRowClick = e => { const li = e.target.closest('li[data-i]'); if (li) select(+li.dataset.i); };
    $('top').addEventListener('click', onRowClick);
    $('measure').addEventListener('click', onRowClick);

    // ── Medición de 1 s ──
    async function measure({ group, hz = 150, ms = 1000 } = {}) {
      if (ui.measuring) return null;
      ui.measuring = true;
      $('btnMeasure').disabled = true;
      const wasRunning = ui.running;
      ui.running = false;
      try {
        if (group) { groupSel.value = group; $('groupHint').textContent = currentGroup().desc; }
        rate.value = hz; $('rateOut').textContent = `${hz} Hz`; brain.setRate(hz);
        ui.stimOn = true; manual.stim.clear(); manual.silence.clear(); applyFlags();
        brain.reset();
        const steps = Math.round(ms / DT);
        const t0 = performance.now();
        for (let done = 0; done < steps;) {
          const k = Math.min(500, steps - done);
          brain.run(k);
          done += k;
          await device.queue.onSubmittedWorkDone();
          $('measure').innerHTML = `Simulando… ${fmtInt(done * DT)} / ${fmtInt(ms)} ms`;
        }
        const wall = performance.now() - t0;
        const r = await brain.read(true);
        const rates = new Float32Array(brain.n);
        for (let i = 0; i < brain.n; i++) rates[i] = r.counts[i] / (ms / 1000);
        const { active, top } = topList(rates, 15);
        ui.rates = rates; ui.ratesWindow = ms;
        const lms = (meta.landmarks || []).filter(l => l.idx >= 0);
        $('measure').innerHTML = `<b>${fmtInt(active)}</b> neuronas activas · ${fmtInt(r.total)} espigas · ${(wall / 1000).toFixed(1).replace('.', ',')} s de cálculo (${(ms / wall).toFixed(2).replace('.', ',')}× tiempo real)`
          + (lms.length ? `<br>${lms.map(l => `${l.label}: <b>${rates[l.idx].toFixed(0)} Hz</b>`).join(' · ')}` : '')
          + `<ol class="cx-top">${rowsHtml(rates, top)}</ol>`;
        renderTop();
        return {
          active, total: r.total, wallMs: wall,
          landmarks: Object.fromEntries(lms.map(l => [l.label, rates[l.idx]])),
          top: top.map(i => ({ root_id: neurons.roots[i].toString(), hz: rates[i], type: typeName(i) })),
        };
      } finally {
        ui.measuring = false;
        $('btnMeasure').disabled = false;
        ui.running = wasRunning;
        brain.snaps = [];
      }
    }
    $('btnMeasure').onclick = () => measure({ group: groupSel.value, hz: +rate.value });

    // ── Teclado ──
    window.addEventListener('keydown', e => {
      if (e.target.matches('input, select, textarea')) return;
      if (e.key === ' ') { e.preventDefault(); $('btnPlay').click(); }
      else if (e.key === '.') $('btnStep').click();
      else if (e.key === 'r' || e.key === 'R') $('btnReset').click();
      else if (e.key === 's' || e.key === 'S') $('btnStim').click();
    });

    // ── Bucle ──
    const hud = $('hud');
    let lastRead = 0, wallPrev = performance.now(), simPrev = 0, speedX = 0, spikesPrev = 0, spikeRate = 0;
    async function poll(now) {
      const withCounts = now - lastRead > 400;
      const r = await brain.read(withCounts);
      if (!r) return;
      const dtWall = (now - wallPrev) / 1000;
      if (dtWall > 0.25) {
        const dSim = (r.step - simPrev) * DT;
        speedX = dSim / 1000 / dtWall;
        spikeRate = dSim > 0 ? (r.total - spikesPrev) / (dSim / 1000) : 0;
        wallPrev = now; simPrev = r.step; spikesPrev = r.total;
      }
      if (r.counts) {
        lastRead = now;
        // Tasa en una ventana de ~200 ms simulados (o lo que haya desde el reposo).
        brain.snaps.push({ step: r.step, counts: r.counts });
        while (brain.snaps.length > 2 && r.step - brain.snaps[1].step >= 2000) brain.snaps.shift();
        const old = brain.snaps.length > 1 ? brain.snaps[0] : { step: 0, counts: null };
        const win = (r.step - old.step) * DT;
        if (win > 0) {
          const rates = new Float32Array(brain.n);
          for (let i = 0; i < brain.n; i++) rates[i] = (r.counts[i] - (old.counts ? old.counts[i] : 0)) / (win / 1000);
          ui.rates = rates; ui.ratesWindow = win;
        }
        renderTop();
        renderSel();
      }
      hud.innerHTML = `<span class="k">tiempo</span><span class="v"><b>${fmtInt(r.step * DT)}</b> ms</span>`
        + `<span class="k">velocidad</span><span class="v">${speedX.toFixed(3).replace('.', ',')}× real</span>`
        + `<span class="k">espigas</span><span class="v">${fmtInt(spikeRate)} /s</span>`
        + `<span class="k">red</span><span class="v">${fmtInt(brain.n)} neuronas · ${(syn.e / 1e6).toFixed(1).replace('.', ',')} M conexiones</span>`;
    }

    function frame(now) {
      if (!ui.measuring) {
        let steps = 0;
        if (ui.running) steps = Math.round(ui.speed / DT);
        if (ui.stepOnce) { steps += ui.stepOnce; ui.stepOnce = 0; }
        if (steps) brain.run(steps);
        poll(now);
      }
      if (ui.spin && !drag) view.cam.yaw += 0.0025;
      view.draw();
      requestAnimationFrame(frame);
    }

    setSpeed();
    setRate();
    renderLegend();
    renderTop();
    requestAnimationFrame(frame);

    // API para pruebas y para usar desde la consola.
    window.FSimConectoma = { brain, view, meta, neurons, measure, select, applyFlags, ui };
  }

  main().catch(err => {
    console.error(err);
    $('loadText').textContent = 'Error: ' + err.message;
    $('loading').hidden = false;
  });
})();
