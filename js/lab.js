// Laboratorio de búsqueda de parámetros (herramienta de desarrollo, no la carga la página).
// Cargarlo desde la consola con el motor WebGPU en marcha:
//   const s = document.createElement('script'); s.src = 'js/lab.js'; document.body.append(s);
// y después, por ejemplo:
//   await FSimLab.trial({ groupDefense: 1.2 }, { seed: 3, ticks: 12000 })
//   FSimLab.search([['base', {}], ['adh', { adhesion: 0.6 }]], { seeds: [1, 2] })  // en segundo plano
//
// Métrica de «organismos»: componentes conexas de parientes en contacto (cuerpos) que son
// compactos y cuyo borde se comporta distinto del interior (diferenciación). Si además el
// centro difiere de la zona intermedia, el cuerpo tiene tres capas: membrana, citoplasma y núcleo.
(function (root) {
  'use strict';

  const REG = { A: 0, BODY: 2, ST: 3, OUT: 4, ACT: 5, ID: 6, AUX: 7 };
  // Rasgos de conducta comparados entre borde e interior (región, componente).
  const FEATS = [
    ['adhesión', 'OUT', 0], ['ataque', 'OUT', 1], ['compartir', 'OUT', 2], ['dividirse', 'OUT', 3],
    ['señal A', 'ACT', 0], ['señal B', 'ACT', 1], ['empuje', 'ACT', 2],
    ['memoria 0', 'ST', 0], ['memoria 1', 'ST', 1], ['densidad', 'DENS', 0],
  ];

  async function snapshot(e) {
    const dev = e.device, L = e.L, B = e.buffers, MAX = L.MAX;
    while (e.inFlight) await dev.queue.onSubmittedWorkDone();
    const keys = Object.keys(REG);
    const rbytes = MAX * 16;
    const rb = dev.createBuffer({ size: rbytes * (keys.length + 1), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = dev.createCommandEncoder();
    keys.forEach((k, j) => enc.copyBufferToBuffer(B.cells, REG[k] * rbytes, rb, j * rbytes, rbytes));
    enc.copyBufferToBuffer(B.meta, 0, rb, keys.length * rbytes, rbytes);
    const gbytes = (L.GMAX + 1) * root.FSimGPU.GV * 16;
    const gb = dev.createBuffer({ size: gbytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    enc.copyBufferToBuffer(B.genomes, 0, gb, 0, gbytes);
    dev.queue.submit([enc.finish()]);
    await Promise.all([rb.mapAsync(GPUMapMode.READ), gb.mapAsync(GPUMapMode.READ)]);
    const buf = rb.getMappedRange().slice(0);
    const gbuf = gb.getMappedRange().slice(0);
    rb.unmap(); rb.destroy(); gb.unmap(); gb.destroy();
    const s = { MAX, W: L.W, tick: e.tick, kinDist: e.p.kinDist };
    keys.forEach((k, j) => { s[k] = new Float32Array(buf, j * rbytes, MAX * 4); });
    s.meta = new Uint32Array(buf, keys.length * rbytes, MAX * 4);
    s.genomes = new Uint16Array(gbuf);
    s.GV = root.FSimGPU.GV;
    s.open = !!e.p.openFunctions;
    return s;
  }

  function cohen(a, b) {
    if (a.n < 3 || b.n < 3) return 0;
    const ma = a.s / a.n, mb = b.s / b.n;
    const va = Math.max(a.q / a.n - ma * ma, 0), vb = Math.max(b.q / b.n - mb * mb, 0);
    return (ma - mb) / Math.sqrt((va + vb) / 2 + 0.004);
  }
  // Separación multivariante entre dos grupos: raíz de la suma de d² de Cohen por rasgo.
  function sepMulti(A, B, skipDens) {
    let t = 0;
    for (let f = 0; f < A.length; f++) {
      if (skipDens && FEATS[f][1] === 'DENS') continue;
      const d = cohen(A[f], B[f]);
      t += d * d;
    }
    return Math.sqrt(t);
  }
  const acc = () => ({ n: 0, s: 0, q: 0 });
  const add = (a, v) => { a.n++; a.s += v; a.q += v * v; };

  function analyze(s, o) {
    o = Object.assign({ minN: 30, maxN: 6000, link: 1.3, neigh: 4.2, minD: 1.2, minLayer: 0.8 }, o);
    const { MAX, W } = s;
    const alive = [];
    for (let i = 0; i < MAX; i++) if (s.meta[i * 4 + 3]) alive.push(i);
    const n = alive.length;
    const X = new Float32Array(n), Y = new Float32Array(n), Rr = new Float32Array(n), H = new Float32Array(n);
    for (let k = 0; k < n; k++) {
      const i = alive[k];
      X[k] = s.A[i * 4]; Y[k] = s.A[i * 4 + 1];
      Rr[k] = 0.55 * Math.sqrt(Math.max(s.BODY[i * 4], 0.1));
      H[k] = s.ID[i * 4];
    }
    const nb = Math.max(1, Math.floor(W / Math.max(4.6, o.neigh + 0.1))), cw = W / nb;
    const head = new Int32Array(nb * nb).fill(-1), next = new Int32Array(n), cellOf = new Int32Array(n);
    for (let k = 0; k < n; k++) {
      const b = (Math.min(nb - 1, Math.floor(Y[k] / cw)) * nb) + Math.min(nb - 1, Math.floor(X[k] / cw));
      cellOf[k] = b; next[k] = head[b]; head[b] = k;
    }
    const half = W / 2;
    const wrap = d => (d > half ? d - W : d < -half ? d + W : d);
    const hueD = (a, b) => { const d = Math.abs(a - b); return d > 0.5 ? 1 - d : d; };
    const forNeighbors = (k, fn) => {
      const b = cellOf[k], bx = b % nb, by = (b / nb) | 0;
      for (let oy = -1; oy <= 1; oy++) {
        const yy = (by + oy + nb) % nb;
        for (let ox = -1; ox <= 1; ox++) {
          for (let j = head[yy * nb + (bx + ox + nb) % nb]; j >= 0; j = next[j]) if (j !== k) fn(j);
        }
      }
    };

    // Cuerpos: parientes en contacto, o el identificador de cuerpo del motor (byBody).
    const par = new Int32Array(n);
    for (let k = 0; k < n; k++) par[k] = k;
    const find = k => { while (par[k] !== k) { par[k] = par[par[k]]; k = par[k]; } return k; };
    // byBody: mismo identificador de cuerpo y en contacto (los fragmentos sueltos cuentan aparte).
    const AU = new Uint32Array(s.AUX.buffer, s.AUX.byteOffset, s.AUX.length);
    const same = o.byBody
      ? (k, j) => AU[alive[k] * 4 + 2] === AU[alive[j] * 4 + 2]
      : (k, j) => hueD(H[k], H[j]) < s.kinDist;
    for (let k = 0; k < n; k++) {
      forNeighbors(k, j => {
        if (j < k) return;
        const dx = wrap(X[j] - X[k]), dy = wrap(Y[j] - Y[k]);
        const lr = o.link * (Rr[k] + Rr[j]);
        if (dx * dx + dy * dy < lr * lr && same(k, j)) {
          const a = find(k), c = find(j);
          if (a !== c) par[a] = c;
        }
      });
    }
    const members = new Map();
    for (let k = 0; k < n; k++) {
      const r = find(k);
      let m = members.get(r);
      if (!m) members.set(r, (m = []));
      m.push(k);
    }
    const root_ = new Int32Array(n);
    for (let k = 0; k < n; k++) root_[k] = find(k);

    // Células de cualquier cuerpo a menos de R de un punto (para buscar núcleos ajenos).
    const within = (px, py, R, fn) => {
      const span = Math.ceil(R / cw);
      const bx = Math.min(nb - 1, Math.floor(px / cw)), by = Math.min(nb - 1, Math.floor(py / cw));
      for (let oy = -span; oy <= span; oy++) {
        const yy = (by + oy + nb * 4) % nb;
        for (let ox = -span; ox <= span; ox++) {
          for (let j = head[yy * nb + (bx + ox + nb * 4) % nb]; j >= 0; j = next[j]) {
            const dx = wrap(X[j] - px), dy = wrap(Y[j] - py);
            if (dx * dx + dy * dy < R * R) fn(j);
          }
        }
      }
    };
    let inBodies = 0, nBodies = 0, inSmall = 0, inHuge = 0, biggest = 0, inMulti = 0, nMulti = 0;
    const sizes = [];
    // Fracción de soma según el tamaño del organismo (¿los grandes se especializan más?).
    const CLS = [[1, 1], [2, 7], [8, 31], [32, 127], [128, 511], [512, 1e9]];
    const clsSoma = CLS.map(() => ({ n: 0, s: 0 }));
    for (const mem of members.values()) {
      if (mem.length >= 8) { inMulti += mem.length; nMulti++; sizes.push(mem.length); }
      const c = CLS.findIndex(([a, b]) => mem.length >= a && mem.length <= b);
      for (const k of mem) { clsSoma[c].n++; clsSoma[c].s += (s.meta[alive[k] * 4 + 2] >>> 30) ? 1 : 0; }
    }
    sizes.sort((a, b) => a - b);
    let rings = 0, inNucRings = 0, inGL = 0, nGL = 0, somaAll = 0;
    const packs = [];
    const gl = [];
    // Tipos celulares (2 bits altos de la generación): 0 germen, 1 coraza, 2 absorbente, 3 motora.
    const fateAll = [0, 0, 0, 0];
    for (let k = 0; k < n; k++) { const f = s.meta[alive[k] * 4 + 2] >>> 30; fateAll[f]++; somaAll += f ? 1 : 0; }
    // Complejidad: cuántos tipos conviven en cada organismo de ≥ minN células (cada tipo con ≥ 5 % y ≥ 2 células).
    const typeHist = [0, 0, 0, 0, 0];
    let typeSum = 0, typeOrgs = 0, inTri = 0;
    const fateRim = [0, 0, 0, 0], fateRimN = [0, 0, 0, 0];
    const orgStats = { n: 0, lay: 0, H: 0, ordered: 0, organelles: 0, dSG: 0, nSG: 0 };
    // Borde local por tipo (asimetría del vecindario: 0 dentro, ~0,5 en el borde), en organismos ≥ minN.
    const rimT = [0, 0, 0, 0], rimN = [0, 0, 0, 0];
    const rhoByType = [0, 0, 0, 0], rhoByTypeN = [0, 0, 0, 0];
    // Funciones medias de cada tipo de soma, ponderadas por células (de los genes).
    const fnSum = [null, [0, 0, 0], [0, 0, 0], [0, 0, 0]], fnN = [0, 0, 0, 0];
    const f16 = h => { const sg = h & 0x8000 ? -1 : 1, ex = (h >> 10) & 31, m = h & 1023; return ex === 0 ? sg * m * 2 ** -24 : ex === 31 ? NaN : sg * (1 + m / 1024) * 2 ** (ex - 15); };
    for (let k = 0; k < n; k++) {
      const i = alive[k], t = s.meta[i * 4 + 2] >>> 30;
      if (!t || !s.genomes) continue;
      let L;
      if (!s.open) L = [t === 1 ? 1 : 0, t === 2 ? 1 : 0, t === 3 ? 1 : 0];
      else {
        const g = s.meta[i * 4 + 3] - 1, base = g * s.GV * 8 + 8 + 4 + 3 * (t - 1);
        const w = [0, 1, 2].map(q => Math.max(f16(s.genomes[base + q]), 0) + 0.02);
        const sw = w[0] + w[1] + w[2];
        L = w.map(v => (v / sw) ** 1.5);
      }
      for (let q = 0; q < 3; q++) fnSum[t][q] += L[q];
      fnN[t]++;
    }
    const nucRings = [];
    const orgs = [];
    const morph = [];   // forma de cada organismo ≥ minN: genoma, tamaño, elongación, fracción en el borde
    const featCount = {};
    for (const [r, mem] of members) {
      biggest = Math.max(biggest, mem.length);
      if (mem.length < o.minN) { inSmall += mem.length; continue; }
      if (mem.length > o.maxN) { inHuge += mem.length; continue; }
      nBodies++; inBodies += mem.length;
      // Centro (media circular) y posiciones relativas.
      let sx = 0, sy = 0, cx2 = 0, cy2 = 0;
      for (const k of mem) {
        const ax = (X[k] / W) * 2 * Math.PI, ay = (Y[k] / W) * 2 * Math.PI;
        sx += Math.cos(ax); sy += Math.sin(ax); cx2 += Math.cos(ay); cy2 += Math.sin(ay);
      }
      const cx = ((Math.atan2(sy, sx) / (2 * Math.PI)) * W + W) % W;
      const cy = ((Math.atan2(cy2, cx2) / (2 * Math.PI)) * W + W) % W;
      let xx = 0, yy = 0, xy = 0;
      const rad = new Float32Array(mem.length);
      mem.forEach((k, q) => {
        const dx = wrap(X[k] - cx), dy = wrap(Y[k] - cy);
        xx += dx * dx; yy += dy * dy; xy += dx * dy;
        rad[q] = Math.hypot(dx, dy);
      });
      xx /= mem.length; yy /= mem.length; xy /= mem.length;
      const tr = xx + yy, det = xx * yy - xy * xy;
      const disc = Math.sqrt(Math.max(tr * tr / 4 - det, 0));
      const elong = Math.sqrt(Math.max(tr / 2 - disc, 0) / Math.max(tr / 2 + disc, 1e-9));
      const sorted = Array.from(rad).sort((a, b) => a - b);
      const r90 = sorted[Math.floor(sorted.length * 0.9)] || 1;
      // Apilamiento: área de las células / área del círculo que las contiene (> 1 = superpuestas).
      let ar = 0; for (const k of mem) ar += Rr[k] * Rr[k];
      packs.push(ar * 0.9 / Math.max(r90 * r90, 1));

      // Anillo hueco con otro linaje dentro: «membrana» de un linaje y «núcleo» de otro.
      const ownInner = sorted.filter(v => v < 0.35 * r90).length / mem.length;
      if (ownInner < 0.03 && elong > 0.45 && r90 > 3) {
        rings++;
        let foreign = 0;
        const roots = new Map();
        within(cx, cy, 0.5 * r90, j => { if (root_[j] !== r) { foreign++; roots.set(root_[j], (roots.get(root_[j]) || 0) + 1); } });
        if (foreign >= 4) {
          inNucRings += mem.length + foreign;
          nucRings.push({ cx: +cx.toFixed(1), cy: +cy.toFixed(1), n: mem.length, inside: foreign, kinds: roots.size, r90: +r90.toFixed(1), elong: +elong.toFixed(2) });
        }
      }

      // Borde / interior por asimetría del vecindario dentro del cuerpo.
      const bord = FEATS.map(acc), intr = FEATS.map(acc);
      const zones = [FEATS.map(acc), FEATS.map(acc), FEATS.map(acc)];
      let nBord = 0, nInt = 0, sB = 0, sI = 0, sC = 0, nC = 0;
      const fcount = [0, 0, 0, 0];
      const R2 = o.neigh * o.neigh;
      const rhoT = [0, 0, 0, 0];
      let contacts = 0, sameContacts = 0;
      mem.forEach((k, q) => {
        let vx = 0, vy = 0, vl = 0, c = 0;
        const fk = s.meta[alive[k] * 4 + 2] >>> 30;
        forNeighbors(k, j => {
          if (root_[j] !== r) return;
          const dx = wrap(X[j] - X[k]), dy = wrap(Y[j] - Y[k]);
          const d2 = dx * dx + dy * dy;
          if (d2 > R2) return;
          vx += dx; vy += dy; vl += Math.sqrt(d2); c++;
          const lr = 1.3 * (Rr[k] + Rr[j]);
          if (d2 < lr * lr) { contacts++; if ((s.meta[alive[j] * 4 + 2] >>> 30) === fk) sameContacts++; }
        });
        rhoT[fk] += rad[q] / r90;
        const asym = Math.hypot(vx, vy) / (vl + 1e-6);
        const i = alive[k];
        rimT[fk] += asym; rimN[fk]++;
        const isB = asym > 0.45 || c <= 2, isI = asym < 0.2 && c >= 5;
        const rho = rad[q] / r90;
        const z = rho < 0.4 ? 0 : rho < 0.75 ? 1 : 2;
        FEATS.forEach(([, reg, comp], f) => {
          const v = reg === 'DENS' ? c / 8 : s[reg][i * 4 + comp];
          if (isB) add(bord[f], v);
          if (isI) add(intr[f], v);
          add(zones[z][f], v);
        });
        const fa = s.meta[i * 4 + 2] >>> 30, so = fa ? 1 : 0;
        fcount[fa]++;
        if (isB) fateRim[fa]++;
        if (isB || isI) fateRimN[fa]++;
        if (isB) { nBord++; sB += so; }
        if (isI) { nInt++; sI += so; }
        if (rho < 0.4) { nC++; sC += so; }
      });
      // Diferenciación borde/interior: sólo rasgos de conducta (la densidad ya define el borde).
      let D = 0, best = 0, sign = 0;
      FEATS.forEach(([, reg], f) => {
        if (reg === 'DENS') return;
        const d = cohen(bord[f], intr[f]);
        if (Math.abs(d) > D) { D = Math.abs(d); best = f; sign = Math.sign(d); }
      });
      // Capas: el rasgo (o la densidad) que mejor separa centro / zona media / borde.
      let lay = 0, layF = best, dCM = 0, dMR = 0;
      FEATS.forEach((_, f) => {
        const a = cohen(zones[0][f], zones[1][f]), b = cohen(zones[1][f], zones[2][f]);
        const l = Math.min(Math.abs(a), Math.abs(b));
        if (l > lay) { lay = l; layF = f; dCM = a; dMR = b; }
      });
      // Versión multivariante (lo que se ve en el modo «Estado»): conducta completa por zona.
      const Dm = sepMulti(bord, intr, true);
      const sCM = sepMulti(zones[0], zones[1], true), sMR = sepMulti(zones[1], zones[2], true);
      const organism = elong > 0.4 && nBord >= 8 && nInt >= 8 && Math.max(D, Dm / 1.6) >= o.minD;
      const layered = organism && Math.min(sCM, sMR) > o.minLayer * 1.6;
      const nT = fcount.filter(c => c >= 2 && c >= 0.05 * mem.length).length;
      // Orden espacial: capas (cada tipo a su distancia del centro) y organelas (dominios del mismo tipo).
      const present = [0, 1, 2, 3].filter(t => fcount[t] >= 3);
      if (present.length >= 2) {
        const means = present.map(t => rhoT[t] / fcount[t]);
        const lay = Math.max(...means) - Math.min(...means);
        const ps = present.map(t => fcount[t] / mem.length);
        const expct = ps.reduce((a, v) => a + v * v, 0);
        const H = contacts > 0 && expct < 0.95 ? (sameContacts / contacts - expct) / (1 - expct) : 0;
        orgStats.n++; orgStats.lay += lay; orgStats.H += H;
        if (lay >= 0.25) orgStats.ordered++;
        if (H >= 0.3) orgStats.organelles++;
        present.forEach((t, k) => { rhoByType[t] += means[k]; rhoByTypeN[t]++; });
        // Soma frente a germen en el mismo organismo: > 0 = el soma queda más hacia el borde.
        const somaN = fcount[1] + fcount[2] + fcount[3];
        if (fcount[0] >= 3 && somaN >= 3) { orgStats.dSG += (rhoT[1] + rhoT[2] + rhoT[3]) / somaN - rhoT[0] / fcount[0]; orgStats.nSG++; }
      }
      typeHist[nT]++; typeSum += nT; typeOrgs++;
      if (nT >= 3) inTri += mem.length;
      morph.push({ g: s.meta[alive[mem[0]] * 4 + 3] - 1, n: mem.length, x: X[mem[0]], y: Y[mem[0]], elong, rim: nBord / mem.length, r90, fill: Math.min(1.5, ar * 0.9 / Math.max(r90 * r90, 1)) });
      // Línea germinal con forma de célula: borde de soma («membrana») y centro de germen («núcleo»).
      if (nBord >= 5 && nC >= 5 && sB + sI > 0) {
        const fb = sB / nBord, fc = sC / nC;
        if (fb - fc >= 0.4) { nGL++; inGL += mem.length; gl.push({ cx: +cx.toFixed(1), cy: +cy.toFixed(1), n: mem.length, somaBorde: +fb.toFixed(2), somaCentro: +fc.toFixed(2) }); }
      }
      if (o.debug && mem.length >= o.debug) {
        (o.dbg = o.dbg || []).push({ n: mem.length, elong: +elong.toFixed(2), r90: +r90.toFixed(1), nBord, nInt, D: +D.toFixed(2), Dm: +Dm.toFixed(2), sCM: +sCM.toFixed(2), sMR: +sMR.toFixed(2), cx: +cx.toFixed(0), cy: +cy.toFixed(0) });
      }
      if (organism) {
        featCount[FEATS[best][0]] = (featCount[FEATS[best][0]] || 0) + mem.length;
        const i0 = alive[mem[0]];
        orgs.push({
          cx: +cx.toFixed(1), cy: +cy.toFixed(1), n: mem.length, genome: s.meta[i0 * 4 + 3] - 1,
          D: +D.toFixed(2), Dm: +Dm.toFixed(2), sCM: +sCM.toFixed(2), sMR: +sMR.toFixed(2), feat: FEATS[best][0], borderHigher: sign > 0,
          elong: +elong.toFixed(2), r90: +r90.toFixed(1), nBord, nInt,
          layerFeat: FEATS[layF][0], dCM: +dCM.toFixed(2), dMR: +dMR.toFixed(2), layered,
        });
      }
    }
    orgs.sort((a, b) => b.n * b.D - a.n * a.D);
    // ── Morfoespacio ──
    // Formas efectivas: e^H sobre clases de (redondez, borde, tamaño). Heredabilidad de la forma:
    // parte de la varianza (de redondez y de borde) que explica el genoma, entre genomas con ≥ 2 organismos.
    const mbin = m => Math.min(3, Math.floor(m.elong * 4)) * 8 + Math.min(3, Math.floor(m.fill * 4)) * 2 + (m.n >= 60 ? 1 : 0);
    const mh = new Map();
    for (const m of morph) mh.set(mbin(m), (mh.get(mbin(m)) || 0) + 1);
    let Hm = 0;
    for (const c of mh.values()) { const p = c / morph.length; Hm -= p * Math.log(p); }
    const herit = key => {
      const byG = new Map();
      for (const m of morph) { if (!byG.has(m.g)) byG.set(m.g, []); byG.get(m.g).push(m[key]); }
      const groups = [...byG.values()].filter(v => v.length >= 2);
      const all = groups.flat();
      if (all.length < 6 || groups.length < 2) return null;
      const mu = all.reduce((a, v) => a + v, 0) / all.length;
      let sst = 0, ssb = 0;
      for (const v of all) sst += (v - mu) ** 2;
      for (const gv of groups) { const m = gv.reduce((a, v) => a + v, 0) / gv.length; ssb += gv.length * (m - mu) ** 2; }
      // Corrección por grupos pequeños (ω² aproximado): resta lo que explicaría el azar.
      const k = groups.length, N = all.length, msw = (sst - ssb) / Math.max(N - k, 1);
      return sst > 0 ? +Math.max(0, (ssb - (k - 1) * msw) / (sst + msw)).toFixed(2) : null;
    };
    const mean = key => (morph.length ? +(morph.reduce((a, m) => a + m[key], 0) / morph.length).toFixed(2) : 0);
    // Gen 14 (polaridad: > 0 crece por las puntas, < 0 por el interior): reparto entre organismos y su forma.
    for (const m of morph) m.pol = s.genomes ? Math.tanh(f16(s.genomes[m.g * s.GV * 8 + 8 + 14])) : 0;
    for (const m of morph) m.por = s.genomes ? 1 / (1 + Math.exp(-2 * f16(s.genomes[m.g * s.GV * 8 + 8 + 15]))) : 0;
    // Correlación entre el gen de polaridad y la forma, organismo por organismo.
    const corrPol = key => {
      const n = morph.length;
      if (n < 8) return null;
      const mx = morph.reduce((a, m) => a + m.pol, 0) / n, my = morph.reduce((a, m) => a + m[key], 0) / n;
      let sxy = 0, sxx = 0, syy = 0;
      for (const m of morph) { sxy += (m.pol - mx) * (m[key] - my); sxx += (m.pol - mx) ** 2; syy += (m[key] - my) ** 2; }
      return sxx > 0 && syy > 0 ? +(sxy / Math.sqrt(sxx * syy)).toFixed(2) : null;
    };
    const polGroup = (lo, hi) => { const a = morph.filter(m => m.pol >= lo && m.pol < hi); return a.length ? `${a.length}:${(a.reduce((x, m) => x + m.fill, 0) / a.length).toFixed(2)}` : '0'; };
    const inOrg = orgs.reduce((a, g) => a + g.n, 0);
    const inLayered = orgs.reduce((a, g) => a + (g.layered ? g.n : 0), 0);
    const meanD = inOrg ? orgs.reduce((a, g) => a + g.n * g.D, 0) / inOrg : 0;
    const fOrg = n ? inOrg / n : 0, fLay = n ? inLayered / n : 0;
    return {
      tick: s.tick, n, bodies: nBodies, fBodies: +(n ? inBodies / n : 0).toFixed(3),
      fSmall: +(n ? inSmall / n : 0).toFixed(3), fHuge: +(n ? inHuge / n : 0).toFixed(3), biggest,
      fMulti: +(n ? inMulti / n : 0).toFixed(3), nMulti,
      somaBySize: CLS.map(([a, b], k) => `${a}${b === a ? '' : b > 1e8 ? '+' : '-' + b}:${clsSoma[k].n ? (clsSoma[k].s / clsSoma[k].n).toFixed(2) : '–'}(${clsSoma[k].n})`).join(' '), medSize: sizes.length ? sizes[sizes.length >> 1] : 0,
      orgs: orgs.length, layered: orgs.filter(g => g.layered).length,
      fOrg: +fOrg.toFixed(3), fLayered: +fLay.toFixed(3), meanD: +meanD.toFixed(2),
      fSoma: +(n ? somaAll / n : 0).toFixed(3), nGL,
      packing: packs.length ? +packs.sort((a, b) => a - b)[packs.length >> 1].toFixed(2) : 0,
      fates: fateAll.map(v => +(n ? v / n : 0).toFixed(3)),
      typesPerOrg: +(typeOrgs ? typeSum / typeOrgs : 0).toFixed(2), typeHist, f3types: +(n ? inTri / n : 0).toFixed(3),
      rimShare: fateRim.map((v, k) => (fateRimN[k] ? +(v / fateRimN[k]).toFixed(2) : null)),
      layering: +(orgStats.n ? orgStats.lay / orgStats.n : 0).toFixed(2), organelleH: +(orgStats.n ? orgStats.H / orgStats.n : 0).toFixed(2),
      nOrdered: orgStats.ordered, nOrganelles: orgStats.organelles, nMixed: orgStats.n,
      somaOut: +(orgStats.nSG ? orgStats.dSG / orgStats.nSG : 0).toFixed(3), nSG: orgStats.nSG,
      rimByType: rimT.map((v, t) => (rimN[t] ? +(v / rimN[t]).toFixed(3) : null)),
      rhoByType: rhoByType.map((v, t) => (rhoByTypeN[t] ? +(v / rhoByTypeN[t]).toFixed(2) : null)),
      functions: fnSum.map((v, t) => (v && fnN[t] ? v.map(x => +(x / fnN[t]).toFixed(2)) : null)), fGL: +(n ? inGL / n : 0).toFixed(3), gltop: gl.sort((a, b) => b.n - a.n).slice(0, 6),
      nMorph: morph.length, morphTypes: +Math.exp(Hm).toFixed(1), roundMean: mean('elong'), rimMean: mean('rim'),
      heritRound: herit('elong'), heritRim: herit('rim'), heritSize: herit('n'), fillMean: mean('fill'), heritFill: herit('fill'),
      polTips: polGroup(0.3, 2), polMid: polGroup(-0.3, 0.3), polInner: polGroup(-2, -0.3),
      polRim: corrPol('rim'), polFill: corrPol('fill'), polRound: corrPol('elong'),
      porMean: morph.length ? +(morph.reduce((x, m) => x + m.por * m.n, 0) / morph.reduce((x, m) => x + m.n, 0)).toFixed(2) : null,
      polMean: morph.length ? +(morph.reduce((x, m) => x + m.pol * m.n, 0) / morph.reduce((x, m) => x + m.n, 0)).toFixed(2) : null,
      rimTips: (() => { const a = morph.filter(m => m.pol > 0.3); return a.length ? +(a.reduce((x, m) => x + m.rim, 0) / a.length).toFixed(2) : null; })(),
      rimInner: (() => { const a = morph.filter(m => m.pol < -0.3); return a.length ? +(a.reduce((x, m) => x + m.rim, 0) / a.length).toFixed(2) : null; })(),
      morph: o.keepMorph ? morph : undefined,
      rings, nucRings: nucRings.length, fNucRings: +(n ? inNucRings / n : 0).toFixed(3),
      score: +(fOrg * Math.min(meanD, 4) + 2 * fLay + 2 * (n ? inNucRings / n : 0)).toFixed(3),
      feats: featCount, top: orgs.slice(0, 6), dbg: o.dbg, rtop: nucRings.sort((a, b) => b.n - a.n).slice(0, 6),
    };
  }

  async function trial(cfg, opt) {
    opt = Object.assign({ seed: 1, size: 512, ticks: 12000, every: 3000, founders: 60, chunk: 32 }, opt);
    const A = root.FSimApp, e = A.engine;
    A.state.running = false;
    while (e.inFlight) await e.device.queue.onSubmittedWorkDone();
    if (e.p.worldSize !== opt.size) await e.configure(opt.size);
    e.p = Object.assign({}, root.FSimGPU.GPU_DEFAULTS, { worldSize: opt.size, founders: opt.founders }, cfg);
    A.reset(opt.seed);
    const rows = [];
    const t0 = performance.now();
    for (let t = 0; t < opt.ticks; t += opt.every) {
      await e.runTicks(Math.min(opt.every, opt.ticks - t), opt.chunk);
      const r = analyze(await snapshot(e), opt.metric);
      r.ms = Math.round(performance.now() - t0);
      rows.push(r);
      if (lab.onRow) await lab.onRow(r);
      if (lab.stop) break;
    }
    return rows;
  }

  // Resumen de una prueba: media de las últimas mitades (la estructura debe mantenerse, no ser un destello).
  function summarize(rows) {
    const tail = rows.slice(Math.floor(rows.length / 2));
    const m = k => tail.reduce((a, r) => a + r[k], 0) / Math.max(tail.length, 1);
    return { score: +m('score').toFixed(3), fOrg: +m('fOrg').toFixed(3), fLayered: +m('fLayered').toFixed(3), fNuc: +m('fNucRings').toFixed(3), fSoma: +m('fSoma').toFixed(3), fGL: +m('fGL').toFixed(3), fMulti: +m('fMulti').toFixed(3), rings: +m('rings').toFixed(1), fBodies: +m('fBodies').toFixed(3), orgs: +m('orgs').toFixed(1), n: Math.round(m('n')) };
  }

  // Corre en segundo plano; el progreso queda en FSimLab.status y FSimLab.results.
  function search(list, opt) {
    opt = Object.assign({ seeds: [1] }, opt);
    lab.stop = false;
    lab.results = lab.results || [];
    const total = list.length * opt.seeds.length;
    let done = 0;
    lab.status = `0/${total}`;
    lab.running = (async () => {
      for (const [name, cfg] of list) {
        for (const seed of opt.seeds) {
          if (lab.stop) break;
          const t0 = performance.now();
          lab.status = `${done}/${total} · ${name} s${seed}`;
          const rows = await trial(cfg, Object.assign({}, opt, { seed }));
          const sum = summarize(rows);
          lab.results.push({ name, seed, cfg, sum, last: rows[rows.length - 1], rows, sec: Math.round((performance.now() - t0) / 1000) });
          done++;
        }
      }
      lab.status = `hecho ${done}/${total}`;
    })().catch(err => { lab.status = 'error: ' + err.message; console.error(err); });
    return lab.status;
  }

  // Tabla compacta de resultados agregados por nombre (media de semillas).
  function table() {
    const by = new Map();
    for (const r of lab.results || []) {
      const g = by.get(r.name) || { name: r.name, k: 0, score: 0, fOrg: 0, fLayered: 0, n: 0, seeds: [] };
      g.k++; g.score += r.sum.score; g.fOrg += r.sum.fOrg; g.fLayered += r.sum.fLayered; g.n += r.sum.n;
      g.seeds.push(r.sum.score);
      by.set(r.name, g);
    }
    return [...by.values()].map(g => ({
      name: g.name, score: +(g.score / g.k).toFixed(3), fOrg: +(g.fOrg / g.k).toFixed(3),
      fLayered: +(g.fLayered / g.k).toFixed(3), n: Math.round(g.n / g.k), seeds: g.seeds.join(' '),
    })).sort((a, b) => b.score - a.score);
  }

  // Una prueba en segundo plano; al acabar deja el mundo a la vista con el modo de color pedido.
  function go(cfg, opt) {
    opt = Object.assign({ size: 512, founders: 60, ticks: 6000, every: 2000, mode: cfg.bodies ? 'body' : 'state' }, opt);
    opt.metric = Object.assign({ minN: 20, maxN: 50000, byBody: !!cfg.bodies }, opt.metric);
    lab.status = 'corriendo';
    trial(cfg, opt).then(rows => {
      lab.lastRows = rows; lab.status = 'listo';
      const e = root.FSimApp.engine;
      const r = document.querySelector(`input[name="color"][value="${opt.mode}"]`);
      if (r) r.click();
      e.view.zoom = 1; e.view.cx = e.L.W / 2; e.view.cy = e.L.W / 2;
    }).catch(err => { lab.status = 'error ' + err.message; });
    return lab.status;
  }
  const row = r => `${r.tick} n${r.n} multi${r.fMulti} tipos=${r.fates} t/org=${r.typesPerOrg} capas=${r.layering}(${r.nOrdered}/${r.nMixed}) organelas=${r.organelleH}(${r.nOrganelles}) ρ=${r.rhoByType} fn=${JSON.stringify(r.functions)}`;

  function look(org, zoom) {
    const e = root.FSimApp.engine;
    e.view.cx = org.cx; e.view.cy = org.cy; e.view.zoom = zoom || 12; e.view.follow = false;
  }

  // ── Prueba de competencia ────────────────────────────────────────────────
  // Toma genomas base de una corrida evolucionada (el herbívoro con más células en organismos y la
  // depredadora más abundante) y siembra fundadores idénticos salvo en un gen, para medir sólo su efecto.
  const f16 = h => { const sg = h & 0x8000 ? -1 : 1, ex = (h >> 10) & 31, m = h & 1023; return ex === 0 ? sg * m * 2 ** -24 : ex === 31 ? NaN : sg * (1 + m / 1024) * 2 ** (ex - 15); };
  async function pickBases(cfg, seed, ticks) {
    await trial(cfg, { seed, ticks: ticks || 4000, every: ticks || 4000 });
    const s = await snapshot(root.FSimApp.engine), GV = s.GV, cnt = new Map();
    for (let i = 0; i < s.MAX; i++) { if (!s.meta[i * 4 + 3]) continue; const g = s.meta[i * 4 + 3] - 1; const c = cnt.get(g) || { n: 0, inOrg: 0 }; c.n++; if (s.AUX[i * 4] > 0.5) c.inOrg++; cnt.set(g, c); }
    const asF = g => { const o = new Float32Array(GV * 8); for (let k = 0; k < GV * 8; k++) o[k] = f16(s.genomes[g * GV * 8 + k]); o[4] = o[5] = o[6] = o[7] = 0; return o; };
    const list = [...cnt.entries()].map(([g, c]) => Object.assign({ g, diet: f16(s.genomes[g * GV * 8 + 1]) }, c));
    const herb = list.filter(o => o.diet < 0.3).sort((a, b) => b.inOrg - a.inOrg)[0];
    const pred = list.filter(o => o.diet >= 0.3).sort((a, b) => b.n - a.n)[0];
    return { herb: asF(herb.g), pred: pred ? asF(pred.g) : null };
  }
  // Fundadores: 1/3 herbívoro con el gen en values[0], 1/3 con values[1], 1/3 depredadora. Devuelve, en
  // cada control, la fracción de herbívoros con el gen > 0. gene: índice del gen de forma (14 polaridad, 15 porosidad).
  async function compete(cfg, bases, opt) {
    opt = Object.assign({ seed: 1, ticks: 6000, every: 2000, gene: 15, values: [-2, 2] }, opt);
    const e = root.FSimApp.engine, orig = e.randomGenome.bind(e);
    let k = 0;
    e.randomGenome = (rand, hue) => {
      const kind = k++ % 3, g = (kind === 2 && bases.pred ? bases.pred : bases.herb).slice();
      g[0] = hue === undefined ? rand() : hue;
      if (kind !== 2) g[8 + opt.gene] = opt.values[kind];
      return g;
    };
    const rows = [];
    const prev = lab.onRow;
    lab.onRow = async () => {
      const s = await snapshot(e), GV = s.GV;
      let herb = 0, hi = 0;
      for (let i = 0; i < s.MAX; i++) {
        if (!s.meta[i * 4 + 3]) continue;
        const g = s.meta[i * 4 + 3] - 1;
        if (f16(s.genomes[g * GV * 8 + 1]) >= 0.3) continue;
        herb++; if (f16(s.genomes[g * GV * 8 + 8 + opt.gene]) > 0) hi++;
      }
      rows.push({ tick: s.tick, herb, frac: +(hi / Math.max(1, herb)).toFixed(3) });
    };
    try { await trial(cfg, { seed: opt.seed, ticks: opt.ticks, every: opt.every }); }
    finally { e.randomGenome = orig; lab.onRow = prev; }
    return rows;
  }

  // ── Ventaja de lo raro (selección dependiente de la frecuencia) ──────────
  // Presas idénticas salvo la firma (gen 19): una fracción `rare` con firma 0,75 y el resto con 0,25
  // (lo más lejos posible), más un tercio de depredadoras idénticas. Devuelve la fracción de presas
  // cuya firma está en la mitad de la rara. Si crece desde `rare`, ser raro da ventaja.
  async function rareTest(cfg, opt) {
    opt = Object.assign({ seed: 1, ticks: 4000, every: 1000, rare: 0.1, founders: 90, baseSeed: 11, baseTicks: 4000 }, opt);
    const e = root.FSimApp.engine;
    const bcfg = opt.baseCfg || cfg;
    if (!lab.rareBases || lab.rareBasesKey !== JSON.stringify([bcfg, opt.baseSeed])) {
      await trial(bcfg, { seed: opt.baseSeed, ticks: opt.baseTicks, every: opt.baseTicks });
      const s = await snapshot(e), GV = s.GV, cnt = new Map();
      for (let i = 0; i < s.MAX; i++) { const gw = s.meta[i * 4 + 3]; if (gw) cnt.set(gw - 1, (cnt.get(gw - 1) || 0) + 1); }
      const asF = g => { const o = new Float32Array(GV * 8); for (let k = 0; k < GV * 8; k++) o[k] = f16(s.genomes[g * GV * 8 + k]); o[4] = o[5] = o[6] = o[7] = 0; return o; };
      const list = [...cnt.entries()].map(([g, n]) => ({ g, n, diet: f16(s.genomes[g * GV * 8 + 1]) })).sort((a, b) => b.n - a.n);
      lab.rareBases = { prey: asF(list.find(o => o.diet < 0.4).g), pred: asF((list.find(o => o.diet >= 0.4) || list[0]).g) };
      lab.rareBasesKey = JSON.stringify([bcfg, opt.baseSeed]);
    }
    const B = lab.rareBases, orig = e.randomGenome.bind(e);
    let k = 0;
    const nPrey = Math.round(opt.founders * 2 / 3), nRare = Math.max(1, Math.round(nPrey * opt.rare));
    e.randomGenome = (rand, hue) => {
      const j = k++, isPred = j % 3 === 2, g = (isPred ? B.pred : B.prey).slice();
      g[0] = hue === undefined ? rand() : hue;
      // Las raras, repartidas entre las presas fundadoras (una de cada nPrey/nRare).
      if (!isPred) { const pi = j - Math.floor(j / 3), isRare = pi % Math.max(1, Math.round(nPrey / nRare)) === 0 && pi / Math.round(nPrey / nRare) < nRare; g[27] = isRare ? 1.5 : 0.5; }
      return g;
    };
    const rows = [];
    const prev = lab.onRow;
    lab.onRow = async () => {
      const s = await snapshot(e), GV = s.GV;
      let prey = 0, rare = 0;
      for (let i = 0; i < s.MAX; i++) {
        const gw = s.meta[i * 4 + 3];
        if (!gw) continue;
        const b = (gw - 1) * GV * 8;
        if (f16(s.genomes[b + 1]) >= 0.4) continue;
        const sg = 0.5 * f16(s.genomes[b + 27]), sf = sg - Math.floor(sg);
        prey++; if (Math.abs(sf - 0.75) < 0.25) rare++;
      }
      rows.push({ tick: s.tick, prey, frac: +(rare / Math.max(1, prey)).toFixed(3) });
    };
    try { await trial(cfg, { seed: opt.seed, ticks: opt.ticks, every: opt.every, founders: opt.founders }); }
    finally { e.randomGenome = orig; lab.onRow = prev; }
    return rows;
  }

  // ── Nichos (recursos múltiples) ──────────────────────────────────────────
  // Estrategia dominante de cada célula: luz, nutrientes, restos o caza (dieta ≥ 0,4). Devuelve las
  // fracciones, el número efectivo de estrategias (e^H), cuánta luz recibe en promedio cada grupo
  // según la franja donde vive (0 = franja oscura, 1 = la más iluminada; al azar ≈ 0,5) y qué
  // fracción de las casillas de 4×4 está ocupada (1 = mundo saturado).
  const STRATS = ['luz', 'nutrientes', 'restos', 'caza'];
  function niche(s) {
    const GV = s.GV, W = s.W, c = [0, 0, 0, 0], band = [0, 0, 0, 0], occ = new Set();
    let n = 0;
    for (let i = 0; i < s.MAX; i++) {
      const gw = s.meta[i * 4 + 3];
      if (!gw) continue;
      n++;
      const b = (gw - 1) * GV * 8;
      let k = 3;
      if (f16(s.genomes[b + 1]) < 0.4) {
        const w = [24, 25, 26].map(j => Math.max(f16(s.genomes[b + j]), 0) + 0.02);
        k = w[0] >= w[1] && w[0] >= w[2] ? 0 : w[1] >= w[2] ? 1 : 2;
      }
      const x = s.A[i * 4], y = s.A[i * 4 + 1];
      c[k]++; band[k] += 0.5 + 0.5 * Math.cos(2 * Math.PI * y / W);
      occ.add(((x / 4) | 0) * 65536 + ((y / 4) | 0));
    }
    const fr = c.map(v => +(v / Math.max(n, 1)).toFixed(3));
    const H = -fr.reduce((a, p) => a + (p > 0 ? p * Math.log(p) : 0), 0);
    return { tick: s.tick, n, fr, effStrat: +Math.exp(H).toFixed(2), band: band.map((v, k) => (c[k] > 20 ? +(v / c[k]).toFixed(2) : null)), occ: +(occ.size / (W / 4) ** 2).toFixed(3) };
  }
  // Corrida con medición de nichos cada `every` ticks.
  async function nicheRun(cfg, opt) {
    opt = Object.assign({ seed: 1, size: 512, ticks: 8000, every: 4000, founders: 60, cellsPerFounder: 15 }, opt);
    const A = root.FSimApp, e = A.engine;
    A.state.running = false;
    while (e.inFlight) await e.device.queue.onSubmittedWorkDone();
    if (e.p.worldSize !== opt.size) await e.configure(opt.size);
    e.p = Object.assign({}, root.FSimGPU.GPU_DEFAULTS, { worldSize: opt.size, founders: opt.founders, cellsPerFounder: opt.cellsPerFounder }, cfg);
    A.reset(opt.seed);
    const rows = [];
    for (let t = 0; t < opt.ticks; t += opt.every) {
      await e.runTicks(Math.min(opt.every, opt.ticks - t), 32);
      rows.push(niche(await snapshot(e)));
    }
    return rows;
  }
  const nrow = r => `t${r.tick} n${r.n} ${STRATS.map((k, j) => `${k} ${Math.round(r.fr[j] * 100)}%`).join(' ')} · ef ${r.effStrat} · franja ${r.band.join('/')} · ocup ${r.occ}`;
  // Varias corridas en segundo plano; resultados en FSimLab.nres.
  function nicheBatch(list, opt) {
    lab.nres = {};
    lab.nrunning = (async () => {
      for (const [k, cfg] of list) { lab.nres[k] = '…'; lab.nres[k] = (await nicheRun(cfg, opt)).map(nrow); }
      lab.nres.done = true;
    })().catch(err => { lab.nres.error = err.message; });
    return 'ok';
  }

  // ── Depredadoras con preferencias ────────────────────────────────────────
  // Firmas de las presas e imágenes de búsqueda de las cazadoras en 16 clases; firmas efectivas
  // (e^H), solapamiento Σ min(p, q), σ media de las cazadoras y linajes efectivos (genomas, e^H).
  function preyStats(s) {
    const GV = s.GV, sig = new Array(16).fill(0), img = new Array(16).fill(0), gcount = new Map();
    // Imagen de búsqueda aprendida: mitad alta de RSTATE.z (f16).
    const stU = new Uint32Array(s.ST.buffer, s.ST.byteOffset, s.ST.length), learned = i => f16(stU[i * 4 + 2] >>> 16);
    let np = 0, nh = 0, sw = 0;
    for (let i = 0; i < s.MAX; i++) {
      const gw = s.meta[i * 4 + 3];
      if (!gw) continue;
      const b = (gw - 1) * GV * 8, fr = v => v - Math.floor(v);
      gcount.set(gw, (gcount.get(gw) || 0) + 1);
      if (f16(s.genomes[b + 1]) >= 0.4) {
        nh++; img[Math.min(15, (learned(i) * 16) | 0)]++;
        sw += 0.05 + 0.45 / (1 + Math.exp(-f16(s.genomes[b + 29])));
      } else { np++; sig[Math.min(15, (fr(0.5 * f16(s.genomes[b + 27])) * 16) | 0)]++; }
    }
    // Ajuste local: para cada cazadora, el rendimiento medio (campana de su σ) contra las presas de su
    // zona (casillas de 32 × 32) dividido por el rendimiento contra todas las presas del mundo.
    // > 1 = las cazadoras están adaptadas a las presas de su zona.
    const Z = 32, nz = Math.ceil(s.W / Z), zone = new Map(), hunt = [];
    const bell = (a, b, w) => { const d = Math.abs(a - b), dc = Math.min(d, 1 - d); return Math.exp(-dc * dc / (2 * w * w)); };
    for (let i = 0; i < s.MAX; i++) {
      const gw = s.meta[i * 4 + 3];
      if (!gw) continue;
      const b = (gw - 1) * GV * 8, fr = v => v - Math.floor(v);
      const zk = ((s.A[i * 4] / Z) | 0) * nz + ((s.A[i * 4 + 1] / Z) | 0);
      if (f16(s.genomes[b + 1]) >= 0.4) hunt.push([zk, learned(i), 0.05 + 0.45 / (1 + Math.exp(-f16(s.genomes[b + 29])))]);
      else { let h = zone.get(zk); if (!h) zone.set(zk, h = new Array(16).fill(0)); h[Math.min(15, (fr(0.5 * f16(s.genomes[b + 27])) * 16) | 0)]++; }
    }
    let locS = 0, gloS = 0, nl = 0;
    for (let k = 0; k < hunt.length; k += Math.max(1, (hunt.length / 3000) | 0)) {
      const [zk, im, w] = hunt[k], h = zone.get(zk);
      if (!h) continue;
      const tot = h.reduce((a, v) => a + v, 0);
      let lm = 0, gm = 0;
      for (let c = 0; c < 16; c++) { const m = bell((c + 0.5) / 16, im, w); lm += m * h[c] / tot; gm += m * sig[c] / Math.max(np, 1); }
      if (gm > 0) { locS += lm; gloS += gm; nl++; }
    }
    let H = 0, ov = 0, Hg = 0;
    sig.forEach((v, k) => { const p = v / Math.max(np, 1); if (p > 0) H -= p * Math.log(p); ov += Math.min(p, img[k] / Math.max(nh, 1)); });
    const n = np + nh;
    for (const c of gcount.values()) { const p = c / n; Hg -= p * Math.log(p); }
    return { tick: s.tick, n, hunters: +(nh / Math.max(n, 1)).toFixed(3), firmas: +Math.exp(H).toFixed(2), overlap: +(nh ? ov : 0).toFixed(2), width: +(sw / Math.max(nh, 1)).toFixed(2), local: nl ? +(locS / gloS).toFixed(2) : null, genomas: +Math.exp(Hg).toFixed(1), sig, img };
  }
  async function preyRun(cfg, opt) {
    opt = Object.assign({ seed: 1, size: 512, ticks: 8000, every: 2000, founders: 60, cellsPerFounder: 15 }, opt);
    const A = root.FSimApp, e = A.engine;
    A.state.running = false;
    while (e.inFlight) await e.device.queue.onSubmittedWorkDone();
    if (e.p.worldSize !== opt.size) await e.configure(opt.size);
    e.p = Object.assign({}, root.FSimGPU.GPU_DEFAULTS, { worldSize: opt.size, founders: opt.founders, cellsPerFounder: opt.cellsPerFounder }, cfg);
    A.reset(opt.seed);
    const rows = [];
    for (let t = 0; t < opt.ticks; t += opt.every) {
      await e.runTicks(Math.min(opt.every, opt.ticks - t), 32);
      rows.push(preyStats(await snapshot(e)));
    }
    return rows;
  }

  // ── Regiones ──────────────────────────────────────────────────────────────
  // Composición de estrategias en cada región (región dominante de la casilla de cada célula) y
  // diferencia entre regiones: media de la distancia de variación total entre sus composiciones
  // (0 = todas iguales, 1 = sin nada en común).
  const REGIONS = ['abierto', 'someras', 'fondo', 'fumarolas', 'arrecife'];
  async function readRegions(e) {
    const L = e.L, dev = e.device;
    while (e.inFlight) await dev.queue.onSubmittedWorkDone();
    const rb = dev.createBuffer({ size: 4 * L.FN * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = dev.createCommandEncoder();
    enc.copyBufferToBuffer(e.buffers.field, L.REGW * 4, rb, 0, 4 * L.FN * 4);
    dev.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const w = new Float32Array(rb.getMappedRange().slice(0));
    rb.unmap(); rb.destroy();
    const dom = new Uint8Array(L.FN);
    for (let k = 0; k < L.FN; k++) {
      const v = [Math.max(0, 1 - w[k] - w[L.FN + k] - w[2 * L.FN + k] - w[3 * L.FN + k]), w[k], w[L.FN + k], w[2 * L.FN + k], w[3 * L.FN + k]];
      let r = 0; for (let j = 1; j < 5; j++) if (v[j] > v[r]) r = j;
      dom[k] = r;
    }
    return dom;
  }
  async function regionStats(e) {
    const s = await snapshot(e), dom = await readRegions(e), GV = s.GV, FW = e.L.FW, fr = e.p.foodRes;
    const comp = REGIONS.map(() => [0, 0, 0, 0]), area = [0, 0, 0, 0, 0];
    for (const r of dom) area[r]++;
    for (let i = 0; i < s.MAX; i++) {
      const gw = s.meta[i * 4 + 3];
      if (!gw) continue;
      const b = (gw - 1) * GV * 8;
      let k = 3;
      if (f16(s.genomes[b + 1]) < 0.4) {
        const w = [24, 25, 26].map(j => Math.max(f16(s.genomes[b + j]), 0) + 0.02);
        k = w[0] >= w[1] && w[0] >= w[2] ? 0 : w[1] >= w[2] ? 1 : 2;
      }
      const x = Math.min(FW - 1, (s.A[i * 4] / fr) | 0), y = Math.min(FW - 1, (s.A[i * 4 + 1] / fr) | 0);
      comp[dom[y * FW + x]][k]++;
    }
    const tot = comp.map(c => c.reduce((a, b) => a + b, 0));
    const frac = comp.map((c, r) => c.map(v => v / Math.max(tot[r], 1)));
    let tv = 0, np = 0;
    for (let a = 0; a < 5; a++) for (let b = a + 1; b < 5; b++) {
      if (tot[a] < 50 || tot[b] < 50) continue;
      tv += 0.5 * frac[a].reduce((acc, v, j) => acc + Math.abs(v - frac[b][j]), 0); np++;
    }
    const totalArea = area.reduce((a, b) => a + b, 0);
    return {
      tick: s.tick, beta: np ? +(tv / np).toFixed(2) : null,
      regions: REGIONS.map((name, r) => `${name} (${Math.round(100 * area[r] / totalArea)} % del área, ${tot[r]} cél.): ${STRATS.map((k, j) => `${k} ${Math.round(100 * frac[r][j])}`).join(' ')}`),
    };
  }
  async function regionRun(cfg, opt) {
    opt = Object.assign({ seed: 1, size: 512, ticks: 8000, every: 4000, founders: 60, cellsPerFounder: 15 }, opt);
    const A = root.FSimApp, e = A.engine;
    A.state.running = false;
    while (e.inFlight) await e.device.queue.onSubmittedWorkDone();
    if (e.p.worldSize !== opt.size) await e.configure(opt.size);
    e.p = Object.assign({}, root.FSimGPU.GPU_DEFAULTS, { worldSize: opt.size, founders: opt.founders, cellsPerFounder: opt.cellsPerFounder }, cfg);
    A.reset(opt.seed);
    const rows = [];
    for (let t = 0; t < opt.ticks; t += opt.every) {
      await e.runTicks(Math.min(opt.every, opt.ticks - t), 32);
      rows.push(Object.assign(await regionStats(e), { niche: niche(await snapshot(e)) }));
    }
    return rows;
  }

  // ── Barreras: ¿divergen los linajes entre regiones? ─────────────────────────
  // Linajes: β de la composición por tono del genoma (16 clases; el tono se hereda y deriva despacio).
  // Genes: F_ST medio de 64 pesos de la red (varianza entre regiones / varianza total).
  async function lineageStats(e) {
    const s = await snapshot(e), dom = await readRegions(e), GV = s.GV, FW = e.L.FW, fr = e.p.foodRes;
    const NG = 64, G0 = 4 * 8;
    const hue = REGIONS.map(() => new Float64Array(16)), n = new Float64Array(5);
    const sum = REGIONS.map(() => new Float64Array(NG)), all = new Float64Array(NG), all2 = new Float64Array(NG);
    for (let i = 0; i < s.MAX; i++) {
      const gw = s.meta[i * 4 + 3];
      if (!gw) continue;
      const b = (gw - 1) * GV * 8;
      const x = Math.min(FW - 1, (s.A[i * 4] / fr) | 0), y = Math.min(FW - 1, (s.A[i * 4 + 1] / fr) | 0);
      const r = dom[y * FW + x];
      n[r]++;
      const h = f16(s.genomes[b]);
      hue[r][Math.min(15, Math.max(0, Math.floor((h - Math.floor(h)) * 16)))]++;
      for (let j = 0; j < NG; j++) { const v = f16(s.genomes[b + G0 + j]); sum[r][j] += v; all[j] += v; all2[j] += v * v; }
    }
    const ok = [0, 1, 2, 3, 4].filter(r => n[r] >= 50);
    let tv = 0, np = 0;
    for (const a of ok) for (const c of ok) if (a < c) {
      let d = 0; for (let k = 0; k < 16; k++) d += Math.abs(hue[a][k] / n[a] - hue[c][k] / n[c]);
      tv += d / 2; np++;
    }
    const N = ok.reduce((acc, r) => acc + n[r], 0);
    let fst = 0;
    for (let j = 0; j < NG; j++) {
      const mu = all[j] / N, vt = all2[j] / N - mu * mu;
      let vb = 0; for (const r of ok) vb += n[r] * (sum[r][j] / n[r] - mu) ** 2;
      fst += vt > 1e-9 ? vb / N / vt : 0;
    }
    return { tick: s.tick, betaLinajes: np ? +(tv / np).toFixed(2) : null, fst: +(fst / NG).toFixed(3) };
  }
  async function barrierRun(cfg, opt) {
    opt = Object.assign({ seed: 1, size: 512, ticks: 8000, every: 4000, founders: 60, cellsPerFounder: 15 }, opt);
    const A = root.FSimApp, e = A.engine;
    A.state.running = false;
    while (e.inFlight) await e.device.queue.onSubmittedWorkDone();
    if (e.p.worldSize !== opt.size) await e.configure(opt.size);
    e.p = Object.assign({}, root.FSimGPU.GPU_DEFAULTS, { worldSize: opt.size, founders: opt.founders, cellsPerFounder: opt.cellsPerFounder }, cfg);
    A.reset(opt.seed);
    const rows = [];
    for (let t = 0; t < opt.ticks; t += opt.every) {
      await e.runTicks(Math.min(opt.every, opt.ticks - t), 32);
      const rs = await regionStats(e);
      rows.push(Object.assign(await lineageStats(e), { beta: rs.beta, niche: niche(await snapshot(e)) }));
    }
    return rows;
  }

  // ── Organismos en regiones ─────────────────────────────────────────────────
  // Por región: células, fracción en organismos (≥ 30 células), cantidad y tamaño medio de los
  // organismos, porosidad media y estrategia principal de las células en organismos.
  async function orgRegionStats(e) {
    const s = await snapshot(e), dom = await readRegions(e), GV = s.GV, FW = e.L.FW, fr = e.p.foodRes;
    const a = analyze(s, { keepMorph: true });
    const R = REGIONS.map(() => ({ cells: 0, inOrg: 0, orgs: 0, por: 0, strat: [0, 0, 0, 0] }));
    const reg = (x, y) => dom[Math.min(FW - 1, (y / fr) | 0) * FW + Math.min(FW - 1, (x / fr) | 0)];
    for (let i = 0; i < s.MAX; i++) if (s.meta[i * 4 + 3]) R[reg(s.A[i * 4], s.A[i * 4 + 1])].cells++;
    for (const m of a.morph || []) {
      const r = R[reg(m.x, m.y)], b = m.g * GV * 8;
      r.orgs++; r.inOrg += m.n; r.por += m.por * m.n;
      let k = 3;
      if (f16(s.genomes[b + 1]) < 0.4) {
        const w = [24, 25, 26].map(j => Math.max(f16(s.genomes[b + j]), 0) + 0.02);
        k = w[0] >= w[1] && w[0] >= w[2] ? 0 : w[1] >= w[2] ? 1 : 2;
      }
      r.strat[k] += m.n;
    }
    return {
      tick: s.tick, n: a.n, fOrg: a.fOrg, orgs: a.orgs, nMorph: a.nMorph,
      regions: REGIONS.map((name, j) => {
        const r = R[j];
        return `${name}: ${r.cells} cél., ${Math.round(100 * r.inOrg / Math.max(r.cells, 1))} % en ${r.orgs} org. (media ${r.orgs ? Math.round(r.inOrg / r.orgs) : 0}), poros. ${r.inOrg ? (r.por / r.inOrg).toFixed(2) : '—'}, ${STRATS.map((k, q) => `${k} ${Math.round(100 * r.strat[q] / Math.max(r.inOrg, 1))}`).join(' ')}`;
      }),
      raw: R,
    };
  }
  async function orgRegionRun(cfg, opt) {
    opt = Object.assign({ seed: 1, size: 512, ticks: 8000, every: 4000, founders: 60 }, opt);
    const A = root.FSimApp, e = A.engine;
    A.state.running = false;
    while (e.inFlight) await e.device.queue.onSubmittedWorkDone();
    if (e.p.worldSize !== opt.size) await e.configure(opt.size);
    e.p = Object.assign({}, root.FSimGPU.GPU_DEFAULTS, { worldSize: opt.size, founders: opt.founders }, opt.cellsPerFounder ? { cellsPerFounder: opt.cellsPerFounder } : {}, cfg);
    A.reset(opt.seed);
    const rows = [];
    for (let t = 0; t < opt.ticks; t += opt.every) {
      await e.runTicks(Math.min(opt.every, opt.ticks - t), 32);
      rows.push(Object.assign(await orgRegionStats(e), { niche: niche(await snapshot(e)) }));
    }
    return rows;
  }

  const lab = { snapshot, analyze, trial, summarize, search, table, go, row, look, pickBases, compete, niche, nicheRun, nicheBatch, preyStats, preyRun, rareTest, regionStats, regionRun, lineageStats, barrierRun, orgRegionStats, orgRegionRun, FEATS, results: [], status: '' };
  root.FSimLab = lab;
})(window);
