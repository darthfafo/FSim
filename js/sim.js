/*
 * FSim — núcleo de la simulación (sin DOM).
 *
 * Cada célula es un punto con masa, energía y un genoma de 7 genes.
 * Ciclo de vida: moverse → alimentarse (del campo de nutrientes o de otras
 * células) → acumular energía → crecer → dividirse en dos (con mutación) → morir
 * (por hambre, vejez o depredación) devolviendo parte de su materia al medio.
 *
 * Funciona tanto en el navegador (window.FSim) como en Node (module.exports).
 */
(function (root) {
  'use strict';

  // ── Genoma ────────────────────────────────────────────────────────────────
  // Todos los genes se guardan normalizados en [0, 1] y se decodifican al usarse.
  const G = 7;
  const HUE = 0, SPEED = 1, SENSE = 2, COH = 3, DIV = 4, PRED = 5, WANDER = 6;

  const GENES = [
    { key: 'hue',      label: 'Linaje',        desc: 'Marcador neutro heredable; deriva poco a poco y define el color y quién es "pariente".' },
    { key: 'speed',    label: 'Velocidad',     desc: 'Velocidad máxima. Moverse rápido cuesta energía (∝ masa·v²).' },
    { key: 'sense',    label: 'Quimiotaxis',   desc: 'Cuánto sigue el gradiente de nutrientes y detecta depredadores. Tiene coste fijo.' },
    { key: 'cohesion', label: 'Cohesión',      desc: 'Atracción hacia parientes (forma colonias) o repulsión si es baja.' },
    { key: 'divMass',  label: 'Masa división', desc: 'Masa a la que se divide. Bajo: muchas crías pequeñas. Alto: pocas y grandes.' },
    { key: 'pred',     label: 'Depredación',   desc: 'Capacidad de comerse a células ajenas más pequeñas. Reduce la absorción de nutrientes.' },
    { key: 'wander',   label: 'Exploración',   desc: 'Peso del paseo aleatorio frente al movimiento dirigido.' },
  ];

  const decode = {
    speed:   g => SPEED_MIN + SPEED_RANGE * g,
    cohesion: g => -0.5 + 1.5 * g,
    divMass: g => 2 + 6 * g,
    wander:  g => 0.05 + 0.75 * g,
  };

  const RADIUS_K = 0.55; // radio = RADIUS_K · √masa
  const SPEED_MIN = 0.1, SPEED_RANGE = 0.8;

  const DEFAULTS = {
    width: 448,
    height: 448,
    maxCells: 60000,
    founders: 14,          // especies fundadoras
    cellsPerFounder: 60,
    foodRes: 4,            // unidades de mundo por celda de nutrientes
    foodCap: 1.6,          // nutrientes máximos por celda (antes de fertilidad/patrón)
    fertility: 1.0,        // multiplicador global (slider)
    regen: 0.02,           // velocidad de regeneración hacia la capacidad
    diffusion: 0.2,
    seasonAmp: 0.35,       // amplitud de las "estaciones"
    seasonPeriod: 5000,
    patchDrift: 1.0,       // velocidad a la que se desplazan las zonas fértiles
    mutation: 1.0,         // multiplicador de tasas de mutación (slider)
    perception: 7,         // radio de percepción de vecinos
    maxNeighbors: 14,
    uptake: 0.03,          // absorción por unidad de masa y tick
    foodYield: 1.0,
    growCost: 1.25,        // energía por unidad de masa creada
    cellCost: 0.006,       // coste fijo por célula (membrana) → favorece no ser diminuto
    basal: 0.0018,         // coste basal por unidad de masa
    divCost: 0.15,         // fracción de energía perdida al dividirse
    moveCost: 0.025,
    senseCost: 0.0012,
    predCost: 0.0012,
    predYield: 0.6,
    bite: 0.12,
    kinDist: 0.07,         // distancia de tono por debajo de la cual se es "pariente"
    maxAge: 1600,
    recycle: 0.5,          // fracción de la materia de un cadáver que vuelve al medio
    autoReseed: true,
    seed: 1,
  };

  // ── RNG reproducible ──────────────────────────────────────────────────────
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  class Simulation {
    constructor(opts) {
      this.p = Object.assign({}, DEFAULTS, opts || {});
      this.reset(this.p.seed);
    }

    // ── Inicialización ──────────────────────────────────────────────────────
    reset(seed) {
      const p = this.p;
      if (seed !== undefined) p.seed = seed;
      this.rand = mulberry32((p.seed >>> 0) || 1);
      this._spare = null;

      const W = (this.W = p.width), H = (this.H = p.height), M = (this.M = p.maxCells);

      this.x = new Float32Array(M);
      this.y = new Float32Array(M);
      this.vx = new Float32Array(M);
      this.vy = new Float32Array(M);
      this.head = new Float32Array(M);
      this.mass = new Float32Array(M);
      this.energy = new Float32Array(M);
      this.age = new Float32Array(M);
      this.gen = new Uint32Array(M);
      this.id = new Uint32Array(M);
      this.parent = new Uint32Array(M);
      this.dead = new Uint8Array(M);
      this.genome = new Float32Array(M * G);
      // Cachés por paso (contiguas → acceso rápido en el bucle de vecinos).
      this.rad = new Float32Array(M);
      this.hueA = new Float32Array(M);
      this.predA = new Float32Array(M);
      this.n = 0;
      this.nextId = 1;
      this.tick = 0;

      // Rejilla espacial (counting sort por cubeta) para buscar vecinos.
      this.NBX = Math.max(3, Math.floor(W / p.perception));
      this.NBY = Math.max(3, Math.floor(H / p.perception));
      this.invBinW = this.NBX / W;
      this.invBinH = this.NBY / H;
      this.binStart = new Int32Array(this.NBX * this.NBY + 1);
      this.binFill = new Int32Array(this.NBX * this.NBY);
      this.binOf = new Int32Array(M);
      this.sorted = new Int32Array(M);

      // Campo de nutrientes.
      this.FW = Math.ceil(W / p.foodRes);
      this.FH = Math.ceil(H / p.foodRes);
      const FN = this.FW * this.FH;
      this.food = new Float32Array(FN);
      this.cap = new Float32Array(FN);
      this.tmp = new Float32Array(FN);

      // Ondas planas periódicas en el toro → manchas fértiles que se desplazan.
      this.waves = [];
      for (let k = 0; k < 6; k++) {
        let nx = 0, ny = 0;
        while (nx === 0 && ny === 0) {
          nx = Math.floor(this.rand() * 7) - 3;
          ny = Math.floor(this.rand() * 7) - 3;
        }
        this.waves.push({
          kx: (2 * Math.PI * nx) / W,
          ky: (2 * Math.PI * ny) / H,
          ph: this.rand() * Math.PI * 2,
          w: (this.rand() - 0.5) * 0.0016,
          a: 0.6 + this.rand() * 0.6,
        });
      }
      this.updateCapacity();
      this.food.set(this.cap);

      // Contadores.
      this.totalBirths = 0;
      this.totalDeaths = 0;
      this.totalKills = 0;
      this.extinctAt = -1;

      this.seedFounders(p.founders, p.cellsPerFounder);
    }

    gauss() {
      if (this._spare !== null) { const s = this._spare; this._spare = null; return s; }
      let u = 0, v = 0;
      while (u === 0) u = this.rand();
      v = this.rand();
      const r = Math.sqrt(-2 * Math.log(u));
      this._spare = r * Math.sin(2 * Math.PI * v);
      return r * Math.cos(2 * Math.PI * v);
    }

    randomGenome(hue) {
      const g = new Float32Array(G);
      for (let k = 0; k < G; k++) g[k] = this.rand();
      g[HUE] = hue === undefined ? this.rand() : hue;
      // Al principio casi todos son "herbívoros"; la depredación tiene que evolucionar
      // (o aparecer en alguna especie fundadora).
      g[PRED] = this.rand() < 0.25 ? 0.35 + this.rand() * 0.4 : this.rand() * 0.15;
      return g;
    }

    seedFounders(count, per) {
      const step = 1 / count;
      const off = this.rand();
      for (let s = 0; s < count; s++) {
        const g = this.randomGenome((off + s * step + (this.rand() - 0.5) * step * 0.4) % 1);
        this.spawnCluster(this.rand() * this.W, this.rand() * this.H, per, g, 14);
      }
    }

    /** Planta un grupo de células con el genoma dado (o uno aleatorio). */
    spawnCluster(cx, cy, count, genome, spread) {
      const g = genome || this.randomGenome();
      spread = spread || 10;
      for (let i = 0; i < count && this.n < this.M; i++) {
        const c = this.n++;
        const a = this.rand() * Math.PI * 2, r = Math.sqrt(this.rand()) * spread;
        this.x[c] = this.wrapX(cx + Math.cos(a) * r);
        this.y[c] = this.wrapY(cy + Math.sin(a) * r);
        this.vx[c] = 0; this.vy[c] = 0;
        this.head[c] = this.rand() * Math.PI * 2;
        const dm = decode.divMass(g[DIV]);
        this.mass[c] = dm * (0.5 + this.rand() * 0.4);
        this.energy[c] = this.mass[c] * 0.8;
        this.age[c] = Math.floor(this.rand() * 200);
        this.gen[c] = 0;
        this.id[c] = this.nextId++;
        this.parent[c] = 0;
        this.dead[c] = 0;
        const o = c * G;
        for (let k = 0; k < G; k++) this.genome[o + k] = g[k];
        this.genome[o + HUE] = (g[HUE] + (this.rand() - 0.5) * 0.01 + 1) % 1;
      }
      return g;
    }

    wrapX(v) { const W = this.W; v %= W; if (v < 0) v += W; return v >= W ? 0 : v; }
    wrapY(v) { const H = this.H; v %= H; if (v < 0) v += H; return v >= H ? 0 : v; }

    season() {
      const p = this.p;
      return 1 + p.seasonAmp * Math.sin((2 * Math.PI * this.tick) / p.seasonPeriod);
    }

    updateCapacity() {
      const p = this.p, FW = this.FW, FH = this.FH, cap = this.cap, res = p.foodRes;
      const waves = this.waves, t = this.tick * p.patchDrift;
      const base = p.foodCap * p.fertility * this.season();
      let norm = 0;
      for (const w of waves) norm += w.a;
      norm = 1 / norm;
      for (let j = 0; j < FH; j++) {
        const wy = (j + 0.5) * res;
        for (let i = 0; i < FW; i++) {
          const wx = (i + 0.5) * res;
          let v = 0;
          for (let k = 0; k < waves.length; k++) {
            const w = waves[k];
            v += w.a * Math.sin(w.kx * wx + w.ky * wy + w.ph + w.w * t);
          }
          v = v * norm * 2.2;                // ~[-1.5, 1.5]
          let q = 0.5 + 0.5 * v;
          q = q < 0 ? 0 : q > 1 ? 1 : q;
          cap[j * FW + i] = base * (0.04 + 0.96 * q * q);
        }
      }
    }

    // ── Paso de simulación ──────────────────────────────────────────────────
    buildGrid() {
      const n = this.n, NBX = this.NBX, NBY = this.NBY;
      const start = this.binStart, fill = this.binFill, binOf = this.binOf, sorted = this.sorted;
      const x = this.x, y = this.y, ibw = this.invBinW, ibh = this.invBinH;
      const rad = this.rad, hueA = this.hueA, predA = this.predA, mass = this.mass, genome = this.genome;
      start.fill(0);
      for (let i = 0; i < n; i++) {
        rad[i] = RADIUS_K * Math.sqrt(mass[i]);
        hueA[i] = genome[i * G + HUE];
        predA[i] = genome[i * G + PRED];
        let bx = (x[i] * ibw) | 0, by = (y[i] * ibh) | 0;
        if (bx >= NBX) bx = NBX - 1;
        if (by >= NBY) by = NBY - 1;
        const b = by * NBX + bx;
        binOf[i] = b;
        start[b + 1]++;
      }
      const NB = NBX * NBY;
      for (let b = 0; b < NB; b++) start[b + 1] += start[b];
      for (let b = 0; b < NB; b++) fill[b] = start[b];
      for (let i = 0; i < n; i++) sorted[fill[binOf[i]]++] = i;
    }

    step() {
      const p = this.p, W = this.W, H = this.H, hw = W * 0.5, hh = H * 0.5;
      const x = this.x, y = this.y, vx = this.vx, vy = this.vy, head = this.head;
      const mass = this.mass, energy = this.energy, age = this.age, dead = this.dead;
      const genome = this.genome, gen = this.gen, id = this.id, parent = this.parent;
      const food = this.food, FW = this.FW, FH = this.FH, fr = 1 / p.foodRes;
      const NBX = this.NBX, NBY = this.NBY, start = this.binStart, sorted = this.sorted;
      const ibw = this.invBinW, ibh = this.invBinH;
      const R2 = p.perception * p.perception, MAXN = p.maxNeighbors;
      const kinDist = p.kinDist, bite = p.bite, predYield = p.predYield;
      const rand = this.rand, M = this.M;
      const rad = this.rad, hueA = this.hueA, predA = this.predA;

      let births = 0, deaths = 0, kills = 0;
      const n0 = this.n;
      this.buildGrid();

      for (let i = 0; i < n0; i++) {
        if (dead[i]) continue;
        const gi = i * G;
        const hueI = genome[gi];
        const spd = SPEED_MIN + SPEED_RANGE * genome[gi + SPEED];
        const sense = genome[gi + SENSE];
        const coh = -0.5 + 1.5 * genome[gi + COH];
        const divM = 2 + 6 * genome[gi + DIV];
        const pred = genome[gi + PRED];
        const wand = 0.05 + 0.75 * genome[gi + WANDER];

        let m = mass[i];
        const ri = RADIUS_K * Math.sqrt(m);
        const xi = x[i], yi = y[i];

        let sx = 0, sy = 0;      // separación (colisiones blandas)
        let kx = 0, ky = 0, kc = 0; // dirección media hacia parientes
        let hx = 0, hy = 0, hb = 1e9; // presa más cercana
        let fx = 0, fy = 0;      // huida de depredadores
        let gain = 0;            // energía obtenida por depredación

        let bx = (xi * ibw) | 0, by = (yi * ibh) | 0;
        if (bx >= NBX) bx = NBX - 1;
        if (by >= NBY) by = NBY - 1;
        let checked = 0;

        outer:
        for (let oy = -1; oy <= 1; oy++) {
          let yy = by + oy;
          if (yy < 0) yy += NBY; else if (yy >= NBY) yy -= NBY;
          for (let ox = -1; ox <= 1; ox++) {
            let xx = bx + ox;
            if (xx < 0) xx += NBX; else if (xx >= NBX) xx -= NBX;
            const b = yy * NBX + xx;
            const e = start[b + 1];
            for (let q = start[b]; q < e; q++) {
              const j = sorted[q];
              if (j === i || dead[j]) continue;
              let dx = x[j] - xi;
              if (dx > hw) dx -= W; else if (dx < -hw) dx += W;
              let dy = y[j] - yi;
              if (dy > hh) dy -= H; else if (dy < -hh) dy += H;
              const d2 = dx * dx + dy * dy;
              if (d2 > R2) continue;
              let hd = hueA[j] - hueI;
              if (hd < 0) hd = -hd;
              if (hd > 0.5) hd = 1 - hd;
              const kin = hd < kinDist;
              const mj = mass[j];
              const pj = predA[j];

              if (kin) {
                kx += dx; ky += dy; kc++;
              } else {
                if (pred > 0.1 && mj < m * 1.3 && d2 < hb) { hb = d2; hx = dx; hy = dy; }
                if (pj > pred + 0.1) { const w = (pj - pred) / (d2 + 1); fx -= dx * w; fy -= dy * w; }
              }

              const rr = ri + rad[j];
              if (d2 < rr * rr) {
                const d = Math.sqrt(d2) + 1e-6;
                const push = (rr - d) / d;
                sx -= dx * push; sy -= dy * push;
                // Depredación por contacto: solo a no-parientes más pequeños.
                if (!kin && pred > 0.1 && mj < m * 1.3) {
                  const att = pred - 0.7 * pj;
                  if (att > 0) {
                    let b2 = att * bite * m;
                    if (b2 > mj) b2 = mj;
                    const frac = b2 / mj;
                    const eT = energy[j] > 0 ? energy[j] * frac : 0;
                    gain += (b2 + eT) * predYield;
                    energy[j] -= eT;
                    const left = mj - b2;
                    mass[j] = left;
                    if (left < 0.35) {
                      gain += (left + (energy[j] > 0 ? energy[j] : 0)) * predYield;
                      mass[j] = 0; energy[j] = 0; dead[j] = 1;
                      kills++; deaths++;
                    }
                  }
                }
              }
              if (++checked >= MAXN) break outer;
            }
          }
        }

        // Gradiente local de nutrientes.
        let fxI = (xi * fr) | 0, fyI = (yi * fr) | 0;
        if (fxI >= FW) fxI = FW - 1;
        if (fyI >= FH) fyI = FH - 1;
        const fl = fxI > 0 ? fxI - 1 : FW - 1, frr = fxI < FW - 1 ? fxI + 1 : 0;
        const fu = fyI > 0 ? fyI - 1 : FH - 1, fd = fyI < FH - 1 ? fyI + 1 : 0;
        const row = fyI * FW;
        const gx = food[row + frr] - food[row + fl];
        const gy = food[fd * FW + fxI] - food[fu * FW + fxI];
        const gl = Math.sqrt(gx * gx + gy * gy);

        // Dirección deseada = suma ponderada de impulsos.
        let ax = 0, ay = 0;
        if (gl > 1e-4) { ax += (sense * gx) / gl; ay += (sense * gy) / gl; }
        if (kc > 0) {
          // Hacia el centro de masa de los parientes cercanos.
          const kl = Math.sqrt(kx * kx + ky * ky);
          if (kl > 1e-4) { const s = (coh * (kl < 2 ? kl * 0.5 : 1)) / kl; ax += kx * s; ay += ky * s; }
        }
        if (hb < 1e9) { const s = (pred * 1.6) / (Math.sqrt(hb) + 1e-6); ax += hx * s; ay += hy * s; }
        const flen = Math.sqrt(fx * fx + fy * fy);
        if (flen > 1e-5) { const s = ((0.3 + sense) * (flen < 0.5 ? flen * 2 : 1)) / flen; ax += fx * s; ay += fy * s; }
        let h = head[i] + (rand() - 0.5) * 0.7;
        head[i] = h;
        ax += Math.cos(h) * wand; ay += Math.sin(h) * wand;

        const al = Math.sqrt(ax * ax + ay * ay);
        let tvx = 0, tvy = 0;
        if (al > 1e-6) { const k = (spd * (al < 1 ? al : 1)) / al; tvx = ax * k; tvy = ay * k; }
        const nvx = vx[i] + (tvx - vx[i]) * 0.2;
        const nvy = vy[i] + (tvy - vy[i]) * 0.2;
        vx[i] = nvx; vy[i] = nvy;

        let nx = xi + nvx + sx * 0.3;
        let ny = yi + nvy + sy * 0.3;
        if (nx < 0) nx += W; else if (nx >= W) nx -= W;
        if (ny < 0) ny += H; else if (ny >= H) ny -= H;
        if (!(nx >= 0 && nx < W)) nx = 0;
        if (!(ny >= 0 && ny < H)) ny = 0;

        // Alimentación (los depredadores absorben peor del medio).
        const fi = row + fxI;
        const herb = 1 - pred;
        const want = p.uptake * m * herb * herb;
        const avail = food[fi];
        const take = avail < want ? avail : want;
        food[fi] = avail - take;
        let e = energy[i] + take * p.foodYield + gain;

        // Metabolismo.
        e -= p.cellCost + p.basal * m + p.moveCost * m * (nvx * nvx + nvy * nvy) + p.senseCost * sense + p.predCost * pred * m;

        // Crecimiento: el excedente de energía se convierte en masa.
        const reserve = 0.4 * m;
        if (e > reserve) {
          let dm = (e - reserve) * 0.1;
          const lim = 0.02 * m;
          if (dm > lim) dm = lim;
          m += dm;
          e -= dm * p.growCost;
        }

        const a = age[i] + 1;
        age[i] = a;
        const old = a > p.maxAge * 0.6 && rand() < 0.004 * Math.pow(a / p.maxAge, 4);

        if (e <= 0 || old || m < 0.35) {
          dead[i] = 1;
          food[fi] += (m + (e > 0 ? e : 0)) * p.recycle;
          deaths++;
          continue;
        }

        if (m >= divM && this.n < M) {
          // División binaria: la hija hereda el genoma con mutaciones.
          const c = this.n++;
          e *= 1 - p.divCost;
          const hm = m * 0.5, he = e * 0.5;
          const ang = rand() * Math.PI * 2;
          const off = RADIUS_K * Math.sqrt(hm);
          const cx = Math.cos(ang) * off, cy = Math.sin(ang) * off;
          x[c] = this.wrapX(nx + cx); y[c] = this.wrapY(ny + cy);
          nx = this.wrapX(nx - cx); ny = this.wrapY(ny - cy);
          vx[c] = nvx; vy[c] = nvy;
          head[c] = ang;
          mass[c] = hm; energy[c] = he; age[c] = 0;
          gen[c] = gen[i] + 1; id[c] = this.nextId++; parent[c] = id[i]; dead[c] = 0;
          this.mutate(i, c);
          m = hm; e = he; age[i] = 0; gen[i]++;
          births++;
        }

        x[i] = nx; y[i] = ny;
        mass[i] = m; energy[i] = e;
      }

      this.compact();
      this.updateFood();

      this.tick++;
      this.totalBirths += births;
      this.totalDeaths += deaths;
      this.totalKills += kills;
      this.lastBirths = births;
      this.lastDeaths = deaths;

      if (this.n === 0 && p.autoReseed) {
        if (this.extinctAt < 0) this.extinctAt = this.tick;
        else if (this.tick - this.extinctAt > 120) {
          this.seedFounders(p.founders, p.cellsPerFounder);
          this.extinctAt = -1;
        }
      }
    }

    mutate(src, dst) {
      const genome = this.genome, rand = this.rand, mr = this.p.mutation;
      const so = src * G, d = dst * G;
      for (let k = 0; k < G; k++) {
        let g = genome[so + k];
        if (k === HUE) {
          g += this.gauss() * 0.008 * mr;
          if (rand() < 0.004 * mr) g += this.gauss() * 0.2; // salto: nuevo "color"
          g -= Math.floor(g);
        } else if (rand() < 0.12 * mr) {
          g += this.gauss() * 0.06;
          g = g < 0 ? 0 : g > 1 ? 1 : g;
        }
        genome[d + k] = g;
      }
    }

    compact() {
      const n = this.n, dead = this.dead;
      const x = this.x, y = this.y, vx = this.vx, vy = this.vy, head = this.head;
      const mass = this.mass, energy = this.energy, age = this.age, gen = this.gen;
      const id = this.id, parent = this.parent, genome = this.genome;
      let w = 0;
      for (let r = 0; r < n; r++) {
        if (dead[r]) continue;
        if (w !== r) {
          x[w] = x[r]; y[w] = y[r]; vx[w] = vx[r]; vy[w] = vy[r]; head[w] = head[r];
          mass[w] = mass[r]; energy[w] = energy[r]; age[w] = age[r]; gen[w] = gen[r];
          id[w] = id[r]; parent[w] = parent[r]; dead[w] = 0;
          genome.copyWithin(w * G, r * G, r * G + G);
        }
        w++;
      }
      for (let r = w; r < n; r++) dead[r] = 0;
      this.n = w;
    }

    updateFood() {
      const p = this.p, food = this.food, cap = this.cap, N = food.length;
      const rg = p.regen;
      for (let k = 0; k < N; k++) {
        const f = food[k];
        food[k] = f + rg * (cap[k] - f);
      }
      if (this.tick % 4 === 0 && p.diffusion > 0) {
        const FW = this.FW, FH = this.FH, tmp = this.tmp, D = p.diffusion;
        for (let j = 0; j < FH; j++) {
          const up = (j > 0 ? j - 1 : FH - 1) * FW, dn = (j < FH - 1 ? j + 1 : 0) * FW, row = j * FW;
          for (let i = 0; i < FW; i++) {
            const l = i > 0 ? i - 1 : FW - 1, r = i < FW - 1 ? i + 1 : 0;
            const c = food[row + i];
            const avg = (food[row + l] + food[row + r] + food[up + i] + food[dn + i]) * 0.25;
            tmp[row + i] = c + D * (avg - c);
          }
        }
        food.set(tmp);
      }
      if (this.tick % 20 === 0) this.updateCapacity();
    }

    // ── Intervenciones del usuario ──────────────────────────────────────────
    addFood(cx, cy, radius, amount) {
      const p = this.p, FW = this.FW, FH = this.FH, res = p.foodRes;
      const r = Math.ceil(radius / res);
      const ci = Math.floor(cx / res), cj = Math.floor(cy / res);
      for (let dj = -r; dj <= r; dj++) {
        for (let di = -r; di <= r; di++) {
          const d = Math.sqrt(di * di + dj * dj);
          if (d > r) continue;
          const i = (ci + di + FW) % FW, j = (cj + dj + FH) % FH;
          this.food[j * FW + i] += amount * (1 - d / (r + 1));
        }
      }
    }

    killArea(cx, cy, radius) {
      const r2 = radius * radius, W = this.W, H = this.H;
      let k = 0;
      for (let i = 0; i < this.n; i++) {
        let dx = this.x[i] - cx, dy = this.y[i] - cy;
        if (dx > W / 2) dx -= W; else if (dx < -W / 2) dx += W;
        if (dy > H / 2) dy -= H; else if (dy < -H / 2) dy += H;
        if (dx * dx + dy * dy < r2) { this.dead[i] = 1; k++; }
      }
      this.compact();
      return k;
    }

    // ── Consultas ───────────────────────────────────────────────────────────
    nearest(cx, cy, maxDist) {
      let best = -1, bd = maxDist * maxDist;
      const W = this.W, H = this.H;
      for (let i = 0; i < this.n; i++) {
        let dx = this.x[i] - cx, dy = this.y[i] - cy;
        if (dx > W / 2) dx -= W; else if (dx < -W / 2) dx += W;
        if (dy > H / 2) dy -= H; else if (dy < -H / 2) dy += H;
        const d = dx * dx + dy * dy;
        if (d < bd) { bd = d; best = i; }
      }
      return best;
    }

    indexOfId(cid) {
      if (!cid) return -1;
      const id = this.id;
      for (let i = 0; i < this.n; i++) if (id[i] === cid) return i;
      return -1;
    }

    describe(i) {
      const o = i * G, g = this.genome;
      return {
        id: this.id[i], parent: this.parent[i], gen: this.gen[i], age: this.age[i],
        x: this.x[i], y: this.y[i], mass: this.mass[i], energy: this.energy[i],
        genes: Array.from(g.subarray(o, o + G)),
        speed: decode.speed(g[o + SPEED]),
        divMass: decode.divMass(g[o + DIV]),
      };
    }

    /** Resumen estadístico de la población (para gráficas). */
    sample(hueBins) {
      hueBins = hueBins || 48;
      const n = this.n, g = this.genome;
      const hist = new Float32Array(hueBins);
      const means = new Float64Array(G);
      let predators = 0, maxGen = 0, massSum = 0;
      let hx = 0, hy = 0;
      for (let i = 0; i < n; i++) {
        const o = i * G;
        const h = g[o];
        let b = (h * hueBins) | 0;
        if (b >= hueBins) b = hueBins - 1;
        hist[b]++;
        for (let k = 1; k < G; k++) means[k] += g[o + k];
        hx += Math.cos(h * 2 * Math.PI); hy += Math.sin(h * 2 * Math.PI);
        if (g[o + PRED] > 0.4) predators++;
        if (this.gen[i] > maxGen) maxGen = this.gen[i];
        massSum += this.mass[i];
      }
      if (n > 0) for (let k = 1; k < G; k++) means[k] /= n;
      let lineages = 0;
      for (let b = 0; b < hueBins; b++) {
        if (n > 0) hist[b] /= n;
        if (hist[b] > 0.01) lineages++;
      }
      let food = 0;
      for (let k = 0; k < this.food.length; k++) food += this.food[k];
      return {
        tick: this.tick, n, hist, means: Array.from(means),
        predators: n ? predators / n : 0, lineages, maxGen,
        meanMass: n ? massSum / n : 0, food,
        season: this.season(),
      };
    }
  }

  const api = { Simulation, GENES, G, HUE, SPEED, SENSE, COH, DIV, PRED, WANDER, DEFAULTS, decode, RADIUS_K };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.FSim = api;
})(typeof window !== 'undefined' ? window : globalThis);
