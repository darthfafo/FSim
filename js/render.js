/*
 * FSim — render del mundo.
 * Acumula color de forma aditiva en un búfer flotante (con estelas que se
 * desvanecen), aplica un mapeo tonal exponencial para el efecto de brillo
 * y escala el resultado al canvas visible con píxeles nítidos.
 */
(function (root) {
  'use strict';
  const { G, SPEED, SENSE, PRED, RADIUS_K } = root.FSim;

  function hsv(h, s, v) {
    const i = Math.floor(h * 6), f = h * 6 - i;
    const p = v * (1 - s), q = v * (1 - f * s), t = v * (1 - (1 - f) * s);
    switch (((i % 6) + 6) % 6) {
      case 0: return [v, t, p];
      case 1: return [q, v, p];
      case 2: return [p, v, t];
      case 3: return [p, q, v];
      case 4: return [t, p, v];
      default: return [v, p, q];
    }
  }

  const HUE_STEPS = 360;
  const HUE_LUT = new Float32Array(HUE_STEPS * 3);
  for (let k = 0; k < HUE_STEPS; k++) {
    const c = hsv(k / HUE_STEPS, 0.88, 1);
    HUE_LUT[k * 3] = c[0]; HUE_LUT[k * 3 + 1] = c[1]; HUE_LUT[k * 3 + 2] = c[2];
  }

  function hueColor(h) {
    let k = (h * HUE_STEPS) | 0;
    if (k >= HUE_STEPS) k = HUE_STEPS - 1;
    if (k < 0) k = 0;
    return [HUE_LUT[k * 3], HUE_LUT[k * 3 + 1], HUE_LUT[k * 3 + 2]];
  }

  const TONE_N = 2048, TONE_MAX = 6;
  const TONE = new Uint8Array(TONE_N);
  for (let k = 0; k < TONE_N; k++) {
    const x = (k / TONE_N) * TONE_MAX;
    TONE[k] = Math.round(255 * (1 - Math.exp(-x * 1.25)));
  }
  const TONE_SCALE = TONE_N / TONE_MAX;

  class WorldRenderer {
    constructor(canvas) {
      this.canvas = canvas;
      this.ctx = canvas.getContext('2d');
      this.opts = { colorMode: 'lineage', showFood: true, trails: true };
      this.view = { size: 1, ox: 0, oy: 0 };
      this.cursor = null; // {x, y, r} en coordenadas del mundo
    }

    attach(sim) {
      this.sim = sim;
      const W = sim.W, H = sim.H;
      if (!this.off || this.off.width !== W || this.off.height !== H) {
        this.off = document.createElement('canvas');
        this.off.width = W; this.off.height = H;
        this.octx = this.off.getContext('2d');
        this.img = this.octx.createImageData(W, H);
        this.buf = new Uint32Array(this.img.data.buffer);
        this.accR = new Float32Array(W * H);
        this.accG = new Float32Array(W * H);
        this.accB = new Float32Array(W * H);
      } else {
        this.accR.fill(0); this.accG.fill(0); this.accB.fill(0);
      }
      // Mapa píxel → celda de nutrientes.
      const res = sim.p.foodRes;
      this.colF = new Int32Array(W);
      for (let x = 0; x < W; x++) this.colF[x] = Math.min(sim.FW - 1, (x / res) | 0);
      this.rowF = new Int32Array(H);
      for (let y = 0; y < H; y++) this.rowF[y] = Math.min(sim.FH - 1, (y / res) | 0) * sim.FW;
    }

    resize(cssW, cssH) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      this.canvas.style.width = cssW + 'px';
      this.canvas.style.height = cssH + 'px';
      this.canvas.width = Math.round(cssW * dpr);
      this.canvas.height = Math.round(cssH * dpr);
      this.dpr = dpr;
      this.cssW = cssW; this.cssH = cssH;
    }

    /** Coordenadas de pantalla (clientX/Y) → mundo. */
    toWorld(clientX, clientY) {
      const r = this.canvas.getBoundingClientRect();
      return {
        x: ((clientX - r.left) / r.width) * this.sim.W,
        y: ((clientY - r.top) / r.height) * this.sim.H,
      };
    }

    render(selected) {
      const sim = this.sim, W = sim.W, H = sim.H, N = W * H;
      const aR = this.accR, aG = this.accG, aB = this.accB;
      const fade = this.opts.trails ? 0.6 : 0;
      if (fade === 0) { aR.fill(0); aG.fill(0); aB.fill(0); }
      else for (let k = 0; k < N; k++) { aR[k] *= fade; aG[k] *= fade; aB[k] *= fade; }

      const n = sim.n, x = sim.x, y = sim.y, mass = sim.mass, energy = sim.energy, g = sim.genome;
      const mode = this.opts.colorMode;
      for (let i = 0; i < n; i++) {
        const o = i * G, m = mass[i];
        let r, gg, b;
        if (mode === 'lineage') {
          let k = (g[o] * HUE_STEPS) | 0; if (k >= HUE_STEPS) k = HUE_STEPS - 1;
          r = HUE_LUT[k * 3]; gg = HUE_LUT[k * 3 + 1]; b = HUE_LUT[k * 3 + 2];
        } else if (mode === 'phenotype') {
          const pr = g[o + PRED];
          r = 0.08 + 0.92 * pr;
          gg = 0.08 + 0.92 * g[o + SENSE] * (1 - 0.7 * pr);
          b = 0.08 + 0.92 * g[o + SPEED];
        } else {
          let t = energy[i] / (0.8 * m); t = t < 0 ? 0 : t > 1 ? 1 : t;
          r = 0.35 + 0.65 * t; gg = 0.05 + 0.85 * t * t; b = 0.55 * (1 - t) + 0.1;
        }
        let et = energy[i] / m; et = et < 0 ? 0 : et > 1 ? 1 : et;
        const I = 0.7 + 0.5 * et;
        r *= I; gg *= I; b *= I;

        const px = x[i] | 0, py = y[i] | 0;
        const p = py * W + px;
        aR[p] += r; aG[p] += gg; aB[p] += b;
        // Halo en cruz (y diagonales si la célula es grande) → aspecto de mancha brillante.
        const rad = RADIUS_K * Math.sqrt(m);
        const s = rad > 1.1 ? 0.75 : 0.5;
        const xl = px > 0 ? -1 : W - 1, xr = px < W - 1 ? 1 : 1 - W;
        const yu = py > 0 ? -W : N - W, yd = py < H - 1 ? W : W - N;
        const rs = r * s, gs = gg * s, bs = b * s;
        let q = p + xl; aR[q] += rs; aG[q] += gs; aB[q] += bs;
        q = p + xr; aR[q] += rs; aG[q] += gs; aB[q] += bs;
        q = p + yu; aR[q] += rs; aG[q] += gs; aB[q] += bs;
        q = p + yd; aR[q] += rs; aG[q] += gs; aB[q] += bs;
        if (rad > 0.9) {
          const d = s * 0.45, rd = r * d, gd = gg * d, bd = b * d;
          q = p + xl + yu; aR[q] += rd; aG[q] += gd; aB[q] += bd;
          q = p + xr + yu; aR[q] += rd; aG[q] += gd; aB[q] += bd;
          q = p + xl + yd; aR[q] += rd; aG[q] += gd; aB[q] += bd;
          q = p + xr + yd; aR[q] += rd; aG[q] += gd; aB[q] += bd;
        }
      }

      // Composición: fondo de nutrientes + células, con mapeo tonal.
      const buf = this.buf, food = sim.food, colF = this.colF, rowF = this.rowF;
      const showFood = this.opts.showFood;
      const fScale = 1 / (sim.p.foodCap * Math.max(0.3, sim.p.fertility) * (1 + sim.p.seasonAmp));
      let p = 0;
      for (let yy = 0; yy < H; yy++) {
        const rowOff = rowF[yy];
        for (let xx = 0; xx < W; xx++, p++) {
          let r = aR[p], gg = aG[p], b = aB[p];
          if (showFood) {
            let v = food[rowOff + colF[xx]] * fScale;
            if (v > 1.2) v = 1.2;
            r += v * 0.04; gg += v * 0.13; b += v * 0.11;
          }
          let ir = (r * TONE_SCALE) | 0; if (ir >= TONE_N) ir = TONE_N - 1;
          let ig = (gg * TONE_SCALE) | 0; if (ig >= TONE_N) ig = TONE_N - 1;
          let ib = (b * TONE_SCALE) | 0; if (ib >= TONE_N) ib = TONE_N - 1;
          buf[p] = 0xff000000 | (TONE[ib] << 16) | (TONE[ig] << 8) | TONE[ir];
        }
      }
      this.octx.putImageData(this.img, 0, 0);

      const ctx = this.ctx, cw = this.canvas.width, ch = this.canvas.height;
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(this.off, 0, 0, cw, ch);

      const sx = cw / W, sy = ch / H;
      if (selected >= 0) {
        const cx = x[selected] * sx, cy = y[selected] * sy;
        const rr = Math.max(9 * this.dpr, RADIUS_K * Math.sqrt(mass[selected]) * sx * 3);
        ctx.strokeStyle = 'rgba(255,255,255,0.9)';
        ctx.lineWidth = 1.5 * this.dpr;
        ctx.beginPath(); ctx.arc(cx, cy, rr, 0, Math.PI * 2); ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(cx + rr, cy); ctx.lineTo(cx + rr + 8 * this.dpr, cy);
        ctx.moveTo(cx - rr, cy); ctx.lineTo(cx - rr - 8 * this.dpr, cy);
        ctx.moveTo(cx, cy + rr); ctx.lineTo(cx, cy + rr + 8 * this.dpr);
        ctx.moveTo(cx, cy - rr); ctx.lineTo(cx, cy - rr - 8 * this.dpr);
        ctx.stroke();
      }
      if (this.cursor) {
        ctx.strokeStyle = this.cursor.color || 'rgba(255,255,255,0.45)';
        ctx.lineWidth = 1 * this.dpr;
        ctx.setLineDash([4 * this.dpr, 4 * this.dpr]);
        ctx.beginPath();
        ctx.arc(this.cursor.x * sx, this.cursor.y * sy, this.cursor.r * sx, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }
  }

  root.FSimRender = { WorldRenderer, hueColor, hsv };
})(window);
