/*
 * FSim — gráficas del panel.
 *
 * Reglas (guía de visualización): tinta de texto fija (nunca el color de la serie),
 * líneas de 2 px, áreas como velo (~15 %), rejilla en línea fina sólida, una sola
 * escala por eje, leyenda con ≥ 2 series, y capa de lectura (cruz o punto más
 * cercano + tooltip) en todas. Los colores de linaje son el propio dato (el tono
 * heredado que también pinta el mundo), por eso se usan tal cual.
 */
(function (root) {
  'use strict';
  const { GENES } = root.FSim;
  const { hueColor } = root.FSimRender;

  const INK = {
    primary: '#f0efec', secondary: '#c3c2b7', muted: '#898781',
    grid: '#262a33', base: '#3a3f4a', surface: '#12141a',
  };
  const SERIES = { prey: '#3987e5', pred: '#d95926' };
  const MONO = 'ui-monospace, SFMono-Regular, Menlo, monospace';
  const SANS = 'system-ui, -apple-system, "Segoe UI", sans-serif';

  // Rampa secuencial azul (una sola tonalidad): cerca de cero se funde con la superficie.
  const RAMP = (() => {
    const stops = [[0, '#12141a'], [0.18, '#104281'], [0.45, '#256abf'], [0.7, '#5598e7'], [1, '#cde2fb']];
    const hex = h => [1, 3, 5].map(k => parseInt(h.slice(k, k + 2), 16));
    const lut = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      let k = 0;
      while (k < stops.length - 2 && t > stops[k + 1][0]) k++;
      const [t0, c0] = stops[k], [t1, c1] = stops[k + 1];
      const u = (t - t0) / (t1 - t0), a = hex(c0), b = hex(c1);
      for (let c = 0; c < 3; c++) lut[i * 3 + c] = a[c] + (b[c] - a[c]) * u;
    }
    return lut;
  })();

  const hueCss = (h, a) => {
    const c = hueColor(h);
    return `rgba(${(c[0] * 255) | 0},${(c[1] * 255) | 0},${(c[2] * 255) | 0},${a == null ? 1 : a})`;
  };

  const fmt = n => Math.round(n).toLocaleString('es-ES');
  function fmtCompact(n) {
    const a = Math.abs(n);
    if (a < 10000) return Math.round(n).toLocaleString('es-ES');
    if (a < 1e6) return (n / 1e3).toFixed(a < 1e5 ? 1 : 0).replace('.', ',') + ' K';
    return (n / 1e6).toFixed(2).replace('.', ',') + ' M';
  }
  function niceMax(v) {
    if (v <= 0) return 1;
    const p = Math.pow(10, Math.floor(Math.log10(v)));
    for (const m of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) if (m * p >= v) return m * p;
    return 10 * p;
  }

  // ── Tooltip compartido ────────────────────────────────────────────────────
  const tip = document.createElement('div');
  tip.className = 'viz-tip';
  tip.hidden = true;
  document.body.appendChild(tip);
  /** rows: [{ value, label, color?, swatch? }] — valor primero, etiqueta después. */
  function showTip(clientX, clientY, title, rows) {
    tip.replaceChildren();
    if (title) {
      const t = document.createElement('div');
      t.className = 'viz-tip-title';
      t.textContent = title;
      tip.appendChild(t);
    }
    for (const r of rows) {
      const row = document.createElement('div');
      row.className = 'viz-tip-row';
      if (r.color) {
        const k = document.createElement('span');
        k.className = r.swatch ? 'viz-swatch' : 'viz-key';
        k.style.background = r.color;
        row.appendChild(k);
      }
      const v = document.createElement('strong');
      v.textContent = r.value;
      row.appendChild(v);
      const l = document.createElement('span');
      l.textContent = r.label;
      row.appendChild(l);
      tip.appendChild(row);
    }
    tip.hidden = false;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    let x = clientX + 14, y = clientY + 12;
    if (x + w > window.innerWidth - 6) x = clientX - w - 14;
    if (y + h > window.innerHeight - 6) y = clientY - h - 12;
    tip.style.transform = `translate(${Math.max(4, x)}px, ${Math.max(4, y)}px)`;
  }
  function hideTip() { tip.hidden = true; }
  // Con el dedo no hay «pasar por encima»: un toque fija la lectura hasta tocar otra cosa.
  const touchClears = [];
  document.addEventListener('pointerdown', e => {
    if (e.pointerType === 'mouse') return;
    for (const f of touchClears) f(e.target);
    if (!(e.target instanceof HTMLCanvasElement && e.target.closest('.chart, #sparks'))) hideTip();
  });

  // ── Base ──────────────────────────────────────────────────────────────────
  class Chart {
    constructor(canvas, cssH) {
      this.canvas = canvas;
      this.cssH = cssH;
      this.hover = null;
      const at = e => {
        const r = canvas.getBoundingClientRect();
        this.hover = { x: e.clientX - r.left, y: e.clientY - r.top, cx: e.clientX, cy: e.clientY };
        this.draw();
      };
      canvas.addEventListener('pointermove', at);
      canvas.addEventListener('pointerdown', at);
      canvas.addEventListener('pointerleave', e => { if (e.pointerType !== 'mouse') return; this.hover = null; hideTip(); this.draw(); });
      touchClears.push(t => { if (t !== canvas && this.hover) { this.hover = null; this.draw(); } });
      this.resize();
    }
    resize() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cssW = this.canvas.parentElement.clientWidth || 300;
      this.canvas.style.width = cssW + 'px';
      this.canvas.style.height = this.cssH + 'px';
      this.canvas.width = Math.round(cssW * dpr);
      this.canvas.height = Math.round(this.cssH * dpr);
      this.dpr = dpr;
      this.w = cssW;
      this.h = this.cssH;
      this.draw();
    }
    ctx2d() {
      const ctx = this.canvas.getContext('2d');
      ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      ctx.clearRect(0, 0, this.w, this.h);
      return ctx;
    }
    hairline(ctx, x0, y0, x1, y1, color) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(Math.round(x0) + 0.5, Math.round(y0) + 0.5);
      ctx.lineTo(Math.round(x1) + 0.5, Math.round(y1) + 0.5);
      ctx.stroke();
    }
    text(ctx, s, x, y, align, base, color, size) {
      ctx.fillStyle = color || INK.muted;
      ctx.font = `${size || 10}px ${MONO}`;
      ctx.textAlign = align || 'left';
      ctx.textBaseline = base || 'alphabetic';
      ctx.fillText(s, x, y);
    }
    dot(ctx, x, y, color) {
      ctx.beginPath();
      ctx.arc(x, y, 4, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = INK.surface;
      ctx.stroke();
    }
  }

  // ── Población (área apilada) ──────────────────────────────────────────────
  class PopulationChart extends Chart {
    constructor(canvas, cssH, max) {
      super(canvas, cssH);
      this.max = max || 300;
      this.clear();
    }
    clear() { this.t = []; this.prey = []; this.pred = []; this.draw(); }
    push(s) {
      this.t.push(s.tick);
      this.pred.push(s.n * s.predators);
      this.prey.push(s.n * (1 - s.predators));
      if (this.t.length > this.max) { this.t.shift(); this.prey.shift(); this.pred.shift(); }
      this.draw();
    }
    draw() {
      if (!this.t) return;
      const ctx = this.ctx2d(), N = this.t.length;
      const L = 40, R = 6, T = 6, B = 16, pw = this.w - L - R, ph = this.h - T - B;
      let top = 0;
      for (let k = 0; k < N; k++) top = Math.max(top, this.prey[k] + this.pred[k]);
      const ymax = niceMax(top * 1.05);
      const X = k => L + (N <= 1 ? pw : (k / (N - 1)) * pw);
      const Y = v => T + ph - (v / ymax) * ph;
      for (const f of [0, 0.5, 1]) {
        this.hairline(ctx, L, Y(ymax * f), L + pw, Y(ymax * f), f === 0 ? INK.base : INK.grid);
        this.text(ctx, fmtCompact(ymax * f), L - 6, Y(ymax * f), 'right', 'middle');
      }
      if (N < 2) { this.text(ctx, 'Esperando datos…', L + pw / 2, T + ph / 2, 'center', 'middle'); return; }
      this.text(ctx, `t ${fmtCompact(this.t[0])}`, L, this.h - 3, 'left');
      this.text(ctx, `t ${fmtCompact(this.t[N - 1])}`, L + pw, this.h - 3, 'right');

      const area = (lo, hi, color) => {
        ctx.beginPath();
        for (let k = 0; k < N; k++) ctx[k ? 'lineTo' : 'moveTo'](X(k), Y(hi(k)));
        for (let k = N - 1; k >= 0; k--) ctx.lineTo(X(k), Y(lo(k)));
        ctx.closePath();
        ctx.fillStyle = color;
        ctx.fill();
      };
      const line = (f, color) => {
        ctx.beginPath();
        for (let k = 0; k < N; k++) ctx[k ? 'lineTo' : 'moveTo'](X(k), Y(f(k)));
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.lineJoin = ctx.lineCap = 'round';
        ctx.stroke();
      };
      const prey = k => this.prey[k], tot = k => this.prey[k] + this.pred[k];
      area(() => 0, prey, 'rgba(57,135,229,0.16)');
      area(prey, tot, 'rgba(217,89,38,0.18)');
      line(prey, SERIES.prey);
      line(tot, SERIES.pred);

      if (this.hover && this.hover.x >= L - 4) {
        const k = Math.max(0, Math.min(N - 1, Math.round(((this.hover.x - L) / pw) * (N - 1))));
        this.hairline(ctx, X(k), T, X(k), T + ph, INK.secondary);
        this.dot(ctx, X(k), Y(prey(k)), SERIES.prey);
        this.dot(ctx, X(k), Y(tot(k)), SERIES.pred);
        showTip(this.hover.cx, this.hover.cy, `tick ${fmt(this.t[k])}`, [
          { value: fmt(this.pred[k]), label: 'depredadoras', color: SERIES.pred },
          { value: fmt(this.prey[k]), label: 'herbívoras', color: SERIES.prey },
          { value: fmt(tot(k)), label: 'total' },
        ]);
      }
    }
  }

  // ── Ciclo depredador–presa (espacio de fases) ─────────────────────────────
  class PhaseChart extends Chart {
    constructor(canvas, cssH, max) {
      super(canvas, cssH);
      this.max = max || 300;
      this.clear();
    }
    clear() { this.t = []; this.x = []; this.y = []; this.draw(); }
    push(s) {
      this.t.push(s.tick);
      this.x.push(s.n * (1 - s.predators));
      this.y.push(s.n * s.predators);
      if (this.t.length > this.max) { this.t.shift(); this.x.shift(); this.y.shift(); }
      this.draw();
    }
    draw() {
      if (!this.t) return;
      const ctx = this.ctx2d(), N = this.t.length;
      const L = 40, R = 10, T = 8, B = 18, pw = this.w - L - R, ph = this.h - T - B;
      let mx = 0, my = 0;
      for (let k = 0; k < N; k++) { mx = Math.max(mx, this.x[k]); my = Math.max(my, this.y[k]); }
      mx = niceMax(mx * 1.05); my = niceMax(my * 1.05);
      const X = v => L + (v / mx) * pw, Y = v => T + ph - (v / my) * ph;
      this.hairline(ctx, L, T + ph, L + pw, T + ph, INK.base);
      this.hairline(ctx, L, T, L, T + ph, INK.base);
      this.hairline(ctx, L, Y(my / 2), L + pw, Y(my / 2), INK.grid);
      this.hairline(ctx, X(mx / 2), T, X(mx / 2), T + ph, INK.grid);
      this.text(ctx, fmtCompact(my), L - 6, T + 4, 'right', 'middle');
      this.text(ctx, '0', L - 6, T + ph, 'right', 'middle');
      this.text(ctx, fmtCompact(mx), L + pw, this.h - 4, 'right');
      this.text(ctx, 'herbívoras →', L + pw / 2, this.h - 4, 'center');
      ctx.save();
      ctx.translate(11, T + ph / 2);
      ctx.rotate(-Math.PI / 2);
      this.text(ctx, 'depredadoras →', 0, 0, 'center', 'middle');
      ctx.restore();
      if (N < 2) { this.text(ctx, 'Esperando datos…', L + pw / 2, T + ph / 2, 'center', 'middle'); return; }
      // Trayectoria: el tramo antiguo se desvanece, el reciente es sólido.
      ctx.lineWidth = 2;
      ctx.lineJoin = ctx.lineCap = 'round';
      for (let k = 1; k < N; k++) {
        ctx.strokeStyle = `rgba(57,135,229,${(0.08 + 0.92 * (k / (N - 1)) ** 1.5).toFixed(3)})`;
        ctx.beginPath();
        ctx.moveTo(X(this.x[k - 1]), Y(this.y[k - 1]));
        ctx.lineTo(X(this.x[k]), Y(this.y[k]));
        ctx.stroke();
      }
      const ex = X(this.x[N - 1]), ey = Y(this.y[N - 1]);
      this.dot(ctx, ex, ey, SERIES.prey);
      this.text(ctx, 'ahora', ex + 7, ey - 6, ex > L + pw - 40 ? 'right' : 'left', 'alphabetic', INK.secondary);
      if (this.hover) {
        let best = -1, bd = 24 * 24;
        for (let k = 0; k < N; k++) {
          const dx = X(this.x[k]) - this.hover.x, dy = Y(this.y[k]) - this.hover.y, d = dx * dx + dy * dy;
          if (d < bd) { bd = d; best = k; }
        }
        if (best >= 0) {
          this.dot(ctx, X(this.x[best]), Y(this.y[best]), INK.primary);
          showTip(this.hover.cx, this.hover.cy, `tick ${fmt(this.t[best])}`, [
            { value: fmt(this.y[best]), label: 'depredadoras', color: SERIES.pred },
            { value: fmt(this.x[best]), label: 'herbívoras', color: SERIES.prey },
          ]);
        } else hideTip();
      }
    }
  }

  // ── Muller: proporción de cada linaje en el tiempo ────────────────────────
  class MullerChart extends Chart {
    constructor(canvas, cssH, bins) {
      super(canvas, cssH);
      this.bins = bins || 48;
      this.max = 240;
      this.colors = Array.from({ length: this.bins }, (_, b) => hueCss((b + 0.5) / this.bins));
      this.clear();
    }
    clear() { this.cols = []; this.t = []; this.draw(); }
    push(hist, tick) {
      this.cols.push(Float32Array.from(hist));
      this.t.push(tick);
      if (this.cols.length > this.max) { this.cols.shift(); this.t.shift(); }
      this.draw();
    }
    draw() {
      if (!this.cols) return;
      const ctx = this.ctx2d(), N = this.cols.length, w = this.w, h = this.h;
      ctx.fillStyle = INK.surface;
      ctx.fillRect(0, 0, w, h);
      if (!N) return;
      // El tiempo se estira al ancho disponible mientras el historial es corto.
      const cw = w / Math.max(N, 30), x0 = w - N * cw;
      for (let k = 0; k < N; k++) {
        const col = this.cols[k];
        let yb = h;
        for (let b = 0; b < this.bins; b++) {
          const v = col[b];
          if (v <= 0) continue;
          const hh = v * h;
          ctx.fillStyle = this.colors[b];
          ctx.fillRect(x0 + k * cw, yb - hh, cw + 0.6, hh + 0.6);
          yb -= hh;
        }
      }
      if (this.hover && this.hover.x >= x0) {
        const k = Math.min(N - 1, Math.floor((this.hover.x - x0) / cw));
        this.hairline(ctx, x0 + (k + 0.5) * cw, 0, x0 + (k + 0.5) * cw, h, INK.primary);
        const col = this.cols[k];
        const top = Array.from(col, (v, b) => [v, b]).sort((a, b) => b[0] - a[0]).slice(0, 4).filter(e => e[0] > 0);
        showTip(this.hover.cx, this.hover.cy, `tick ${fmt(this.t[k])} · linajes principales`,
          top.map(([v, b]) => ({ value: (v * 100).toFixed(1).replace('.', ',') + ' %', label: `tono ${Math.round(((b + 0.5) / this.bins) * 360)}°`, color: this.colors[b], swatch: true })));
      }
    }
  }

  // ── Distribución de un rasgo en el tiempo (quimógrafo) ────────────────────
  class KymoChart extends Chart {
    constructor(canvas, cssH) {
      super(canvas, cssH);
      this.bins = 40;
      this.max = 200;
      this.trait = 1;
      this.traits = GENES;
      this.clear();
    }
    clear() { this.cols = []; this.draw(); }
    /** Calcula, para cada rasgo, el histograma de la muestra (40 clases entre 0 y 1). */
    push(sample, tick) {
      const { data, count, stride } = sample;
      if (!count) return;
      const nt = Math.min(stride, 12), nb = this.bins;
      const H = new Float32Array(nt * nb);
      const mean = new Float32Array(nt);
      for (let i = 0; i < count; i++) {
        for (let k = 1; k < nt; k++) {
          let v = data[i * stride + k];
          v = v < 0 ? 0 : v > 1 ? 1 : v;
          H[k * nb + Math.min(nb - 1, (v * nb) | 0)]++;
          mean[k] += v;
        }
      }
      for (let k = 1; k < nt; k++) mean[k] /= count;
      this.cols.push({ tick, H, mean, count, nt });
      if (this.cols.length > this.max) this.cols.shift();
      this.draw();
    }
    quantile(col, k, q) {
      const nb = this.bins;
      let acc = 0;
      for (let b = 0; b < nb; b++) {
        acc += col.H[k * nb + b];
        if (acc >= q * col.count) return (b + 0.5) / nb;
      }
      return 1;
    }
    draw() {
      if (!this.cols) return;
      const ctx = this.ctx2d(), N = this.cols.length, nb = this.bins, k = this.trait;
      const L = 36, R = 6, T = 4, B = 4, pw = this.w - L - R, ph = this.h - T - B;
      ctx.fillStyle = INK.surface;
      ctx.fillRect(L, T, pw, ph);
      const t = this.traits[k] || { label: '' };
      const f = v => (t.fmt ? t.fmt(v) : v.toFixed(2));
      this.text(ctx, f(1), L - 5, T + 6, 'right', 'middle');
      this.text(ctx, f(0), L - 5, T + ph - 2, 'right', 'middle');
      if (!N) { this.text(ctx, 'Esperando muestras…', L + pw / 2, T + ph / 2, 'center', 'middle'); return; }
      // Mapa de densidad: cada columna es un instante; brillo = fracción de células.
      const cols = Math.max(N, 30);
      if (!this.img || this.img.width !== cols || this.img.height !== nb) {
        this.off = document.createElement('canvas');
        this.off.width = cols; this.off.height = nb;
        this.img = this.off.getContext('2d').createImageData(cols, nb);
      }
      const px = this.img.data;
      px.fill(0);
      const x0 = cols - N;
      for (let c = 0; c < N; c++) {
        const col = this.cols[c];
        if (k >= col.nt) continue;
        let mx = 0;
        for (let b = 0; b < nb; b++) mx = Math.max(mx, col.H[k * nb + b]);
        for (let b = 0; b < nb; b++) {
          const v = mx ? Math.sqrt(col.H[k * nb + b] / mx) : 0;
          const li = Math.round(v * 255) * 3, o = ((nb - 1 - b) * cols + x0 + c) * 4;
          px[o] = RAMP[li]; px[o + 1] = RAMP[li + 1]; px[o + 2] = RAMP[li + 2]; px[o + 3] = 255;
        }
      }
      this.off.getContext('2d').putImageData(this.img, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(this.off, L, T, pw, ph);
      // Media como anotación fina.
      const cw = pw / cols, X = c => L + (x0 + c + 0.5) * cw, Y = v => T + ph - v * ph;
      ctx.beginPath();
      for (let c = 0; c < N; c++) ctx[c ? 'lineTo' : 'moveTo'](X(c), Y(this.cols[c].mean[k] || 0));
      ctx.strokeStyle = 'rgba(240,239,236,0.75)';
      ctx.lineWidth = 1.5;
      ctx.stroke();
      if (this.hover && this.hover.x >= L) {
        const c = Math.max(0, Math.min(N - 1, Math.floor((this.hover.x - L) / cw) - x0));
        this.hairline(ctx, X(c), T, X(c), T + ph, INK.secondary);
        const col = this.cols[c];
        showTip(this.hover.cx, this.hover.cy, `${t.label} · tick ${fmt(col.tick)}`, [
          { value: f(col.mean[k] || 0), label: 'media' },
          { value: `${f(this.quantile(col, k, 0.1))} – ${f(this.quantile(col, k, 0.9))}`, label: '80 % central' },
        ]);
      }
    }
  }

  // ── Medias de rasgos: minigráficas sincronizadas ──────────────────────────
  class TraitSparks {
    constructor(container, max) {
      this.el = container;
      this.max = max || 240;
      this.hoverIdx = null;
      this.setTraits(GENES);
    }
    setTraits(traits) {
      this.traits = traits;
      this.el.replaceChildren();
      this.rows = [];
      for (let k = 1; k < traits.length; k++) {
        const name = document.createElement('span');
        name.className = 'spark-name';
        name.textContent = traits[k].label;
        name.title = traits[k].desc || '';
        const c = document.createElement('canvas');
        c.className = 'spark';
        const v = document.createElement('span');
        v.className = 'spark-val';
        this.el.append(name, c, v);
        const at = e => {
          const r = c.getBoundingClientRect();
          const N = this.t.length;
          this.hoverIdx = Math.max(0, Math.min(N - 1, Math.round(((e.clientX - r.left) / r.width) * (N - 1))));
          this.draw();
          if (N) showTip(e.clientX, e.clientY, `tick ${fmt(this.t[this.hoverIdx])}`,
            [{ value: this.fmtV(k, this.hist[k][this.hoverIdx]), label: traits[k].label }]);
        };
        c.addEventListener('pointermove', at);
        c.addEventListener('pointerdown', at);
        c.addEventListener('pointerleave', e => { if (e.pointerType !== 'mouse') return; this.hoverIdx = null; hideTip(); this.draw(); });
        touchClears.push(t => { if (t.className !== 'spark' && this.hoverIdx != null) { this.hoverIdx = null; this.draw(); } });
        this.rows.push({ k, c, v });
      }
      this.clear();
    }
    fmtV(k, v) { const t = this.traits[k]; return v == null ? '—' : t.fmt ? t.fmt(v) : v.toFixed(2); }
    clear() { this.t = []; this.hist = this.traits.map(() => []); this.draw(); }
    push(s) {
      this.t.push(s.tick);
      for (let k = 1; k < this.traits.length; k++) this.hist[k].push(s.means[k] || 0);
      if (this.t.length > this.max) { this.t.shift(); for (const h of this.hist) h.shift(); }
      this.draw();
    }
    resize() { this.draw(); }
    draw() {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      for (const { k, c, v } of this.rows) {
        const w = c.clientWidth || 120, h = 22;
        if (c.width !== Math.round(w * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
        const ctx = c.getContext('2d');
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, w, h);
        const d = this.hist[k], N = d.length;
        v.textContent = this.fmtV(k, this.hoverIdx != null ? d[this.hoverIdx] : d[N - 1]);
        if (N < 2) continue;
        let lo = Infinity, hi = -Infinity;
        for (const x of d) { lo = Math.min(lo, x); hi = Math.max(hi, x); }
        const pad = Math.max(0.02, (hi - lo) * 0.15);
        lo -= pad; hi += pad;
        const X = i => 2 + (i / (N - 1)) * (w - 6), Y = x => h - 3 - ((x - lo) / (hi - lo)) * (h - 6);
        ctx.beginPath();
        for (let i = 0; i < N; i++) ctx[i ? 'lineTo' : 'moveTo'](X(i), Y(d[i]));
        ctx.strokeStyle = INK.muted;
        ctx.lineWidth = 1.5;
        ctx.lineJoin = 'round';
        ctx.stroke();
        const i = this.hoverIdx != null ? this.hoverIdx : N - 1;
        if (this.hoverIdx != null) {
          ctx.strokeStyle = INK.secondary;
          ctx.lineWidth = 1;
          ctx.beginPath(); ctx.moveTo(Math.round(X(i)) + 0.5, 0); ctx.lineTo(Math.round(X(i)) + 0.5, h); ctx.stroke();
        }
        ctx.beginPath();
        ctx.arc(X(i), Y(d[i]), 2.5, 0, Math.PI * 2);
        ctx.fillStyle = SERIES.prey;
        ctx.fill();
      }
    }
  }

  // ── Espacio de rasgos (dispersión) ────────────────────────────────────────
  class TraitScatter extends Chart {
    constructor(canvas, cssH) {
      super(canvas, cssH);
      this.xGene = 5; this.yGene = 1;
      this.traits = GENES;
      this.sample = null;
      this.sel = null;
    }
    /** sample: {data, count, stride}; índice 0 = tono. sel: vector de rasgos o null. */
    draw(sample, sel) {
      if (sample !== undefined) this.sample = sample;
      if (sel !== undefined) this.sel = sel;
      if (!this.traits) return;
      const ctx = this.ctx2d(), w = this.w, h = this.h;
      const L = 18, R = 6, T = 6, B = 16, pw = w - L - R, ph = h - T - B;
      ctx.fillStyle = INK.surface;
      ctx.fillRect(L, T, pw, ph);
      for (const f of [0.25, 0.5, 0.75]) {
        this.hairline(ctx, L + pw * f, T, L + pw * f, T + ph, INK.grid);
        this.hairline(ctx, L, T + ph * f, L + pw, T + ph * f, INK.grid);
      }
      const xg = this.xGene, yg = this.yGene, Tr = this.traits;
      const c01 = v => (v < 0 ? 0 : v > 1 ? 1 : v);
      const X = v => L + c01(v) * pw, Y = v => T + (1 - c01(v)) * ph;
      const smp = this.sample;
      if (smp && smp.count) {
        const g = smp.data, st = smp.stride;
        ctx.globalCompositeOperation = 'lighter';
        for (let i = 0; i < smp.count; i++) {
          const o = i * st;
          ctx.fillStyle = hueCss(g[o], 0.45);
          ctx.fillRect(X(g[o + xg]) - 1, Y(g[o + yg]) - 1, 2, 2);
        }
        ctx.globalCompositeOperation = 'source-over';
      }
      if (this.sel) {
        ctx.strokeStyle = INK.primary; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(X(this.sel[xg]), Y(this.sel[yg]), 6, 0, Math.PI * 2); ctx.stroke();
      }
      this.text(ctx, `${Tr[xg].label} →`, L + pw, h - 3, 'right');
      ctx.save();
      ctx.translate(9, T + ph / 2);
      ctx.rotate(-Math.PI / 2);
      this.text(ctx, `${Tr[yg].label} →`, 0, 0, 'center', 'middle');
      ctx.restore();
      if (this.hover && smp && smp.count) {
        const g = smp.data, st = smp.stride;
        let best = -1, bd = 14 * 14;
        for (let i = 0; i < smp.count; i++) {
          const dx = X(g[i * st + xg]) - this.hover.x, dy = Y(g[i * st + yg]) - this.hover.y, d = dx * dx + dy * dy;
          if (d < bd) { bd = d; best = i; }
        }
        if (best >= 0) {
          const o = best * st, fx = Tr[xg].fmt || (v => v.toFixed(2)), fy = Tr[yg].fmt || (v => v.toFixed(2));
          this.dot(ctx, X(g[o + xg]), Y(g[o + yg]), hueCss(g[o]));
          showTip(this.hover.cx, this.hover.cy, 'Célula muestreada', [
            { value: fx(g[o + xg]), label: Tr[xg].label },
            { value: fy(g[o + yg]), label: Tr[yg].label },
            { value: `${Math.round(g[o] * 360)}°`, label: 'tono de linaje', color: hueCss(g[o]), swatch: true },
          ]);
        } else hideTip();
      }
    }
  }

  root.FSimCharts = { PopulationChart, PhaseChart, MullerChart, KymoChart, TraitSparks, TraitScatter, fmt, fmtCompact, hueCss, showTip, hideTip, INK, SERIES };
})(window);
