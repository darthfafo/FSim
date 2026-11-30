/*
 * FSim — motor CPU (modelo simple de 7 genes), con la misma interfaz que el
 * motor WebGPU. Se usa como respaldo cuando el navegador no tiene WebGPU.
 */
(function (root) {
  'use strict';
  const { Simulation, GENES, G, decode } = root.FSim;
  const { WorldRenderer } = root.FSimRender;

  const TRAITS = GENES.map((g, k) => ({
    label: k === 0 ? 'Linaje' : g.label,
    desc: g.desc,
    fmt: g.key === 'speed' ? v => decode.speed(v).toFixed(2)
      : g.key === 'divMass' ? v => decode.divMass(v).toFixed(1)
      : g.key === 'cohesion' ? v => decode.cohesion(v).toFixed(2)
      : undefined,
  }));

  const COLOR_MODES = [
    { value: 'lineage', label: 'Linaje', hint: 'Color = linaje heredado. Colores parecidos son parientes.' },
    { value: 'phenotype', label: 'Fenotipo', hint: 'Rojo = depredación · Verde = quimiotaxis · Azul = velocidad.' },
    { value: 'energy', label: 'Energía', hint: 'Morado = hambrienta · Amarillo = bien alimentada.' },
  ];

  class CpuEngine {
    constructor(canvas) {
      this.kind = 'cpu';
      this.label = 'CPU · modelo simple';
      this.sim = new Simulation({ seed: Math.floor(Math.random() * 1e6) + 1 });
      this.renderer = new WorldRenderer(canvas);
      this.renderer.attach(this.sim);
      this.canvas = canvas;
      this.p = this.sim.p;
      this.traits = TRAITS;
      this.colorModes = COLOR_MODES;
      this.worldSizes = null;
      this.statsEvery = 25;
      this.tools = [];
      this.inspectReq = null;
      this.wantSample = false;
      this.onStats = null; this.onSample = null; this.onInspect = null; this.onError = null;
    }

    get W() { return this.sim.W; }
    get H() { return this.sim.H; }
    get tick() { return this.sim.tick; }
    get maxCells() { return this.sim.M; }
    season() { return this.sim.season(); }

    reset(seed) {
      this.sim.reset(seed);
      this.renderer.attach(this.sim);
      this.tools.length = 0;
    }

    resize(w, h) { this.renderer.resize(w, h); }
    // La cámara (zoom, desplazamiento, seguimiento) sólo existe en el motor WebGPU.
    get view() { return { zoom: 1, follow: false }; }
    screenToWorld(x, y) {
      const c = this.canvas;
      return { x: (x / Math.max(1, c.clientWidth)) * this.W, y: (y / Math.max(1, c.clientHeight)) * this.H };
    }
    zoomAt() {}
    panBy() {}
    resetView() {}
    setFollow() {}
    setHighlight() {}
    queueTool(t) { this.tools.push(t); }
    requestInspect(req) { this.inspectReq = req; }
    requestSample() { this.wantSample = true; }

    describe(i, followed) {
      const d = this.sim.describe(i);
      return {
        followed, idx: i, id: d.id, parent: d.parent, gen: d.gen, age: d.age,
        x: d.x, y: d.y, mass: d.mass, energy: d.energy, divMass: d.divMass, speed: d.speed,
        hue: d.genes[0], traits: d.genes, extra: [],
      };
    }

    findChild(id) {
      const sim = this.sim;
      for (let k = 0; k < sim.n; k++) if (sim.parent[k] === id) return k;
      return -1;
    }

    frame(ticksWanted, view) {
      const sim = this.sim;
      const t = this.tools.shift();
      if (t) {
        if (t.type === 'spawn') sim.spawnCluster(t.x, t.y, t.count || 50, null, t.r);
        else if (t.type === 'food') sim.addFood(t.x, t.y, t.r, 0.6);
        else if (t.type === 'kill') sim.killArea(t.x, t.y, t.r);
      }
      const t0 = performance.now();
      let done = 0;
      for (let k = 0; k < ticksWanted; k++) {
        sim.step();
        done++;
        if (sim.tick % this.statsEvery === 0 && this.onStats) {
          const s = sim.sample();
          s.genomes = null;
          s.births = sim.totalBirths;
          s.deaths = sim.totalDeaths;
          this.onStats(s);
        }
        if (performance.now() - t0 > 13) break;
      }

      if (this.inspectReq) {
        const req = this.inspectReq;
        this.inspectReq = null;
        let i = -1, followed = false;
        if (req.mode === 'pick') i = sim.nearest(req.x, req.y, req.r);
        else {
          i = sim.indexOfId(req.id);
          if (i < 0) { i = this.findChild(req.id); followed = i >= 0; }
        }
        if (this.onInspect) this.onInspect(i >= 0 ? this.describe(i, followed) : null, req);
      }

      if (this.wantSample) {
        this.wantSample = false;
        const n = sim.n, stride = 8, max = 3000;
        const step = Math.max(1, Math.floor(n / max));
        const data = new Float32Array(Math.ceil(n / step) * stride);
        let c = 0;
        for (let i = 0; i < n; i += step, c++) {
          for (let k = 0; k < G; k++) data[c * stride + k] = sim.genome[i * G + k];
        }
        if (this.onSample) this.onSample({ data, count: c, stride });
      }

      if (view) {
        const r = this.renderer;
        r.opts.colorMode = view.colorMode;
        r.opts.showFood = view.showFood;
        r.opts.trails = view.trails;
        r.cursor = view.cursor ? { x: view.cursor.x, y: view.cursor.y, r: view.cursor.r, color: view.cursor.css } : null;
        const sel = view.selected ? sim.indexOfId(view.selected.id) : -1;
        r.render(sel);
      }
      return done;
    }
  }

  root.FSimCPU = { CpuEngine };
})(window);
