/*
 * FSim — interfaz: elige motor (WebGPU o CPU), bucle principal, controles,
 * escenarios, herramientas, cámara, gráficas, ranking de genomas e inspector.
 */
(function () {
  'use strict';
  const { hueColor } = window.FSimRender;
  const C = window.FSimCharts;
  const { fmt, fmtCompact, hueCss } = C;
  const $ = id => document.getElementById(id);

  const ENGINE_UI = {
    gpu: {
      speed: { min: 1, max: 64, value: 8 },
      founders: { min: 8, max: 600, value: 160 },
      // Arranque con pocas células por especie: el mundo tarda más en llenarse (~1000 ticks en vez de ~750)
      // y conviven más linajes, sin perder la multicelularidad (ver la bitácora).
      cellsPerFounder: 15,
      spawn: { count: 400, r: 12 },
      brush: { food: 22, kill: 18 },
      pickR: 10,
    },
    cpu: {
      speed: { min: 1, max: 12, value: 3 },
      founders: { min: 2, max: 40, value: 14 },
      spawn: { count: 50, r: 8 },
      brush: { food: 18, kill: 14 },
      pickR: 14,
    },
  };

  // Escenarios: conjuntos de parámetros que empujan la evolución en direcciones distintas.
  const PRESETS = [
    { id: 'equilibrado', label: 'Equilibrado', desc: 'El punto de partida: comida, depredadores y estaciones moderadas.', p: {} },
    { id: 'sopa', label: 'Sopa primordial', desc: 'Mucha comida y estable: poblaciones enormes que compiten por el espacio.', p: { fertility: 1.6, regen: 0.07, seasonAmp: 0.1 } },
    { id: 'escasez', label: 'Escasez', desc: 'Poca comida y estaciones duras: sobreviven las eficientes y las que cooperan.', p: { fertility: 0.55, regen: 0.03, seasonAmp: 0.6 } },
    { id: 'islas', label: 'Archipiélago', desc: 'Islas fértiles separadas por desierto: cada linaje evoluciona por su lado.', p: { patchPow: 6, fertility: 1.4, regen: 0.06, patchDrift: 0.3 } },
    { id: 'depredadores', label: 'Depredadores', desc: 'Morder rinde más: carreras armamentistas y ciclos de auge y caída.', p: { bite: 0.25, predYield: 0.85, attackCost: 0.0015 } },
    { id: 'cooperacion', label: 'Cooperación', desc: 'Compartir y defenderse en grupo sale barato: aparecen cuerpos multicelulares.', p: { emitCost: 0.0005, emitRate: 0.12, shareRate: 0.1, groupDefense: 0.9, adhesion: 0.4 } },
    { id: 'mutante', label: 'Mutación alta', desc: 'Mucha mutación: evolución rápida e inestable.', p: { mutation: 2.5 } },
    {
      id: 'organismos', label: 'Organismos', gpuOnly: true, view: 'state',
      desc: 'Una señal química marca el centro y el borde de cada colonia y aparecen zonas, como en un embrión. Se ve mejor con el color «Estado».',
      p: { quorum: 0.015, sigTox: 0.001, adhesion: 0.6, groupDefense: 0.9, adhCost: 0.0015 },
    },
    {
      id: 'multicelulares', label: 'Multicelulares', gpuOnly: true, view: 'body',
      desc: 'Cada organismo es un clon que se reproduce soltando propágulos; ser grande protege de los depredadores. Se ve mejor con el color «Cuerpo».',
      p: { bodies: true, bond: 0.6, adhesion: 1.5, groupDefense: 2, bite: 0.25, gape: 2, gapeCap: 100 },
    },
    {
      id: 'germinal', label: 'Línea germinal', gpuOnly: true, view: 'body',
      desc: 'Los organismos se reparten el trabajo: el germen se reproduce y el soma protege. Se ve mejor con el color «Cuerpo».',
      p: { bodies: true, bond: 0.6, adhesion: 1.5, groupDefense: 2, bite: 0.25, gape: 2, gapeCap: 500, germline: true, somaBonus: 0.8, germCohesion: 1, bodyGap: 0.8 },
    },
    {
      id: 'nichos', label: 'Nichos', gpuOnly: true, view: 'trophic',
      desc: 'Tres maneras de alimentarse: luz (arriba y abajo hay una franja iluminada; a la sombra de otras se recibe menos), nutrientes en manchas y restos de las muertas. Especializarse rinde, así que aparecen fotosintéticas, consumidoras, descomponedoras y cazadoras, cada una en su zona. Las cazadoras aprenden a buscar la presa más común: ser raro protege (color «Firma»). Verde: luz · azul: nutrientes · ocre: restos · rojo: caza.',
      p: { resources: true, lightFlux: 0.25, detDecay: 0.0003, bite: 0.1, preyPref: true, cycleMin: 40, fertility: 0.6, patchPow: 4 },
    },
    {
      id: 'regiones', label: 'Regiones', gpuOnly: true, view: 'trophic',
      desc: 'Como «Nichos», pero el mundo tiene regiones: aguas someras (ámbar, mucha luz), fondo profundo (azul, sin luz, caen restos), fumarolas (rojo, muchos nutrientes y agua tóxica), arrecife (violeta, refugio de las cazadoras) y mar abierto (verde agua, pobre, moverse cuesta menos). Cada región favorece una estrategia distinta. Paredes grises con algunos pasos separan las regiones: cada una queda más aislada y sus linajes divergen.',
      p: { resources: true, regions: true, barriers: 0.85, lightFlux: 0.25, detDecay: 0.0003, bite: 0.1, preyPref: true, cycleMin: 40, fertility: 0.6, patchPow: 2 },
    },
    {
      id: 'orgregiones', label: 'Organismos en regiones', gpuOnly: true, view: 'trophic',
      desc: 'Los organismos de «Organismos complejos» en el mundo de «Regiones», con barreras. Los organismos se alimentan de luz, nutrientes o restos y conviven con cazadoras; el mordisco es más suave (0,07) para que las cazadoras no arrasen. Color «Estrategia»: verde luz · azul nutrientes · ocre restos · rojo caza. Con «Tipos» se ven el germen y los tejidos.',
      p: { bodies: true, bond: 0.9, adhesion: 3, groupDefense: 2, gape: 2, gapeCap: 500, germline: true, somaBonus: 0.8, germCohesion: 1, bodyGap: 0.8, somaTypes: 3, openFunctions: true, typeCohesion: 1, typeSorting: 1, lifeCycle: true, adultMin: 60, fragmentation: true, mateStiffness: 2.5, hetSlide: 0.8, homoAdh: 3, swapRate: 1, somaDivs: 4, somaAtSite: true, adultSpan: 3000, porosity: true, exposure: 0.8,
           resources: true, regions: true, barriers: 0.85, lightFlux: 0.25, detDecay: 0.0003, bite: 0.07, preyPref: true, fertility: 0.6, patchPow: 2 },
    },
    {
      id: 'complejos', label: 'Organismos complejos', gpuOnly: true, view: 'celltype',
      desc: 'Organismos de hasta miles de células, con germen y tres tipos de soma que inventan sus funciones, tejidos ordenados y una porosidad que conviene o no según el ambiente. Ámbar: germen · azul: protección · verde: absorción · magenta: movimiento.',
      p: { bodies: true, bond: 0.9, adhesion: 3, groupDefense: 2, bite: 0.25, gape: 2, gapeCap: 500, germline: true, somaBonus: 0.8, germCohesion: 1, bodyGap: 0.8, somaTypes: 3, openFunctions: true, typeCohesion: 1, typeSorting: 1, lifeCycle: true, adultMin: 60, fragmentation: true, mateStiffness: 2.5, hetSlide: 0.8, homoAdh: 3, swapRate: 1, somaDivs: 4, somaAtSite: true, adultSpan: 3000, porosity: true, exposure: 0.8 },
    },
  ];

  const TOOL_HINTS = {
    inspect: 'Clic en una célula: seleccionarla y ver su genoma. Arrastrar: mover la cámara.',
    seed: 'Clic: introduce una especie nueva con genoma aleatorio.',
    food: 'Clic o arrastra: vierte nutrientes.',
    kill: 'Clic o arrastra: elimina las células de la zona.',
  };
  const TOOL_COLOR = { seed: [0.5, 0.95, 0.77, 0.8], food: [0.47, 0.86, 0.7, 0.7], kill: [1, 0.43, 0.39, 0.85] };
  const rgba = c => `rgba(${(c[0] * 255) | 0},${(c[1] * 255) | 0},${(c[2] * 255) | 0},${c[3]})`;

  const charts = {
    pop: new C.PopulationChart($('popChart'), 120),
    phase: new C.PhaseChart($('phaseChart'), 150),
    muller: new C.MullerChart($('mullerChart'), 110),
    kymo: new C.KymoChart($('kymoChart'), 120),
    scatter: new C.TraitScatter($('traitChart'), 180),
  };
  const sparks = new C.TraitSparks($('sparks'));

  const state = {
    running: true,
    stepOnce: false,
    stepsPerFrame: 3,
    tool: 'inspect',
    tab: 'control',
    pointer: null,
    selectedId: 0,
    selIdx: 0,
    selBody: null,
    lastDesc: null,
    selDead: false,
    followNote: '',
    lastStats: null,
    prevStats: null,
    rates: null,
    pinned: null,
    hoverGenome: null,
    genomes: null,
    tpsCounter: 0,
    tps: 0,
    lastTpsT: performance.now(),
    lastUi: 0,
    lastInspect: 0,
    lastSample: 0,
    lastMini: 0,
    lastGenomes: 0,
    error: '',
  };
  let engine = null, ui = ENGINE_UI.cpu;

  // ── Motor ─────────────────────────────────────────────────────────────────
  async function createEngine() {
    const forceCpu = /[?&]cpu\b/.test(location.search);
    if (!forceCpu && window.FSimGPU && navigator.gpu) {
      try {
        // En el celular (pantalla pequeña o táctil), mundo de 512: hasta 262 mil células, más fluido.
        if (matchMedia('(max-width: 860px), (pointer: coarse)').matches) $('worldSize').value = '512';
        return await window.FSimGPU.GpuEngine.create($('world'), +$('worldSize').value);
      } catch (err) {
        console.warn('[FSim] WebGPU no disponible, uso CPU:', err);
        state.gpuReason = String(err.message || err);
        state.error = 'WebGPU falló (' + state.gpuReason + '). Uso el motor CPU.';
        const c = document.createElement('canvas');
        c.id = 'world';
        $('world').replaceWith(c);
      }
    }
    if (!state.gpuReason) state.gpuReason = forceCpu ? 'pediste el motor CPU con ?cpu' : 'este navegador no tiene WebGPU';
    return new window.FSimCPU.CpuEngine($('world'));
  }

  function setupForEngine() {
    ui = ENGINE_UI[engine.kind];
    const gpu = engine.kind === 'gpu';
    document.querySelectorAll('.gpu-only').forEach(el => { el.hidden = !gpu; });
    document.querySelectorAll('.cpu-only').forEach(el => { el.hidden = gpu; });
    $('engineLabel').textContent = engine.label + (state.error ? ' — ' + state.error : '');
    if (gpu) {
      $('worldSize').value = String(engine.p.worldSize);
      // Los mundos que no entran en la memoria de esta GPU quedan deshabilitados (no ocultos).
      for (const o of $('worldSize').options) {
        const tooBig = +o.value > (engine.maxWorld || 1024);
        o.disabled = tooBig;
        if (tooBig && !o.textContent.includes('no entra')) o.textContent += ' · no entra en esta GPU';
      }
    }
    // Sin WebGPU (motor CPU): un aviso visible con el motivo, para que se sepa qué falta y por qué.
    const note = $('cpuNotice');
    if (note) {
      note.hidden = gpu;
      if (!gpu) note.querySelector('[data-f="why"]').textContent = state.gpuReason || 'sin WebGPU';
    }

    // Modos de color.
    const box = $('colorMode');
    box.replaceChildren();
    engine.colorModes.forEach((m, k) => {
      const l = document.createElement('label');
      const inp = document.createElement('input');
      inp.type = 'radio'; inp.name = 'color'; inp.value = m.value; inp.checked = k === 0;
      inp.addEventListener('change', onColorMode);
      const sp = document.createElement('span');
      sp.textContent = m.label;
      l.append(inp, sp);
      box.appendChild(l);
    });
    onColorMode();

    // Rasgos: ejes, quimógrafo y minigráficas.
    charts.scatter.traits = engine.traits;
    charts.kymo.traits = engine.traits;
    sparks.setTraits(engine.traits);
    for (const id of ['axisX', 'axisY', 'kymoTrait']) {
      const sel = $(id);
      sel.replaceChildren();
      engine.traits.forEach((t, k) => { if (k > 0) sel.add(new Option(t.label, k)); });
    }
    charts.scatter.xGene = gpu ? 5 : 5;
    charts.scatter.yGene = gpu ? 4 : 1;
    charts.kymo.trait = gpu ? 5 : 5;
    $('axisX').value = charts.scatter.xGene;
    $('axisY').value = charts.scatter.yGene;
    $('kymoTrait').value = charts.kymo.trait;

    // Escenarios.
    const ps = $('preset');
    ps.replaceChildren();
    // Sin WebGPU, los escenarios que la necesitan se ven igual, deshabilitados, en vez de desaparecer.
    for (const p of PRESETS) {
      const o = new Option(p.label + (!gpu && p.gpuOnly ? ' · requiere WebGPU' : ''), p.id);
      o.disabled = !gpu && !!p.gpuOnly;
      ps.add(o);
    }
    $('presetHint').textContent = PRESETS[0].desc;

    $('speed').min = ui.speed.min; $('speed').max = ui.speed.max; $('speed').value = ui.speed.value;
    $('founders').min = ui.founders.min; $('founders').max = ui.founders.max; engine.p.founders = ui.founders.value;
    if (ui.cellsPerFounder) engine.p.cellsPerFounder = ui.cellsPerFounder;
    syncSliders();
    buildTiles();

    engine.onStats = onStats;
    engine.onSample = s => { charts.scatter.draw(s); charts.kymo.push(s, engine.tick); };
    engine.onInspect = onInspect;
    engine.onGenomes = onGenomes;
    engine.onMini = (data, n) => minimap.setImage(data, n);
    minimap.sync();
    engine.onError = msg => { state.error = msg; };
    bindCanvas($('world'));
  }

  function reset(seed) {
    seed = Math.max(1, seed | 0);
    $('seed').value = seed;
    engine.reset(seed);
    charts.pop.clear(); charts.phase.clear(); charts.muller.clear(); charts.kymo.clear(); sparks.clear();
    charts.scatter.draw({ data: new Float32Array(0), count: 0, stride: 8 }, null);
    clearEffects();
    Object.assign(state, { selectedId: 0, selBody: null, lastDesc: null, selDead: false, followNote: '', lastStats: null, prevStats: null, rates: null, genomes: null });
    renderOrgCard();
    setPinned(null);
    renderInspector();
    renderLeaderboard();
  }

  // ── Pestañas ──────────────────────────────────────────────────────────────
  function showTab(name) {
    state.tab = name;
    document.querySelectorAll('.tabs [role=tab]').forEach(b => b.setAttribute('aria-selected', String(b.dataset.tab === name)));
    document.querySelectorAll('.tabpanel').forEach(p => { p.hidden = p.dataset.panel !== name; });
    if (name === 'data') resizeCharts();
    if (name === 'lineages' && engine) { state.lastGenomes = 0; }
    document.querySelector('.panel').scrollTop = 0;
  }
  document.querySelectorAll('.tabs [role=tab]').forEach(b => b.addEventListener('click', () => showTab(b.dataset.tab)));

  // ── Diseño responsive ────────────────────────────────────────────────────
  const stage = $('stage');
  function layout() {
    if (!engine) return;
    const r = stage.getBoundingClientRect();
    state.stageW = r.width; state.stageH = r.height;
    // WebGPU: el canvas ocupa todo el escenario (el mundo es un toro, la vista lo cubre sin franjas).
    // CPU: cuadrado, como antes.
    if (engine.kind === 'gpu') engine.resize(Math.floor(r.width), Math.floor(r.height));
    else { const size = Math.floor(Math.min(r.width, r.height)); engine.resize(size, size); }
  }
  function resizeCharts() {
    for (const c of Object.values(charts)) c.resize();
    sparks.resize();
  }
  new ResizeObserver(layout).observe(stage);
  new ResizeObserver(() => { if (state.tab === 'data') resizeCharts(); }).observe(document.querySelector('.panel'));

  // ── Controles ─────────────────────────────────────────────────────────────
  const SLIDERS = [];
  function bindRange(id, key, fmtFn, apply) {
    const el = $(id), out = $(id + 'Out');
    const set = v => { out.textContent = fmtFn(v); };
    el.addEventListener('input', () => { set(+el.value); if (engine) apply(+el.value); });
    set(+el.value);
    if (key) SLIDERS.push({ el, key, set });
  }
  function syncSliders() {
    for (const s of SLIDERS) {
      if (!(s.key in engine.p)) continue;
      s.el.value = engine.p[s.key];
      s.set(+s.el.value);
    }
    if ('bodies' in engine.p) $('bodies').checked = !!engine.p.bodies;
    if ('germline' in engine.p) $('germline').checked = !!engine.p.germline;
    if ('openFunctions' in engine.p) $('openFunctions').checked = !!engine.p.openFunctions;
    if ('somaAtSite' in engine.p) $('somaAtSite').checked = !!engine.p.somaAtSite;
    if ('divPolarity' in engine.p) $('divPolarity').checked = !!engine.p.divPolarity;
    if ('porosity' in engine.p) $('porosity').checked = !!engine.p.porosity;
    if ('resources' in engine.p) $('resources').checked = !!engine.p.resources;
    if ('preyPref' in engine.p) $('preyPref').checked = !!engine.p.preyPref;
    if ('regions' in engine.p) $('regions').checked = !!engine.p.regions;
    $('speedOut').textContent = `${$('speed').value} pasos/frame`;
    state.stepsPerFrame = +$('speed').value;
  }
  bindRange('speed', null, v => `${v} pasos/frame`, v => { state.stepsPerFrame = v; });
  bindRange('founders', 'founders', v => v, v => { engine.p.founders = v; });
  bindRange('cellsPerFounder', 'cellsPerFounder', v => String(v), v => { engine.p.cellsPerFounder = v; });
  bindRange('fertility', 'fertility', v => `×${v.toFixed(2)}`, v => { engine.p.fertility = v; });
  bindRange('regen', 'regen', v => v.toFixed(3), v => { engine.p.regen = v; });
  bindRange('season', 'seasonAmp', v => (v === 0 ? 'sin estaciones' : `±${Math.round(v * 100)}%`), v => { engine.p.seasonAmp = v; });
  bindRange('patchPow', 'patchPow', v => (v <= 1.5 ? 'difusas' : v >= 5 ? `islas (${v})` : String(v)), v => { engine.p.patchPow = v; });
  bindRange('mutation', 'mutation', v => `×${v.toFixed(1)}`, v => { engine.p.mutation = v; });
  bindRange('groupDefense', 'groupDefense', v => v.toFixed(2), v => { engine.p.groupDefense = v; });
  bindRange('bite', 'bite', v => v.toFixed(2), v => { engine.p.bite = v; });
  bindRange('quorum', 'quorum', v => (v === 0 ? 'no' : v.toFixed(3)), v => { engine.p.quorum = v; });
  $('bodies').addEventListener('change', e => {
    if (!engine || !('bodies' in engine.p)) return;
    engine.p.bodies = e.target.checked;
    // Las uniones sólo tienen sentido con cuerpos: se activan con un valor moderado si no había.
    if (e.target.checked && !engine.p.bond) engine.p.bond = 0.6;
  });
  $('germline').addEventListener('change', e => {
    if (!engine || !('germline' in engine.p)) return;
    engine.p.germline = e.target.checked;
    // La línea germinal necesita organismos: si no estaban, se activan.
    if (e.target.checked && !engine.p.bodies) {
      engine.p.bodies = true; $('bodies').checked = true;
      if (!engine.p.bond) engine.p.bond = 0.6;
    }
  });
  $('regions').addEventListener('change', e => { if (engine && 'regions' in engine.p) engine.p.regions = e.target.checked; });
  $('preyPref').addEventListener('change', e => { if (engine && 'preyPref' in engine.p) engine.p.preyPref = e.target.checked; });
  $('resources').addEventListener('change', e => { if (engine && 'resources' in engine.p) engine.p.resources = e.target.checked; });
  bindRange('lightFlux', 'lightFlux', v => (v === 0 ? 'sin luz' : v.toFixed(2)), v => { engine.p.lightFlux = v; });
  bindRange('lightBands', 'lightBands', v => (v === 0 ? 'pareja' : `${Math.round(v * 100)} %`), v => { engine.p.lightBands = v; });
  bindRange('barriers', 'barriers', v => (v === 0 ? 'sin barreras' : `${Math.round(v * 100)} % del borde cerrado`), v => { engine.p.barriers = v; });
  bindRange('cycleMin', 'cycleMin', v => (v === 0 ? 'sin mínimo' : `${v} ticks`), v => { engine.p.cycleMin = v; });
  $('porosity').addEventListener('change', e => { if (engine && 'porosity' in engine.p) engine.p.porosity = e.target.checked; });
  $('divPolarity').addEventListener('change', e => { if (engine && 'divPolarity' in engine.p) engine.p.divPolarity = e.target.checked; });
  bindRange('adultSpan', 'adultSpan', v => `${Math.round(60 + v)} células`, v => { engine.p.adultSpan = v; });
  bindRange('exposure', 'exposure', v => (v === 0 ? 'no' : `interior ×${(1 - v).toFixed(2)}`), v => { engine.p.exposure = v; });
  $('somaAtSite').addEventListener('change', e => { if (engine && 'somaAtSite' in engine.p) engine.p.somaAtSite = e.target.checked; });
  $('openFunctions').addEventListener('change', e => { if (engine && 'openFunctions' in engine.p) engine.p.openFunctions = e.target.checked; });
  bindRange('typeSorting', 'typeSorting', v => (v === 0 ? 'no' : v.toFixed(2)), v => { engine.p.typeSorting = v; });
  bindRange('somaTypes', 'somaTypes', v => (v === 1 ? '1 · coraza' : v === 2 ? '2 · + absorbente' : '3 · + motora'), v => { engine.p.somaTypes = v; });
  bindRange('hetSlide', 'hetSlide', v => (v === 0 ? 'no' : v.toFixed(2)), v => { engine.p.hetSlide = v; });
  bindRange('homoAdh', 'homoAdh', v => (v === 0 ? 'no' : '×' + v.toFixed(2)), v => { engine.p.homoAdh = v; });
  bindRange('somaDivs', 'somaDivs', v => (v === 0 ? 'nunca' : v === 1 ? '1 vez' : `${v} veces`), v => { engine.p.somaDivs = v; });
  bindRange('swapRate', 'swapRate', v => (v === 0 ? 'no' : Math.round(v * 100) + ' %'), v => { engine.p.swapRate = v; });
  bindRange('somaBonus', 'somaBonus', v => `×${(1 - v).toFixed(2)} daño`, v => { engine.p.somaBonus = v; });
  bindRange('sigTox', 'sigTox', v => (v === 0 ? 'inocua' : (v * 1000).toFixed(1) + ' ‰'), v => { engine.p.sigTox = v; });

  // ── Acciones con el entorno ──────────────────────────────────────────────
  // Instantáneas (lluvia, meteorito, especie nueva) o temporales: cambian parámetros durante unos
  // ticks y después los devuelven a su valor. Reiniciar o cambiar de escenario las cancela.
  state.effects = new Map();
  const EFFECTS = {
    drought: { label: 'Sequía', ticks: 600, set: p => ({ regen: p.regen * 0.15, fertility: p.fertility * 0.5 }) },
    radiation: { label: 'Radiación', ticks: 400, set: p => ({ mutation: p.mutation * 6 }) },
    predators: { label: 'Depredadores voraces', ticks: 600, set: p => ({ bite: Math.min(p.bite * 2, 0.6), predYield: Math.min((p.predYield || 0.7) * 1.3, 1) }) },
  };
  function clearEffects() {
    if (!state.effects) return;
    if (engine) for (const ef of state.effects.values()) Object.assign(engine.p, ef.saved);
    state.effects.clear();
    renderActions();
  }
  function startEffect(name) {
    const def = EFFECTS[name], now = engine.tick;
    const cur = state.effects.get(name);
    if (cur) { cur.until = now + def.ticks; renderActions(); return; }   // otra vez: se alarga
    const vals = def.set(engine.p);
    const keys = Object.keys(vals).filter(k => k in engine.p);
    if (!keys.length) return;
    const saved = {};
    for (const k of keys) { saved[k] = engine.p[k]; engine.p[k] = vals[k]; }
    state.effects.set(name, { until: now + def.ticks, saved, label: def.label });
    syncSliders();
    renderActions();
  }
  function tickEffects() {
    if (!engine || !state.effects.size) return;
    let changed = false;
    for (const [name, ef] of state.effects) {
      if (engine.tick >= ef.until) { Object.assign(engine.p, ef.saved); state.effects.delete(name); changed = true; }
    }
    if (changed) syncSliders();
    renderActions();
  }
  let lastActionsText = '';
  function renderActions() {
    const box = $('actions');
    if (!box) return;
    for (const b of box.querySelectorAll('[data-act]')) b.classList.toggle('on', state.effects.has(b.dataset.act));
    const parts = [...state.effects.values()].map(ef => `${ef.label}: quedan ${Math.max(0, ef.until - engine.tick)} ticks`);
    const all = [state.actionNote, ...parts].filter(Boolean);
    const text = all.length ? all.join(' · ') : 'Disparan cambios en el mundo: algunos son instantáneos y otros duran un rato.';
    if (text !== lastActionsText) { $('actionsState').textContent = text; lastActionsText = text; }
  }
  function note(text) { state.actionNote = text; renderActions(); clearTimeout(state.actionNoteT); state.actionNoteT = setTimeout(() => { state.actionNote = ''; renderActions(); }, 6000); }
  $('actions').addEventListener('click', e => {
    const b = e.target.closest('[data-act]');
    if (!b || !engine) return;
    const act = b.dataset.act, W = engine.kind === 'gpu' ? engine.L.W : (engine.p.width || 600);
    if (act === 'rain') {
      // Una grilla de chaparrones que cubre todo el mundo (se procesan de a uno por frame).
      for (let gy = 0; gy < 4; gy++) for (let gx = 0; gx < 4; gx++) {
        engine.queueTool({ type: 'food', x: (gx + 0.5) * W / 4, y: (gy + 0.5) * W / 4, r: W / 3 });
        const t = engine.tools && engine.tools[engine.tools.length - 1];
        if (t && engine.p.foodCap) t.amount = 0.6 * engine.p.foodCap;
      }
      note('🌧 Llovieron nutrientes en todo el mundo.');
    } else if (act === 'meteor') {
      const x = Math.random() * W, y = Math.random() * W;
      engine.queueTool({ type: 'kill', x, y, r: W / 7 });
      note(`☄️ Cayó un meteorito en (${x | 0}, ${y | 0}): la zona quedó vacía.`);
    } else if (act === 'species') {
      const x = Math.random() * W, y = Math.random() * W;
      engine.queueTool({ type: 'spawn', x, y, r: ui.spawn.r, count: ui.spawn.count });
      note(`🧫 Apareció una especie nueva en (${x | 0}, ${y | 0}).`);
    } else if (EFFECTS[act]) startEffect(act);
  });

  $('preset').addEventListener('change', e => applyPreset(e.target.value, true));
  function applyPreset(id, doReset) {
    const pr = PRESETS.find(p => p.id === id) || PRESETS[0];
    if (state.effects) state.effects.clear();   // el escenario nuevo trae sus propios valores
    $('preset').value = pr.id;
    $('presetHint').textContent = pr.desc;
    const base = engine.kind === 'gpu' ? window.FSimGPU.GPU_DEFAULTS : window.FSim.DEFAULTS;
    const keep = new Set(['seed', 'worldSize', 'founders', 'cellsPerFounder', 'width', 'height', 'maxCells']);
    for (const k of Object.keys(base)) if (!keep.has(k)) engine.p[k] = base[k];
    for (const [k, v] of Object.entries(pr.p)) if (k in engine.p) engine.p[k] = v;
    syncSliders();
    if (pr.view) {
      const r = document.querySelector(`input[name="color"][value="${pr.view}"]`);
      if (r) { r.checked = true; onColorMode(); }
    }
    if (doReset) reset(+$('seed').value);
  }

  function setRunning(on) {
    state.running = on;
    $('btnPlay').textContent = on ? 'Pausa' : 'Continuar';
  }
  $('btnPlay').addEventListener('click', () => setRunning(!state.running));
  $('btnStep').addEventListener('click', () => { setRunning(false); state.stepOnce = true; });
  $('btnReset').addEventListener('click', () => reset(+$('seed').value));
  $('btnDice').addEventListener('click', () => reset(Math.floor(Math.random() * 1e6) + 1));
  $('seed').addEventListener('change', () => reset(+$('seed').value));
  $('worldSize').addEventListener('change', async e => {
    if (!engine || engine.kind !== 'gpu') return;
    $('hud').textContent = 'Reconfigurando mundo…';
    await engine.configure(+e.target.value);
    reset(+$('seed').value);
    layout();
  });

  function onColorMode() {
    const v = document.querySelector('input[name="color"]:checked').value;
    state.colorMode = v;
    const m = engine.colorModes.find(c => c.value === v);
    $('colorHint').textContent = m ? m.hint : '';
  }

  function onTool() {
    state.tool = document.querySelector('input[name="tool"]:checked').value;
    $('toolHint').textContent = TOOL_HINTS[state.tool];
  }
  document.querySelectorAll('input[name="tool"]').forEach(el => el.addEventListener('change', onTool));
  onTool();

  $('axisX').addEventListener('change', e => { charts.scatter.xGene = +e.target.value; charts.scatter.draw(); });
  $('axisY').addEventListener('change', e => { charts.scatter.yGene = +e.target.value; charts.scatter.draw(); });
  $('kymoTrait').addEventListener('change', e => { charts.kymo.trait = +e.target.value; charts.kymo.draw(); });

  // ── Interacción con el mundo ─────────────────────────────────────────────
  function toWorld(canvas, clientX, clientY) {
    const r = canvas.getBoundingClientRect();
    return engine.screenToWorld(clientX - r.left, clientY - r.top);
  }

  // Clic: herramienta. Arrastrar con «Inspeccionar», botón derecho/central o Mayús: mover la cámara.
  // Rueda: zoom. Doble clic: vista completa.
  function bindCanvas(canvas) {
    if (canvas._fsimBound) return;
    canvas._fsimBound = true;
    canvas.addEventListener('contextmenu', e => e.preventDefault());
    // Pellizco con dos dedos: zoom en el punto medio y arrastre a la vez.
    const touches = new Map();
    let pinch = null;
    const pinchInfo = () => {
      const [a, b] = [...touches.values()];
      return { d: Math.hypot(a.x - b.x, a.y - b.y), mx: (a.x + b.x) / 2, my: (a.y + b.y) / 2 };
    };
    const endTouch = e => {
      touches.delete(e.pointerId);
      if (touches.size < 2) pinch = null;
    };
    canvas.addEventListener('pointercancel', endTouch);
    canvas.addEventListener('pointerdown', e => {
      touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
      try { canvas.setPointerCapture(e.pointerId); } catch (err) { /* puntero ya liberado */ }
      if (touches.size === 2) {
        pinch = pinchInfo();
        if (state.pointer) { state.pointer.panning = true; state.pointer.panOnly = true; }
        return;
      }
      const w = toWorld(canvas, e.clientX, e.clientY);
      const panOnly = e.button !== 0 || e.shiftKey;
      state.pointer = { x: w.x, y: w.y, down: true, sx: e.clientX, sy: e.clientY, lx: e.clientX, ly: e.clientY, panning: panOnly, panOnly };
      if (panOnly) return;
      if (state.tool === 'seed') engine.queueTool({ type: 'spawn', x: w.x, y: w.y, r: ui.spawn.r, count: ui.spawn.count });
    });
    canvas.addEventListener('pointermove', e => {
      if (touches.has(e.pointerId)) touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (pinch && touches.size >= 2) {
        const now = pinchInfo(), r = canvas.getBoundingClientRect();
        engine.panBy(now.mx - pinch.mx, now.my - pinch.my);
        if (pinch.d > 10) engine.zoomAt(now.mx - r.left, now.my - r.top, now.d / pinch.d);
        pinch = now;
        return;
      }
      const w = toWorld(canvas, e.clientX, e.clientY);
      const pt = (state.pointer = Object.assign(state.pointer || {}, { x: w.x, y: w.y }));
      if (!pt.down) return;
      const moved = Math.hypot(e.clientX - pt.sx, e.clientY - pt.sy) > 4;
      if (!pt.panning && state.tool === 'inspect' && moved) pt.panning = true;
      if (pt.panning) {
        if (state.selBody != null && $('follow').checked) setFollow(false);
        engine.panBy(e.clientX - pt.lx, e.clientY - pt.ly);
        const w2 = toWorld(canvas, e.clientX, e.clientY);
        pt.x = w2.x; pt.y = w2.y;
      }
      pt.lx = e.clientX; pt.ly = e.clientY;
    });
    canvas.addEventListener('pointerup', e => {
      const wasPinch = touches.size >= 2 || pinch;
      endTouch(e);
      if (wasPinch) { if (state.pointer) { state.pointer.down = touches.size > 0; } return; }
      const pt = state.pointer;
      if (!pt) return;
      if (pt.down && !pt.panning && state.tool === 'inspect') {
        state.followNote = '';
        engine.requestInspect({ mode: 'pick', x: pt.x, y: pt.y, r: ui.pickR / engine.view.zoom + 1.5 });
        if (!(engine.p && engine.p.bodies)) showTab('lineages');
      }
      pt.down = false;
      pt.panning = false;
    });
    canvas.addEventListener('pointerleave', () => { if (state.pointer && !state.pointer.down) state.pointer = null; });
    canvas.addEventListener('wheel', e => {
      e.preventDefault();
      const r = canvas.getBoundingClientRect();
      const k = e.ctrlKey ? 0.01 : 0.0015;
      engine.zoomAt(e.clientX - r.left, e.clientY - r.top, Math.exp(-e.deltaY * k));
    }, { passive: false });
    canvas.addEventListener('dblclick', () => { engine.resetView(); $('follow').checked = false; });
  }

  function setFollow(on) {
    const d = state.lastDesc;
    on = on && !!state.selectedId && !state.selDead;
    $('follow').checked = on;
    engine.setFollow(on, d ? { x: d.x, y: d.y } : null);
    renderInspector();
    renderOrgCard();
  }
  $('follow').addEventListener('change', e => setFollow(e.target.checked));

  // ── Minimapa ──────────────────────────────────────────────────────────────
  // Muestra todo el mundo (suma de colores por píxel, calculada en la GPU) y el rectángulo de la
  // vista. Clic o arrastre: centra la cámara ahí.
  const minimap = (() => {
    const cv = $('minimap'), g = cv.getContext('2d');
    const img = { canvas: document.createElement('canvas'), ready: false };
    let dragging = false;
    const visible = () => engine && engine.kind === 'gpu' && $('showMinimap').checked;
    function sync() { cv.hidden = !visible(); }
    function setImage(data, n) {
      const c = img.canvas;
      if (c.width !== n) { c.width = n; c.height = n; }
      const ctx = c.getContext('2d'), id = ctx.createImageData(n, n), px = id.data;
      // Color medio del píxel con brillo según cuántas células hay (así no se lava a blanco).
      for (let k = 0, m = n * n; k < m; k++) {
        const q = k * 4, cnt = data[q + 3];
        const lum = cnt ? (1 - Math.exp(-cnt * 0.45)) / (cnt * 64) * 255 * 1.15 : 0;
        for (let ch = 0; ch < 3; ch++) px[q + ch] = Math.min(255, data[q + ch] * lum);
        px[q + 3] = 255;
      }
      ctx.putImageData(id, 0, 0);
      img.ready = true;
    }
    function drawView() {
      if (!visible() || !img.ready) return;
      const w = cv.width, h = cv.height;
      g.imageSmoothingEnabled = true;
      g.drawImage(img.canvas, 0, 0, w, h);
      const r = engine.viewRect(), k = w / r.W;
      g.strokeStyle = 'rgba(235, 240, 248, 0.9)';
      g.lineWidth = 1.5;
      // El mundo es un toro: se dibujan las copias desplazadas para que el rectángulo cruce los bordes.
      for (const ox of [-r.W, 0, r.W]) for (const oy of [-r.W, 0, r.W]) {
        g.strokeRect((r.cx - r.hw + ox) * k, (r.cy - r.hh + oy) * k, 2 * r.hw * k, 2 * r.hh * k);
      }
    }
    function goTo(e) {
      const b = cv.getBoundingClientRect();
      const x = ((e.clientX - b.left) / b.width) * engine.L.W, y = ((e.clientY - b.top) / b.height) * engine.L.W;
      if ($('follow').checked) setFollow(false);
      engine.centerOn(x, y);
    }
    cv.addEventListener('pointerdown', e => { e.stopPropagation(); dragging = true; cv.setPointerCapture(e.pointerId); goTo(e); });
    cv.addEventListener('pointermove', e => { if (dragging) goTo(e); });
    cv.addEventListener('pointerup', () => { dragging = false; });
    cv.addEventListener('wheel', e => e.preventDefault(), { passive: false });
    $('showMinimap').addEventListener('change', sync);
    return { visible, sync, setImage, drawView };
  })();

  function applyBrush() {
    const pt = state.pointer;
    if (!pt || !pt.down || pt.panOnly) return;
    if (state.tool === 'food') engine.queueTool({ type: 'food', x: pt.x, y: pt.y, r: ui.brush.food });
    else if (state.tool === 'kill') engine.queueTool({ type: 'kill', x: pt.x, y: pt.y, r: ui.brush.kill });
  }

  // Cámara con el teclado: flechas para moverla (mientras se mantienen apretadas) y + / − para el zoom.
  const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
  state.keysHeld = new Set();
  window.addEventListener('keyup', e => { state.keysHeld.delete(e.key); });
  window.addEventListener('blur', () => state.keysHeld.clear());
  function panWithKeys(dt) {
    if (!engine || !state.keysHeld.size) return;
    let dx = 0, dy = 0;
    for (const k of state.keysHeld) { const a = ARROWS[k]; if (a) { dx += a[0]; dy += a[1]; } }
    if (!dx && !dy) return;
    if ($('follow').checked) setFollow(false);   // mover la cámara deja de seguir
    const v = 520 * Math.min(dt, 0.05);          // píxeles de pantalla por segundo
    engine.panBy(-dx * v, -dy * v);
  }

  window.addEventListener('keydown', e => {
    if (e.target.matches('input[type="number"], input[type="text"], select, textarea')) return;
    // En deslizadores y opciones las flechas son suyas.
    if (ARROWS[e.key]) {
      if (e.target.matches('input')) return;
      e.preventDefault(); state.keysHeld.add(e.key); return;
    }
    if (e.key === '+' || e.key === '=' || e.key === '-' || e.key === '_') {
      const cv = $('world');
      engine.zoomAt(cv.clientWidth / 2, cv.clientHeight / 2, e.key === '+' || e.key === '=' ? 1.25 : 1 / 1.25);
      return;
    }
    if (e.code === 'Space') { e.preventDefault(); setRunning(!state.running); }
    else if (e.key === '.') { setRunning(false); state.stepOnce = true; }
    else if (e.key === 'r' || e.key === 'R') reset(+$('seed').value);
    else if (e.key === '0') { engine.resetView(); $('follow').checked = false; }
    else if (e.key === 'f' || e.key === 'F') setFollow(!$('follow').checked);
    else if (e.key === 'o' || e.key === 'O') findOrganism('find');
    else if (e.key === 'Escape' && state.selBody != null) clearOrganism();
  });

  // ── Resaltado de un genoma ───────────────────────────────────────────────
  function setPinned(g) {
    state.pinned = g;
    if (engine && engine.setHighlight) engine.setHighlight(g);
    const chip = $('highlightChip');
    chip.hidden = g == null;
    if (g != null) chip.textContent = `Resaltando el genoma #${g}  ✕`;
    renderLeaderboard();
  }
  $('highlightChip').addEventListener('click', () => setPinned(null));

  // ── Cifras clave ─────────────────────────────────────────────────────────
  const TILE_DEFS = [
    { key: 'pop', label: 'Población' },
    { key: 'genomes', label: 'Genomas', gpu: true },
    { key: 'lineages', label: 'Linajes (>1 %)' },
    { key: 'pred', label: 'Depredadoras' },
    { key: 'births', label: 'Nacen / tick' },
    { key: 'gen', label: 'Generación máx.' },
  ];
  const tileEls = {};
  function buildTiles() {
    const box = $('tiles');
    box.replaceChildren();
    for (const t of TILE_DEFS) {
      if (t.gpu && engine.kind !== 'gpu') continue;
      const d = document.createElement('div');
      d.className = 'tile';
      const l = document.createElement('span');
      l.className = 'tile-label';
      l.textContent = t.label;
      const v = document.createElement('span');
      v.className = 'tile-value';
      v.textContent = '—';
      const s = document.createElement('span');
      s.className = 'tile-sub';
      d.append(l, v, s);
      box.appendChild(d);
      tileEls[t.key] = { v, s };
    }
  }
  function setTile(key, value, sub) {
    const t = tileEls[key];
    if (!t) return;
    t.v.textContent = value;
    t.s.textContent = sub || '';
  }
  function updateTiles(s) {
    setTile('pop', fmtCompact(s.n), state.rates ? `máx. ${fmtCompact(engine.maxCells)}` : '');
    if (s.genomes != null) setTile('genomes', fmt(s.genomes));
    setTile('lineages', String(s.lineages));
    setTile('pred', `${(s.predators * 100).toFixed(0)} %`, `${fmtCompact(s.n * s.predators)} células`);
    if (state.rates) setTile('births', fmtCompact(state.rates.births), `muertes ${fmtCompact(state.rates.deaths)}`);
    setTile('gen', fmt(s.maxGen));
  }

  // ── Datos que llegan del motor ───────────────────────────────────────────
  function onStats(s) {
    const prev = state.lastStats;
    if (prev && s.births != null && s.tick > prev.tick) {
      const dt = s.tick - prev.tick;
      state.rates = { births: (s.births - prev.births) / dt, deaths: (s.deaths - prev.deaths) / dt };
    }
    state.lastStats = s;
    charts.pop.push(s);
    charts.phase.push(s);
    charts.muller.push(s.hist, s.tick);
    sparks.push(s);
    updateTiles(s);
  }

  function onInspect(desc, req) {
    if (req.mode === 'id' && (req.id !== state.selectedId || state.selBody != null)) return; // respuesta obsoleta
    if (req.mode === 'body' && req.body !== state.selBody) return;
    if (req.mode === 'find' && !desc) {
      // Nadie llega a ese tamaño todavía: se prueba con organismos más chicos.
      if (req.minSize > 2) engine.requestInspect({ mode: 'find', minSize: req.minSize > 6 ? 4 : 2 });
      else { state.orgNote = 'Todavía no hay organismos: espera a que las células se dividan sin separarse.'; renderOrgCard(); }
      return;
    }
    if (desc) {
      if (desc.followed) state.followNote = `#${req.id} murió; ahora sigues a una de sus hijas.`;
      const org = desc.org && desc.org.n >= 2 ? desc.org : null;
      if (req.mode === 'pick' || req.mode === 'find' || req.mode === 'biggest') {
        state.selBody = org ? org.body : null;
        state.orgNote = '';
      } else if (req.mode === 'body') {
        if (!org) { state.selBody = null; state.orgNote = 'El organismo se deshizo: lo comieron o se murieron sus células.'; setFollow(false); }
        else if (org.body !== req.body) { state.selBody = org.body; state.orgNote = 'El organismo se partió: sigues el trozo donde quedó la célula.'; }
      }
      state.selectedId = desc.id;
      state.selIdx = desc.idx;
      state.lastDesc = desc;
      state.selDead = false;
      engine.followPos = { x: desc.x, y: desc.y };
      if (req.mode === 'find' || req.mode === 'biggest') focusOrganism(desc);
    } else if (req.mode === 'pick') {
      state.selectedId = 0;
      state.lastDesc = null;
      state.selBody = null;
    } else {
      state.selDead = true;
      if (state.selBody != null) { state.selBody = null; state.orgNote = 'El organismo murió.'; }
    }
    if ((!state.selectedId || state.selDead) && $('follow').checked) setFollow(false);
    renderInspector();
    renderOrgCard();
    charts.scatter.draw(undefined, desc && !state.selDead ? desc.traits : null);
  }

  // ── Organismo seleccionado (tarjeta sobre el mundo) ────────────────────────
  const GERM_CSS = '#d98a1c';
  // Mismo color que el modo «Tipos»: azul protección, verde absorción, magenta movimiento.
  function funcCss(L) {
    const m = Math.max(L[0], L[1], L[2], 1e-3), k = L.map(v => v / m);
    let c = [0, 1, 2].map(j => k[0] * [0.12, 0.32, 1][j] + k[1] * [0.12, 0.9, 0.2][j] + k[2] * [1, 0.1, 0.62][j]);
    const mx = Math.max(c[0], c[1], c[2], 1);
    c = c.map(v => Math.round((v / mx) * 255));
    return `rgb(${c[0]},${c[1]},${c[2]})`;
  }
  function findOrganism(mode) {
    if (!engine || !engine.p.bodies) return;
    state.orgNote = 'Buscando…';
    renderOrgCard();
    engine.requestInspect(mode === 'biggest' ? { mode: 'biggest' } : { mode: 'find', minSize: 12 });
  }
  // Acerca la cámara hasta que el organismo ocupe un buen trozo de la pantalla y lo sigue.
  function focusOrganism(desc) {
    const n = desc.org ? desc.org.n : 1;
    const r = 0.7 * Math.sqrt(n) + 1.5;
    const cv = $('world'), ratio = Math.min(cv.width, cv.height) / Math.max(cv.width, cv.height, 1);
    engine.view.zoom = Math.min(40, Math.max(6, (engine.L.W * ratio) / (7 * r)));
    engine.viewChanged = true;
    setFollow(true);
  }
  // Con un organismo seleccionado, la cámara sigue su centro (llega cada 250 ms) acercándose suave.
  function followOrganism() {
    const d = state.lastDesc, o = d && d.org;
    if (state.selBody == null || !o || state.selDead || !$('follow').checked) return;
    const v = engine.view, W = engine.L.W;
    if (v.follow) engine.setFollow(false);
    const wrap = x => x - W * Math.round(x / W);
    const dx = wrap(o.cx - v.cx), dy = wrap(o.cy - v.cy);
    if (Math.abs(dx) + Math.abs(dy) < 0.02) return;
    const k = Math.abs(dx) + Math.abs(dy) > 60 ? 1 : 0.1;
    v.cx = (((v.cx + dx * k) % W) + W) % W;
    v.cy = (((v.cy + dy * k) % W) + W) % W;
    engine.viewChanged = true;   // sin estelas mientras la cámara se mueve
  }
  function clearOrganism() {
    state.selBody = null;
    state.selectedId = 0;
    state.lastDesc = null;
    state.orgNote = '';
    setFollow(false);
    renderOrgCard();
  }
  // La tarjeta se arma una sola vez y después sólo se actualizan sus datos: si se rehiciera entera
  // cada 250 ms, un clic que cae entre apretar y soltar se perdería (el botón ya no existiría).
  function orgCardSkeleton(card) {
    if (card.dataset.built) return;
    card.dataset.built = '1';
    card.innerHTML = `
      <div class="orghead"><b>Organismo</b> <span class="mono" data-f="id"></span>
        <button type="button" class="more" data-org="more" aria-expanded="false">tipos ▾</button>
        <button type="button" class="x" data-org="close" title="Soltar la selección (Esc)" aria-label="Soltar la selección">✕</button></div>
      <div data-f="body"></div>
      <div class="btnrow">
        <button type="button" data-org="follow"></button>
        <button type="button" data-org="next" title="Otro organismo al azar (O)">Otro</button>
        <button type="button" data-org="biggest">El más grande</button>
      </div>`;
  }
  function renderOrgCard() {
    const card = $('orgCard'), btn = $('btnFindOrg');
    if (!card) return;
    orgCardSkeleton(card);
    const q = f => card.querySelector(`[data-f="${f}"]`);
    const head = card.querySelector('.orghead'), row = card.querySelector('.btnrow');
    const bodies = !!(engine && engine.kind === 'gpu' && engine.p.bodies);
    const d = state.lastDesc, o = d && d.org;
    const show = bodies && state.selBody != null && o;
    btn.hidden = !bodies || !!show;
    if (!show) {
      card.hidden = !(bodies && state.orgNote);
      head.hidden = true; row.hidden = true;
      if (!card.hidden) q('body').innerHTML = `<p class="note">${state.orgNote}</p>`;
      clearTimeout(state.noteTimer);
      if (!card.hidden) state.noteTimer = setTimeout(() => { if (state.selBody == null) { state.orgNote = ''; renderOrgCard(); } }, 8000);
      return;
    }
    card.hidden = false; head.hidden = false; row.hidden = false;
    const dead = state.selDead;
    const names = o.open ? ['tipo 1', 'tipo 2', 'tipo 3'] : ['coraza', 'absorbente', 'motora'];
    const rows = [];
    const seg = [];
    if (o.germline) {
      rows.push({ c: GERM_CSS, label: 'Germen', n: o.counts[0], f: null });
      for (let t = 1; t <= 3; t++) if (o.counts[t] || t <= o.types) rows.push({ c: funcCss(o.funcs[t - 1]), label: `Soma ${names[t - 1]}`, n: o.counts[t], f: o.funcs[t - 1] });
    }
    for (const r of rows) if (r.n) seg.push(`<i style="flex:${r.n};background:${r.c}"></i>`);
    const pct = v => Math.round(v * 100);
    q('id').textContent = '#' + o.body;
    q('body').innerHTML = `
      ${dead ? '<p class="note">Murió. Últimos datos:</p>' : state.orgNote ? `<p class="note">${state.orgNote}</p>` : ''}
      <div class="orgsize"><b>${o.n.toLocaleString('es-ES')}</b> células${o.strategy ? ` · <span title="De qué se alimenta según su genoma (genes 16–18): luz, nutrientes disueltos o restos de células muertas">come ${o.strategy}</span>` : ''}${o.porosity != null ? ` · <span title="Porosidad del tejido según su genoma: poroso = el interior come pero se defiende peor; denso = se defiende mejor pero el interior pasa hambre">tejido ${o.porosity > 0.6 ? 'poroso' : o.porosity < 0.4 ? 'denso' : 'intermedio'} (${Math.round(o.porosity * 100)} %)</span>` : ''}${o.polarity != null ? ` · <span title="Gen de polaridad de división de su genoma: hacia afuera crece por las puntas (filamentos, ramas); a lo largo del borde crece redondo">${o.polarity > 0.25 ? 'crece por las puntas' : o.polarity < -0.25 ? 'crece redondo' : 'crecimiento mixto'}</span>` : ''}${o.adult ? ` · <span title="Desde este tamaño (heredable) cada hija del germen sale como propágulo y funda otro organismo; puede pasarse un poco">adulto desde ${Math.round(o.adult)}</span>` : ''}</div>
      ${seg.length ? `<div class="orgbar">${seg.join('')}</div>` : ''}
      ${rows.length ? `<ul class="orgtypes">${rows.map(r => `<li${r.n ? '' : ' class="off"'}>
        <span class="sw" style="background:${r.c}"></span><span>${r.label}</span><span class="mono">${r.n}</span>
        ${r.f ? `<span class="fx" title="Reparto de su esfuerzo: protección · absorción · movimiento">${pct(r.f[0])}·${pct(r.f[1])}·${pct(r.f[2])}</span>` : '<span class="fx">se divide</span>'}
      </li>`).join('')}</ul>` : ''}
      ${o.germline ? '<p class="legend">Números del soma: % protección · absorción · movimiento.</p>' : ''}`;
    const fb = row.querySelector('[data-org="follow"]');
    const following = $('follow').checked;
    fb.hidden = dead;
    fb.setAttribute('aria-pressed', String(following));
    fb.textContent = following ? 'Siguiendo' : 'Seguir';
  }
  $('orgCard').addEventListener('click', e => {
    const b = e.target.closest('button');
    if (!b) return;
    const act = b.dataset.org;
    if (act === 'close') clearOrganism();
    else if (act === 'follow') setFollow(!$('follow').checked);
    else if (act === 'next') findOrganism('find');
    else if (act === 'biggest') findOrganism('biggest');
    else if (act === 'more') {
      const open = $('orgCard').classList.toggle('open');
      b.setAttribute('aria-expanded', String(open));
      b.textContent = open ? 'tipos ▴' : 'tipos ▾';
    }
  });
  $('btnFindOrg').addEventListener('click', () => findOrganism('find'));

  function onGenomes(g) {
    state.genomes = g;
    renderLeaderboard();
  }

  function traitText(k, v) {
    const t = engine.traits[k];
    return t.fmt ? t.fmt(v) : v.toFixed(2);
  }

  function renderInspector() {
    const body = $('inspectBody');
    const d = state.lastDesc;
    if (!d) {
      body.className = 'hint';
      body.textContent = 'Usa «Inspeccionar» y haz clic en una célula para seguirla.';
      return;
    }
    const c = hueColor(d.hue);
    const col = `rgb(${(c[0] * 255) | 0},${(c[1] * 255) | 0},${(c[2] * 255) | 0})`;
    let html = '';
    if (state.selDead) html += '<div class="dead">Ha muerto sin descendencia viva. Últimos datos:</div>';
    else if (state.followNote) html += `<div class="hint" style="margin:0 0 6px">${state.followNote}</div>`;
    html += `<div class="cellhead"><span class="swatch" style="background:${col}"></span>
      <span class="mono">#${d.id}</span>
      <span class="hint" style="margin:0">hija de #${d.parent || '—'}</span></div>`;
    html += `<div class="cellstats">
      <div><b>Generación</b>${d.gen}</div>
      <div><b>Edad</b>${fmt(d.age)}</div>
      <div><b>Masa</b>${d.mass.toFixed(2)} / ${d.divMass.toFixed(1)}</div>
      <div><b>Energía</b>${d.energy.toFixed(2)}</div>
      <div><b>Velocidad máx.</b>${d.speed.toFixed(2)}</div>
      <div><b>Posición</b>${d.x | 0}, ${d.y | 0}</div>
      ${(d.extra || []).map(x => `<div><b>${x.label}</b>${x.text}</div>`).join('')}
    </div>`;
    if (engine.kind === 'gpu' && !state.selDead) {
      const following = $('follow').checked;
      const pinned = state.pinned === d.genome;
      html += `<div class="btnrow">
        <button data-act="follow" aria-pressed="${following}">${following ? 'Dejar de seguir' : 'Seguir con la cámara'}</button>
        <button data-act="highlight" aria-pressed="${pinned}">${pinned ? 'Quitar resaltado' : 'Resaltar su genoma'}</button>
      </div>`;
    }
    html += '<div class="genes">';
    for (let k = 1; k < engine.traits.length; k++) {
      const v = d.traits[k];
      html += `<span title="${engine.traits[k].desc || ''}">${engine.traits[k].label}</span>
        <span class="bar"><i style="width:${(Math.min(1, Math.max(0, v)) * 100).toFixed(0)}%"></i></span>
        <span class="v">${traitText(k, v)}</span>`;
    }
    html += '</div>';
    body.className = '';
    body.innerHTML = html;
  }
  $('inspectBody').addEventListener('click', e => {
    const act = e.target.closest('button') && e.target.closest('button').dataset.act;
    const d = state.lastDesc;
    if (!act || !d) return;
    if (act === 'follow') setFollow(!$('follow').checked);
    if (act === 'highlight') { setPinned(state.pinned === d.genome ? null : d.genome); renderInspector(); }
  });

  // ── Ranking de genomas ───────────────────────────────────────────────────
  function meter(label, v) {
    const wrap = document.createElement('span');
    wrap.className = 'meter';
    wrap.title = `${label}: ${v.toFixed(2)}`;
    const n = document.createElement('span');
    n.textContent = label;
    const b = document.createElement('span');
    b.className = 'bar';
    const i = document.createElement('i');
    i.style.width = `${Math.round(Math.min(1, Math.max(0, v)) * 100)}%`;
    b.appendChild(i);
    wrap.append(n, b);
    return wrap;
  }
  function renderLeaderboard() {
    const box = $('leaderboard');
    if (!box) return;
    const g = state.genomes;
    $('genomeCount').textContent = g ? `· ${fmt(g.distinct)} vivos` : '';
    box.replaceChildren();
    if (!g) {
      const p = document.createElement('p');
      p.className = 'hint';
      p.textContent = 'Calculando…';
      box.appendChild(p);
      return;
    }
    for (const e of g.top) {
      const row = document.createElement('div');
      row.className = 'lb-row' + (state.pinned === e.id ? ' pinned' : '');
      row.tabIndex = 0;
      const sw = document.createElement('span');
      sw.className = 'swatch';
      sw.style.background = hueCss(e.hue);
      const id = document.createElement('span');
      id.className = 'lb-id mono';
      id.textContent = `#${e.id}`;
      const meta = document.createElement('span');
      meta.className = 'lb-meta';
      meta.textContent = `${fmtCompact(e.clones)} · ${(e.share * 100).toFixed(1).replace('.', ',')} %`;
      const age = document.createElement('span');
      age.className = 'lb-age';
      age.textContent = `edad ${fmtCompact(Math.max(0, g.tick - e.born))}` + (e.parent != null ? ` · de #${e.parent}` : ' · fundador');
      const go = document.createElement('button');
      go.className = 'lb-go';
      go.textContent = 'Ir';
      go.title = 'Centrar la cámara en su colonia';
      go.addEventListener('click', ev => {
        ev.stopPropagation();
        engine.setFollow(false);
        $('follow').checked = false;
        Object.assign(engine.view, { cx: e.x, cy: e.y, zoom: Math.max(engine.view.zoom, e.spread > 0.6 ? 6 : 3) });
        engine.viewChanged = true;
        setPinned(e.id);
      });
      const share = document.createElement('span');
      share.className = 'lb-share';
      const si = document.createElement('i');
      si.style.width = `${Math.max(1, Math.round((e.clones / g.top[0].clones) * 100))}%`;
      si.style.background = hueCss(e.hue);
      share.appendChild(si);
      const meters = document.createElement('div');
      meters.className = 'lb-meters';
      meters.append(meter('dieta', e.diet), meter('adh.', e.adhesion), meter('ataque', e.attack), meter('compartir', e.sharing), meter('señal', e.emission));
      row.append(sw, id, meta, go, share, age, meters);
      row.addEventListener('pointerenter', () => { state.hoverGenome = e.id; engine.setHighlight(e.id); });
      row.addEventListener('pointerleave', () => { state.hoverGenome = null; engine.setHighlight(state.pinned); });
      row.addEventListener('click', () => setPinned(state.pinned === e.id ? null : e.id));
      row.addEventListener('keydown', ev => { if (ev.key === 'Enter') setPinned(state.pinned === e.id ? null : e.id); });
      box.appendChild(row);
    }
  }

  // ── HUD ──────────────────────────────────────────────────────────────────
  // Indicadores: los que permiten describir y reproducir el estado del sistema (tiempo, semilla,
  // demografía per cápita, diversidad, estructura trófica, multicelularidad y energía).
  const pctf = (v, d = 0) => (v * 100).toLocaleString('es-ES', { minimumFractionDigits: d, maximumFractionDigits: d }) + ' %';
  const num = (v, d = 1) => v.toLocaleString('es-ES', { minimumFractionDigits: d, maximumFractionDigits: d });
  function updateHud() {
    const s = state.lastStats;
    const season = engine.season();
    const seasonLabel = engine.p.seasonAmp === 0 ? 'sin estaciones' : season > 1.15 ? 'verano' : season < 0.85 ? 'invierno' : 'templado';
    const z = engine.view.zoom;
    const hud = $('hud');
    const btns = `<button type="button" class="hbtn" data-h="explain" aria-pressed="${state.hudMode === 'explain'}">ⓘ qué mide</button><button type="button" class="hbtn" data-h="min">▴ ocultar</button>`;
    hud.classList.toggle('min', state.hudMode === 'min');
    const explain = state.hudMode === 'explain';
    const row = (k, items, title) => `<span class="k" title="${title}">${k}</span><span class="v">${items.filter(Boolean).map(t => `<span class="it">${t}</span>`).join(' <i>·</i> ')}</span>` + (explain ? `<span class="ex">${title}</span>` : '');
    const b = (v, label) => `<b>${v}</b> ${label}`;
    let html = row('Tiempo', [
      b(fmt(engine.tick), 'ticks'),
      s ? b(fmt(s.maxGen), 'gen. máx.') : '',
      seasonLabel,
      b(fmt(+$('seed').value), 'semilla'),
    ], 'Tiempo simulado, generación más alta y semilla (con la semilla y el escenario la corrida se puede repetir)');
    if (s) {
      const n = Math.max(s.n, 1), r = state.rates;
      html += row('Población', [
        b(fmt(s.n), 'células'),
        r ? b(pctf(r.births / n, 2), 'natalidad/tick') : '',
        r ? b(pctf(r.deaths / n, 2), 'mortalidad/tick') : '',
        r ? b(((r.births - r.deaths) >= 0 ? '+' : '') + pctf((r.births - r.deaths) / n, 3), 'r/tick') : '',
      ], 'Tamaño de la población y tasas per cápita por tick; r = natalidad − mortalidad (crecimiento neto)');
      // Diversidad: número efectivo de linajes (exponencial de la entropía de Shannon, número de Hill de orden 1).
      let H = 0;
      for (const p of s.hist) if (p > 0) H -= p * Math.log(p);
      html += row('Diversidad', [
        s.genomes != null ? b(fmt(s.genomes), 'genomas') : '',
        b(num(Math.exp(H)), 'linajes efectivos'),
        b(pctf(s.predators), 'depredadoras'),
      ], 'Genomas distintos vivos; linajes efectivos = e^H (entropía de Shannon sobre el color de linaje); fracción de células depredadoras');
      if (engine.p.bodies && s.inOrg != null) {
        const inOrg = s.fates ? s.fates : null;
        const somaN = inOrg ? inOrg[1] + inOrg[2] + inOrg[3] : 0;
        const orgCells = s.inOrg * s.n;
        html += row('Organismos', [
          b(pctf(s.inOrg), 'en organismos'),
          b(pctf(s.inOrg20), 'en ≥ 20'),
          b(fmt(s.organisms), 'organismos'),
          b(fmt(Math.round(s.orgSizeCell)), 'células, tamaño medio'),
          engine.p.germline && orgCells > 0 ? b(pctf(somaN / orgCells), 'soma') : '',
        ], 'Células que viven en organismos (2 o más) y en organismos de 20 o más; número de organismos; tamaño medio del organismo en el que vive una célula; fracción de soma entre las células de organismos');
      }
      if (s.strategies) {
        const st = s.strategies, tot = Math.max(1, st[0] + st[1] + st[2] + st[3]);
        let Hs = 0;
        for (const v of st) if (v > 0) Hs -= (v / tot) * Math.log(v / tot);
        html += row('Estrategias', [
          b(pctf(st[0] / tot), 'luz'),
          b(pctf(st[1] / tot), 'nutrientes'),
          b(pctf(st[2] / tot), 'restos'),
          b(pctf(st[3] / tot), 'caza'),
          b(num(Math.exp(Hs)), 'efectivas'),
        ], 'Con recursos múltiples: fracción de células según su estrategia principal (genes 16–18; caza = dieta carnívora ≥ 0,4) y número efectivo de estrategias (e^H, de 1 a 4)');
      }
      if (s.prey) {
        // Firmas efectivas de las presas (e^H, 16 clases) y solapamiento entre lo que buscan las
        // cazadoras y lo que hay (Σ min(p, q), de 0 a 1): alto = las cazadoras siguen a las presas comunes.
        const P = s.prey, ps = P.sig.reduce((a, v) => a + v, 0), qs = P.img.reduce((a, v) => a + v, 0);
        let Hp = 0, ov = 0;
        P.sig.forEach((v, k) => { const p = v / Math.max(ps, 1); if (p > 0) Hp -= p * Math.log(p); ov += Math.min(p, P.img[k] / Math.max(qs, 1)); });
        html += row('Presas', [
          b(num(Math.exp(Hp)), 'firmas efectivas'),
          qs ? b(pctf(ov), 'solapamiento') : '',
          qs ? b(P.width.toFixed(2).replace('.', ','), 'σ media de las cazadoras') : '',
        ], 'Con depredadoras con preferencias: diversidad de firmas químicas de las presas (e^H sobre 16 clases, de 1 a 16); solapamiento entre las firmas que buscan las cazadoras y las que tienen las presas (alto = persiguen a las comunes); ancho medio de su preferencia (0,05 especialista, 0,5 generalista)');
      }
      if (s.reserve != null) html += row('Energía', [
        b(num(s.reserve, 2), 'reserva media (e/m)'),
        b(num(s.meanMass, 2), 'masa media'),
      ], 'Reserva energética media por unidad de masa (estado de condición) y masa media de las células');
    }
    html += `<span class="tech">${fmt(state.tps)} ticks/s${z > 1.01 ? ` · zoom ${num(z)}×` : ''}${btns}</span>`;
    hud.innerHTML = state.hudMode === 'min' ? '<span class="tech"><button type="button" class="hbtn" data-h="full">▾ indicadores</button></span>' : html;
    if (s) $('lineageCount').textContent = `· ${s.lineages} con >1 %`;
    const badge = $('badge');
    if (state.error && engine.kind === 'gpu') { badge.hidden = false; badge.textContent = 'ERROR GPU · ver consola'; }
    else if (s && s.n === 0) { badge.hidden = false; badge.textContent = 'EXTINCIÓN · resembrando…'; }
    else if (!state.running) { badge.hidden = false; badge.textContent = 'EN PAUSA'; }
    else badge.hidden = true;
  }

  // Los botones del panel de indicadores responden al apretar (no al soltar): el panel se
  // rehace cada 250 ms y un clic podría caer entre medio. El modo elegido se recuerda.
  state.hudMode = (() => { try { return localStorage.getItem('fsim.hud') || 'full'; } catch (e) { return 'full'; } })();
  $('hud').addEventListener('pointerdown', e => {
    const b = e.target.closest('[data-h]');
    if (!b) return;
    e.preventDefault();
    e.stopPropagation();
    state.hudMode = b.dataset.h === state.hudMode ? 'full' : b.dataset.h;
    try { localStorage.setItem('fsim.hud', state.hudMode); } catch (err) { /* sin almacenamiento */ }
    updateHud();
  });

  // Cámara con botones: acercar, alejar y vista completa (en el celular no hay rueda ni tecla 0).
  $('viewCtl').addEventListener('click', e => {
    const b = e.target.closest('[data-v]');
    if (!b || !engine) return;
    const cv = $('world');
    if (b.dataset.v === 'home') { setFollow(false); engine.resetView(); return; }
    engine.zoomAt(cv.clientWidth / 2, cv.clientHeight / 2, b.dataset.v === 'in' ? 1.6 : 1 / 1.6);
  });

  // En pantallas táctiles no hay «pasar el ratón»: tocar algo con explicación la muestra un momento.
  if (matchMedia('(hover: none)').matches) {
    const toast = document.createElement('div');
    toast.className = 'toast';
    toast.hidden = true;
    toast.setAttribute('role', 'status');
    document.body.appendChild(toast);
    let tt = 0;
    document.addEventListener('click', e => {
      const el = e.target.closest('[title]');
      if (!el || el.closest('button, select, a, canvas') || el.matches('input')) return;
      const text = el.getAttribute('title');
      if (!text || text.length < 12) return;
      toast.textContent = text;
      toast.hidden = false;
      clearTimeout(tt);
      tt = setTimeout(() => { toast.hidden = true; }, Math.min(9000, 2500 + text.length * 45));
    });
  }

  // ── Bucle ─────────────────────────────────────────────────────────────────
  function frame(now) {
    if (engine) {
      // Red de seguridad: si el escenario cambió de tamaño y el observador no avisó, se reajusta.
      if (stage.clientWidth !== Math.round(state.stageW || 0) || stage.clientHeight !== Math.round(state.stageH || 0)) layout();
      applyBrush();
      panWithKeys((now - (state.lastFrameT || now)) / 1000);
      if (now - (state.lastFx || 0) > 200) { state.lastFx = now; tickEffects(); }
      state.lastFrameT = now;
      followOrganism();
      let ticks = state.running ? state.stepsPerFrame : 0;
      if (state.stepOnce) { ticks = 1; state.stepOnce = false; }
      const pt = state.pointer;
      const cur = pt && state.tool !== 'inspect'
        ? { x: pt.x, y: pt.y, r: state.tool === 'seed' ? ui.spawn.r : ui.brush[state.tool], rgba: TOOL_COLOR[state.tool], css: rgba(TOOL_COLOR[state.tool]) }
        : null;
      const view = {
        colorMode: state.colorMode,
        showFood: $('showFood').checked,
        showSignals: $('showSignals').checked,
        trails: $('trails').checked,
        cursor: cur,
        selected: state.selectedId && !state.selDead ? { id: state.selectedId, idx: state.selIdx, body: state.selBody } : null,
      };
      state.tpsCounter += engine.frame(ticks, view);

      if (now - state.lastTpsT > 1000) {
        state.tps = (state.tpsCounter * 1000) / (now - state.lastTpsT);
        state.tpsCounter = 0;
        state.lastTpsT = now;
      }
      if (now - state.lastUi > 250) { state.lastUi = now; updateHud(); }
      if (state.selectedId && !state.selDead && now - state.lastInspect > 250) {
        state.lastInspect = now;
        engine.requestInspect(state.selBody != null
          ? { mode: 'body', body: state.selBody, id: state.selectedId }
          : { mode: 'id', id: state.selectedId });
      }
      if (now - state.lastSample > 700) { state.lastSample = now; engine.requestSample(); }
      if (minimap.visible() && now - state.lastMini > 400) { state.lastMini = now; engine.requestMini(state.colorMode); }
      minimap.drawView();
      if (state.tab === 'lineages' && engine.requestGenomes && now - state.lastGenomes > 1500) {
        state.lastGenomes = now;
        engine.requestGenomes();
      }
    }
    requestAnimationFrame(frame);
  }

  // ── Arranque ─────────────────────────────────────────────────────────────
  (async function start() {
    engine = await createEngine();
    setupForEngine();
    layout();
    // Arranca en el escenario más rico (organismos complejos) si hay WebGPU; ?escenario=id elige otro.
    const want = (location.search.match(/[?&]escenario=([\w-]+)/) || [])[1];
    const avail = PRESETS.filter(p => engine.kind === 'gpu' || !p.gpuOnly);
    const first = avail.find(p => p.id === want) || avail.find(p => p.id === 'complejos') || avail[0];
    applyPreset(first.id, false);
    reset(Math.floor(Math.random() * 1e6) + 1);
    requestAnimationFrame(frame);
    window.FSimApp = { get engine() { return engine; }, state, reset, charts, showTab };
  })().catch(err => {
    console.error(err);
    $('hud').textContent = 'Error al iniciar: ' + (err.message || err);
  });
})();
