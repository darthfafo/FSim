/*
 * FSim — motor WebGPU (modelo neuronal).
 *
 * Cada célula es una partícula con masa, energía, orientación y memoria.
 * Su conducta la decide una red neuronal (24 → 24 → 14) codificada en su
 * genoma. Los clones comparten genoma en un banco de la GPU; al dividirse,
 * con cierta probabilidad la hija recibe una copia mutada (genoma nuevo).
 *
 * Ingredientes que permiten dinámicas complejas:
 *   · adhesión entre parientes  → cadenas, membranas, cuerpos
 *   · dos señales químicas que difunden a distinta velocidad → patrones tipo Turing
 *   · memoria recurrente heredable → diferenciación (mismo genoma, distinto papel)
 *   · polaridad: se divide a lo largo de su eje → filamentos
 *   · compartir energía con parientes → cooperación
 *   · depredación (dieta carnívora) y competencia por nutrientes
 */
(function (root) {
  'use strict';

  const WG = 64;
  const BCAP = 1 << 15;         // nacimientos máximos por tick
  const SAMPLE_N = 4096;        // células muestreadas para el espacio de rasgos
  const TS = 12;                // floats por muestra
  const CTRL_N = 32, STATS_N = 128, INSP_N = 56;
  const PICK_MODES = { pick: 1, id: 2, body: 3, find: 4, biggest: 5 };
  // Red: 24 entradas → 24 ocultas (tanh) → 14 salidas. Pesos en f16, en bloques
  // vec4<u32> de 8 pesos: [cabecera] [genes de forma y función ×2] [24 filas × 3 bloques] [14 filas × 3] [sesgos ×2]
  const NI = 24, NH = 24, NO = 14;
  const HB = 4;                 // bloques antes de la red: identidad + 24 genes de forma, función y estrategia
  const OV = HB + 3 * NH;       // primer bloque de la capa de salida
  const BV = OV + 3 * NO;       // bloques de sesgos
  const GV = BV + 2;            // bloques vec4<u32> por genoma
  const GF = GV * 8;            // pesos (f16) por genoma
  const RADIUS_K = 0.55;
  const FX = 10000, DEMS = 100000;
  const MN = 192;               // resolución del minimapa (MN × MN)
  const NREG = 8;               // regiones vec4 por célula
  const GSUM_N = 16;            // u32 por genoma en el resumen para el ranking

  const WORLDS = {
    512: { MAX: 1 << 18, GMAX: 2048 },
    768: { MAX: 1 << 19, GMAX: 4096 },
    1024: { MAX: 1 << 20, GMAX: 8192 },
    // Mundo grande: el mismo tope de células que 1024 en cuatro veces la superficie (menos denso).
    2048: { MAX: 1 << 20, GMAX: 8192 },
  };

  const GPU_DEFAULTS = {
    seed: 1,
    worldSize: 1024,
    founders: 160,
    cellsPerFounder: 250,
    foodRes: 4,
    sigRes: 2,
    foodCap: 10,
    fertility: 1,
    regen: 0.05,
    diffusion: 0.2,
    seasonAmp: 0.35,
    seasonPeriod: 6000,
    patchDrift: 1,
    mutation: 1,
    mutProb: 0.02,
    brainEvery: 2,        // la red se evalúa cada N ticks (alternando células)
    reorderEvery: 64,     // cada N ticks se recolocan las células en memoria por posición
    perception: 4,
    maxNeighbors: 24,
    uptake: 0.03,
    foodYield: 1,
    growCost: 1.25,
    basal: 0.0015,
    cellCost: 0.004,
    moveCost: 0.02,
    divCost: 0.1,
    maxAge: 3000,
    recycle: 0.5,
    bite: 0.15,
    predYield: 0.7,
    attackCost: 0.003,
    shareRate: 0.05,
    emitRate: 0.08,
    emitCost: 0.002,
    adhesion: 0.25,
    groupDefense: 0.4,    // cada pariente pegado reduce el mordisco que recibe una célula
    adhCost: 0,           // energía por tick de adherirse al máximo
    adhMutual: 0,         // 0 = cada célula tira de sus parientes; 1 = la adhesión depende de ambas
    regenLogistic: 0,     // 0 = el nutriente vuelve solo a su capacidad; 1 = rebrota desde lo que queda
    adhRange: 1.8,        // alcance de la adhesión (× suma de radios); ≤1,3 = sólo vecinas en contacto
    stiffness: 1,         // rigidez del contacto: más alto = las células no se apilan
    contactInh: 0,        // inhibición por contacto: 1 = no avanzan contra las células que tocan
    crowdLimit: 0,        // presión a partir de la que una célula no se divide (0 = sin límite)
    quorum: 0,            // emisión basal de B de cada célula (señal de quórum / desecho)
    sigTox: 0,            // coste de energía por unidad de B en la posición de la célula
    bodies: false,        // modo cuerpos: adhesión y reparto sólo dentro del propio cuerpo; la red decide si suelta a la hija
    bond: 0,              // uniones: cada célula iguala su velocidad con las de su cuerpo que toca (el cuerpo se mueve entero)
    gape: 0,              // «boca»: una depredadora muerde de lleno organismos de hasta gape × su tamaño (0 = sin límite)
    exposure: 0,          // superficie: una célula rodeada por su cuerpo absorbe hasta un (1 − exposure) de nutrientes
    gapeCap: 0,           // refugio de tamaño: por encima de este tamaño, ser más grande ya no protege más (0 = sin tope)
    germline: false,      // línea germinal: la red decide si la hija es soma (no se divide) o germen
    somaBonus: 0.5,       // ventaja del soma: menos daño al ser mordido (×(1−b)) y menos mantenimiento (×(1−b/2))
    germCohesion: 0,      // adhesión extra entre células de germen: se agrupan en el centro y el soma queda fuera
    bodyGap: 0,           // borde entre organismos: células de cuerpos distintos se repelen antes de tocarse (× suma de radios)
    somaTypes: 1,         // tipos de soma: 1 = coraza; 2 = + absorbente; 3 = + motora
    typeCohesion: 0,      // adhesión homotípica según los genes de cohesión de cada tipo (organelas y capas)
    openFunctions: false, // funciones abiertas: cada tipo de soma reparte protección/absorción/movimiento según sus genes
    typeSorting: 0,       // cada tipo busca su sitio según su función: germen al centro, protección al borde
    lifeCycle: false,     // ciclo de vida: al llegar a su tamaño adulto (gen 13) el organismo suelta propágulos
    adultMin: 15,         // tamaño adulto mínimo (células): el gen añade hasta 300 más
    fragmentation: false, // los trozos separados de un organismo (menores que el principal) pasan a ser organismos nuevos
    mateStiffness: 0,     // rigidez extra entre células del mismo cuerpo: la adhesión fuerte no las apila
    depthInput: false,    // la red recibe cuán al borde de su organismo está (en vez del reloj interno)
    hetSlide: 0,          // contactos entre tipos distintos del mismo cuerpo, menos rígidos: se deslizan y se ordenan
    homoAdh: 0,           // adhesión extra entre células del mismo tipo (según su gen de cohesión), sin acercarlas más
    swapRate: 0,          // intercambios de sitio entre vecinas de distinto tipo del mismo cuerpo (transiciones T1)
    somaDivs: 0,          // divisiones que le quedan a una célula de soma recién nacida del germen (0 = el soma nunca se divide)
    somaAtSite: false,    // el soma sólo se divide si está a la profundidad que le toca según su función
    adultSpan: 300,
    porosity: false,      // gen 15: tejido poroso (el interior come, defensa débil) o denso (defensa fuerte, el interior pasa hambre)
    porForce: 0,          // (laboratorio) porosidad fija para todos, en lugar del gen 15       // margen heredable del tamaño adulto: adulto = adultMin + adultSpan · sigmoide(gen 13)
    resources: false,     // recursos múltiples: luz (con sombra), nutrientes y restos; genes 16–18 = estrategia
    lightFlux: 0.25,      // luz por casilla de campo y tick (se reparte entre las que la piden: sombra)
    lightBands: 0.85,     // 0 = luz pareja; 1 = una franja iluminada y una oscura (aguas someras y profundas)
    detDecay: 0.0003,     // fracción de los restos que se mineraliza por tick y vuelve como nutriente
    detFrac: 0.85,        // fracción de lo que deja una célula muerta que queda como restos (el resto, nutriente)
    detYield: 1,          // energía por unidad de restos (frente a 1 de los nutrientes)
    detDiff: 0.3,         // difusión de los restos relativa a la de los nutrientes (se esparcen más despacio)
    tradeoff: 2,          // compromiso entre estrategias: rendimiento = reparto^k (k > 1: especializarse rinde)
    learnRate: 0.05,      // cuánto se corre la imagen de búsqueda hacia lo que muerde, por evaluación de la red
    prefPow: 0.5,         // compromiso especialista/generalista: altura de la campana = (0,2/σ)^k
    barriers: 0,          // fracción de los bordes entre regiones cerrada por paredes (0 = sin barreras)
    regions: false,       // mundo con regiones: someras, fondo, fumarolas, arrecife y mar abierto (mapa con la semilla)
    preyPref: false,      // depredadoras con preferencias: firma (gen 19), imagen de búsqueda (20) y especificidad (21)
    cycleMin: 0,          // ciclo celular: ticks mínimos entre dos divisiones de una célula (0 = sin mínimo)
    divPolarity: false,   // gen 14: eje de división radial (filamentos, ramas) o tangencial (formas redondas)
    swapEvery: 1,         // cada cuántos ticks se proponen intercambios (cada 2 rinde menos)
    patchPow: 2,          // contraste de las manchas fértiles (más alto = islas)
    sigDA: 0.3,
    sigDecayA: 0.05,
    sigDB: 0.95,
    sigDecayB: 0.01,
    kinDist: 0.06,
    autoReseed: true,
  };

  // Rasgos que se muestrean (índices del vector de muestra).
  const TRAITS = [
    { label: 'Linaje', desc: 'Color heredado; colores parecidos son parientes.' },
    { label: 'Dieta carnívora', desc: 'Gen. Cuánto se alimenta de otras células frente a nutrientes (absorción ∝ (1−dieta)²).' },
    { label: 'Masa división', desc: 'Gen. Masa mínima para poder dividirse.', fmt: v => (2 + 6 * v).toFixed(1) },
    { label: 'Velocidad máx.', desc: 'Gen. Velocidad máxima; moverse cuesta ∝ masa·v².', fmt: v => (0.15 + 0.85 * v).toFixed(2) },
    { label: 'Adhesión', desc: 'Red neuronal. Fuerza con la que se pega a parientes.' },
    { label: 'Ataque', desc: 'Red neuronal. Intención de morder a no-parientes (efectivo según la dieta).' },
    { label: 'Compartir', desc: 'Red neuronal. Energía que cede a parientes con menos energía.' },
    { label: 'Señal A', desc: 'Red neuronal. Emisión de la señal A (corto alcance).' },
    { label: 'Señal B', desc: 'Red neuronal. Emisión de la señal B (largo alcance).' },
    { label: 'Empuje', desc: 'Red neuronal. Avance (negativo = retrocede).', fmt: v => (v * 2 - 1).toFixed(2) },
    { label: 'Memoria', desc: 'Red neuronal. Estado interno recurrente (se hereda al dividirse).', fmt: v => (v * 2 - 1).toFixed(2) },
    { label: 'Ganas de dividirse', desc: 'Red neuronal. Debe superar 0,25 para dividirse al tener masa suficiente.' },
  ];

  const COLOR_MODES = [
    { value: 'lineage', label: 'Linaje', hint: 'Color = linaje heredado. Colores parecidos son parientes.' },
    { value: 'behavior', label: 'Conducta', hint: 'Rojo = ataque · Verde = adhesión · Azul = compartir energía.' },
    { value: 'energy', label: 'Energía', hint: 'Morado = hambrienta · Amarillo = bien alimentada.' },
    { value: 'signals', label: 'Señales', hint: 'Magenta = emite A (corto alcance) · Cian = emite B (largo alcance).' },
    { value: 'state', label: 'Estado', hint: 'Color = estado de la red de cada célula (memoria y salidas). Revela capas y tipos celulares dentro de una colonia.' },
    { value: 'body', label: 'Cuerpo', hint: 'Cada organismo con su propio tono dentro del color de su linaje. El borde (pocas vecinas del mismo cuerpo) brilla más. Útil con el modo cuerpos.' },
    { value: 'trophic', label: 'Estrategia', hint: 'Cómo se alimenta cada célula (con recursos múltiples): verde = luz · azul = nutrientes · ocre = restos · rojo = caza. Las mezclas, en tonos intermedios.' },
    { value: 'signature', label: 'Firma', hint: 'Con depredadoras con preferencias: el tono es la firma química de cada célula. Las cazadoras, pálidas, llevan el tono de la firma que buscan.' },
    { value: 'celltype', label: 'Tipos', hint: 'Tipo celular (con línea germinal): gris = célula suelta · ámbar = germen de un organismo · azul = coraza · verde = absorbente · magenta = motora. Sin línea germinal, el linaje en tenue.' },
  ];

  const COLOR_MODE_INDEX = { lineage: 0, behavior: 1, energy: 2, signals: 3, state: 4, body: 5, celltype: 6, trophic: 7, signature: 8 };
  const CELL_TYPES = ['germen', 'soma · coraza (menos daño)', 'soma · absorbente (más nutrientes)', 'soma · motora (más velocidad)'];

  const REGION_NAMES = ['mar abierto', 'aguas someras', 'fondo profundo', 'fumarolas', 'arrecife'];

  // Reparto de la estrategia de alimentación en palabras: «luz 70 % · nutrientes 20 % · restos 10 %».
  function strategyText(ta) {
    const names = ['luz', 'nutrientes', 'restos'];
    return ta.map((v, k) => [v, names[k]]).sort((x, y) => y[0] - x[0]).filter(([v]) => v >= 0.08)
      .map(([v, n]) => `${n} ${Math.round(v * 100)} %`).join(' · ');
  }

  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // f32 → f16 (bits), redondeo al más cercano.
  const _f = new Float32Array(1), _u = new Uint32Array(_f.buffer);
  function toHalf(v) {
    _f[0] = v;
    const x = _u[0];
    const sign = (x >>> 16) & 0x8000;
    const exp = ((x >>> 23) & 0xff) - 112;
    const mant = x & 0x7fffff;
    if (exp <= 0) {
      if (exp < -10) return sign;
      return sign | (((mant | 0x800000) >>> (1 - exp)) + 0x1000 >>> 13);
    }
    if (exp >= 31) return sign | 0x7c00;
    return (sign | (exp << 10)) + ((mant + 0x1000) >>> 13);
  }
  function fromHalf(h) {
    const sgn = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e === 0) return sgn * m * Math.pow(2, -24);
    if (e === 31) return m ? NaN : sgn * Infinity;
    return sgn * (1 + m / 1024) * Math.pow(2, e - 15);
  }
  function packHalf(f) {
    const u = new Uint32Array(f.length / 2);
    for (let k = 0; k < u.length; k++) u[k] = (toHalf(f[2 * k]) | (toHalf(f[2 * k + 1]) << 16)) >>> 0;
    return u;
  }

  function makeLayout(size, p) {
    const cfg = WORLDS[size] || WORLDS[1024];
    const W = size, MAX = cfg.MAX, GMAX = cfg.GMAX;
    const NBX = Math.floor(W / p.perception), NB = NBX * NBX;
    const FW = Math.ceil(W / p.foodRes), FN = FW * FW;
    const SW = Math.ceil(W / p.sigRes), SN = SW * SW;
    const L = { W, MAX, GMAX, NBX, NB, FW, FN, SW, SN };
    // atom (u32 atómicos)
    L.DMG = 0; L.XFER = MAX; L.BINC = 2 * MAX; L.DEM = L.BINC + NB; L.DEP = L.DEM + FN;
    L.SDEP = L.DEP + FN; L.GREF = L.SDEP + 2 * SN; L.GACC = L.GREF + GMAX; L.CTRL = L.GACC + GMAX * 8;
    L.STATS = L.CTRL + CTRL_N; L.PICK = L.STATS + STATS_N; L.CC = L.PICK + 16; L.CCS = L.CC + MAX; L.BMX = L.CCS + MAX; L.MINI = L.BMX + MAX; L.SWP = L.MINI + 4 * MN * MN;
    L.DEML = L.SWP + MAX; L.DEMD = L.DEML + FN; L.DEPD = L.DEMD + FN; L.ATOM_N = L.DEPD + FN;
    // lists (u32)
    L.FREE = 0; L.BREQ = MAX; L.GFREE = L.BREQ + BCAP;
    L.GALLOC = L.GFREE + GMAX; L.BSTART = L.GALLOC + GMAX; L.CKEY = L.BSTART + NB + 1;
    L.LISTS_N = L.CKEY + MAX;
    // field (f32)
    L.FOOD = 0; L.FTMP = FN; L.SHR = 2 * FN; L.SIG = 3 * FN; L.STMP = L.SIG + 2 * SN;
    // recursos múltiples: parte de luz recibida, restos (y su copia) y parte de restos recibida
    L.LSHR = L.STMP + 2 * SN; L.DET = L.LSHR + FN; L.DTMP = L.DET + FN; L.DSHR = L.DTMP + FN;
    // regiones: 4 planos de pesos [someras, fondo, fumarolas, arrecife]; mar abierto = 1 − suma
    L.REGW = L.DSHR + FN;
    // barreras: en los bordes entre regiones, el cuantil (0, 1] de un ruido suave; pared si ≤ barriers
    L.WALL = L.REGW + 4 * FN; L.FIELD_N = L.WALL + FN;
    // out (u32)
    L.SAMP = 0; L.INSP = SAMPLE_N * TS; L.GSUM = L.INSP + INSP_N; L.OUT_N = L.GSUM + GMAX * GSUM_N;
    return L;
  }

  // ── WGSL ──────────────────────────────────────────────────────────────────
  // Red desenrollada: cada oculta es tanh(Σ bloques·entradas); cada salida, sesgo + Σ bloques·ocultas.
  function nnWGSL() {
    const out = [];
    const blk = k => `genomes[go + ${k}u]`;
    for (let h = 0; h < NH; h++) {
      const r = HB + 3 * h;
      out.push(`    let h${h} = tanhs(dot8(${blk(r)}, i0, i1) + dot8(${blk(r + 1)}, i2, i3) + dot8(${blk(r + 2)}, i4, i5));`);
    }
    for (let v = 0; v < NH / 4; v++) out.push(`    let hv${v} = vec4f(h${4 * v}, h${4 * v + 1}, h${4 * v + 2}, h${4 * v + 3});`);
    out.push(`    let bA = ${blk(BV)};`);
    out.push(`    let bB = ${blk(BV + 1)};`);
    out.push('    let bias0 = vec4f(unpack2x16float(bA.x), unpack2x16float(bA.y));');
    out.push('    let bias1 = vec4f(unpack2x16float(bA.z), unpack2x16float(bA.w));');
    out.push('    let bias2 = vec4f(unpack2x16float(bB.x), unpack2x16float(bB.y));');
    out.push('    let bias3 = vec4f(unpack2x16float(bB.z), unpack2x16float(bB.w));');
    const c = ['x', 'y', 'z', 'w'];
    for (let o = 0; o < NO; o++) {
      const r = OV + 3 * o;
      out.push(`    let o${o} = bias${o >> 2}.${c[o & 3]} + dot8(${blk(r)}, hv0, hv1) + dot8(${blk(r + 1)}, hv2, hv3) + dot8(${blk(r + 2)}, hv4, hv5);`);
    }
    return out.join('\n');
  }
  function constsWGSL(L, p) {
    return /* wgsl */ `
const MAXC: u32 = ${L.MAX}u;
const GMAX: u32 = ${L.GMAX}u;
const RA: u32 = 0u;
const RB: u32 = ${L.MAX}u;
const RBODY: u32 = ${2 * L.MAX}u;
const RSTATE: u32 = ${3 * L.MAX}u;
const ROUT: u32 = ${4 * L.MAX}u;
const RACT: u32 = ${5 * L.MAX}u;
const RID: u32 = ${6 * L.MAX}u;
const RAUX: u32 = ${7 * L.MAX}u;
const NBX: u32 = ${L.NBX}u;
const NB: u32 = ${L.NB}u;
const FW: u32 = ${L.FW}u;
const FN: u32 = ${L.FN}u;
const SW: u32 = ${L.SW}u;
const SN: u32 = ${L.SN}u;
const BCAP: u32 = ${BCAP}u;
const SAMPLE_N: u32 = ${SAMPLE_N}u;
const TS: u32 = ${TS}u;
const DMG: u32 = ${L.DMG}u;
const XFER: u32 = ${L.XFER}u;
const BINC: u32 = ${L.BINC}u;
const DEM: u32 = ${L.DEM}u;
const DEP: u32 = ${L.DEP}u;
const SDEP: u32 = ${L.SDEP}u;
const GREF: u32 = ${L.GREF}u;
const CTRL: u32 = ${L.CTRL}u;
const STATS: u32 = ${L.STATS}u;
const PICK: u32 = ${L.PICK}u;
const STATS_N: u32 = ${STATS_N}u;
const BSTART: u32 = ${L.BSTART}u;
const CKEY: u32 = ${L.CKEY}u;
const GACC: u32 = ${L.GACC}u;
const GSUM: u32 = ${L.GSUM}u;
const GSUM_N: u32 = ${GSUM_N}u;
const FREE: u32 = ${L.FREE}u;
const BREQ: u32 = ${L.BREQ}u;
const GFREE: u32 = ${L.GFREE}u;
const GALLOC: u32 = ${L.GALLOC}u;
const FOOD: u32 = ${L.FOOD}u;
const FTMP: u32 = ${L.FTMP}u;
const SHR: u32 = ${L.SHR}u;
const SIG: u32 = ${L.SIG}u;
const STMP: u32 = ${L.STMP}u;
const LSHR: u32 = ${L.LSHR}u;
const DET: u32 = ${L.DET}u;
const DTMP: u32 = ${L.DTMP}u;
const DSHR: u32 = ${L.DSHR}u;
const REGW: u32 = ${L.REGW}u;
const WALL: u32 = ${L.WALL}u;
const DEML: u32 = ${L.DEML}u;
const DEMD: u32 = ${L.DEMD}u;
const DEPD: u32 = ${L.DEPD}u;
const SAMP: u32 = ${L.SAMP}u;
const INSP: u32 = ${L.INSP}u;
const GV: u32 = ${GV}u;
const RADIUS_K: f32 = ${RADIUS_K};
const FX: f32 = ${FX}.0;
const DEMS: f32 = ${DEMS}.0;
const FOODRES: f32 = ${p.foodRes}.0;
const SIGRES: f32 = ${p.sigRes}.0;
const C_FREE: u32 = 0u;
const C_BIRTH: u32 = 1u;
const C_ALIVE: u32 = 2u;
const C_NEXTID: u32 = 3u;
const C_TICK: u32 = 4u;
const C_BIRTHS: u32 = 5u;
const C_DEATHS: u32 = 6u;
const C_KILLS: u32 = 7u;
const C_GFREE: u32 = 8u;
const C_GMUT: u32 = 9u;
const C_SPAWNG: u32 = 10u;
const C_SORTN: u32 = 11u;
const C_SWAPS: u32 = 12u;   // intercambios de vecinas aplicados (acumulado)
const C_SWAPC: u32 = 13u;   // propuestas con pareja candidata (acumulado)
const NONE: u32 = 0xFFFFFFFFu;
const CC: u32 = ${L.CC}u;
const CCS: u32 = ${L.CCS}u;
const BMX: u32 = ${L.BMX}u;
const MINI: u32 = ${L.MINI}u;
const SWP: u32 = ${L.SWP}u;
const MN: u32 = ${MN}u;
`;
  }

  function computeWGSL(L, p) {
    return constsWGSL(L, p) + colorWGSL() + /* wgsl */ `
struct Params {
  W: f32, H: f32, invBin: f32, foodRes: f32,
  uptake: f32, foodYield: f32, growCost: f32, basal: f32,
  cellCost: f32, moveCost: f32, divCost: f32, maxAge: f32,
  recycle: f32, bite: f32, predYield: f32, attackCost: f32,
  shareRate: f32, emitRate: f32, emitCost: f32, adhesion: f32,
  regen: f32, diffusion: f32, foodCap: f32, fertility: f32,
  seasonAmp: f32, seasonPeriod: f32, patchDrift: f32, waveNorm: f32,
  mutation: f32, mutProb: f32, perception: f32, maxNeighbors: f32,
  kinDist: f32, sigRes: f32, sigDA: f32, sigDecayA: f32,
  sigDB: f32, sigDecayB: f32, brainEvery: f32, groupDefense: f32,
  toolX: f32, toolY: f32, toolR: f32, toolAmount: f32,
  pickX: f32, pickY: f32, pickR: f32, patchPow: f32,
  spawnCount: u32, selBody: u32, pickMode: u32, selId: u32,
  frameSeed: u32, adhCost: f32, adhMutual: f32, regenLogistic: f32,
  waves: array<vec4f, 6>,
  amps: array<vec4f, 2>,
  adhRange: f32, stiffness: f32, contactInh: f32, crowdLimit: f32,
  quorum: f32, sigTox: f32, bodies: f32, bond: f32,
  gape: f32, exposure: f32, gapeCap: f32, miniMode: f32,
  germline: f32, somaBonus: f32, germCohesion: f32, bodyGap: f32,
  somaTypes: f32, typeCohesion: f32, openFunctions: f32, typeSorting: f32,
  lifeCycle: f32, adultMin: f32, fragmentation: f32, mateStiffness: f32,
  depthInput: f32, hetSlide: f32, homoAdh: f32, swapRate: f32,
  somaDivs: f32, somaAtSite: f32, divPolarity: f32, polForce: f32,
  adultSpan: f32, porosity: f32, porForce: f32, cycleMin: f32,
  resources: f32, lightFlux: f32, lightBands: f32, detDecay: f32,
  detFrac: f32, tradeoff: f32, detDiff: f32, detYield: f32,
  preyPref: f32, prefPow: f32, learnRate: f32, regions: f32,
  barriers: f32, bpad0: f32, bpad1: f32, bpad2: f32,
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read_write> cells: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> metaB: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> atom: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> lists: array<u32>;
@group(0) @binding(5) var<storage, read_write> field: array<f32>;
@group(0) @binding(6) var<storage, read_write> genomes: array<vec4u>;
@group(0) @binding(7) var<storage, read_write> outb: array<u32>;
// Células ordenadas por cubeta (ver scatterCells): posición, tono|cuerpo, masa, velocidad, energía, ataque, soma, tamaño, índice, defensa, adhesión.
@group(0) @binding(8) var<storage, read_write> slots: array<vec4f>;

var<private> rs: u32;

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn seedRng(a: u32, b: u32) { rs = pcg(a ^ pcg(b + 0x9e3779b9u)); }
fn rnd() -> f32 { rs = pcg(rs); return f32(rs >> 8u) * (1.0 / 16777216.0); }
fn gauss() -> f32 {
  let u = max(rnd(), 1e-7);
  let v = rnd();
  return sqrt(-2.0 * log(u)) * cos(6.2831853 * v);
}
fn wrapf(v: f32, L: f32) -> f32 {
  var x = v - floor(v / L) * L;
  if (x >= L || x < 0.0) { x = 0.0; }
  return x;
}
fn wrapd(d: vec2f) -> vec2f {
  var r = d;
  let hw = P.W * 0.5;
  if (r.x > hw) { r.x -= P.W; } else if (r.x < -hw) { r.x += P.W; }
  if (r.y > hw) { r.y -= P.W; } else if (r.y < -hw) { r.y += P.W; }
  return r;
}
// tanh acotado: en la GPU tanh(x) con |x| grande puede salir ∞/∞ = NaN (células «zombi»).
fn tanhs(x: f32) -> f32 { return tanh(clamp(x, -15.0, 15.0)); }
// NaN o ∞ por bits (las comparaciones con NaN pueden optimizarse en la GPU).
fn notFinite(x: f32) -> bool { return (bitcast<u32>(x) & 0x7FFFFFFFu) >= 0x7F800000u; }
fn tickNow() -> u32 { return atomicLoad(&atom[CTRL + C_TICK]); }
// Lee y vacía un acumulador atómico (sólo cuando nadie suma en la misma pasada).
fn takeAtom(k: u32) -> u32 {
  let v = atomicLoad(&atom[k]);
  if (v != 0u) { atomicStore(&atom[k], 0u); }
  return v;
}
fn binIndex(p: vec2f) -> u32 {
  let bx = min(u32(p.x * P.invBin), NBX - 1u);
  let by = min(u32(p.y * P.invBin), NBX - 1u);
  return by * NBX + bx;
}
fn foodIdx(p: vec2f) -> u32 {
  let x = min(u32(p.x / FOODRES), FW - 1u);
  let y = min(u32(p.y / FOODRES), FW - 1u);
  return y * FW + x;
}
fn sigIdx(p: vec2f) -> u32 {
  let x = min(u32(p.x / SIGRES), SW - 1u);
  let y = min(u32(p.y / SIGRES), SW - 1u);
  return y * SW + x;
}
fn hueDist(a: f32, b: f32) -> f32 {
  var d = abs(a - b);
  if (d > 0.5) { d = 1.0 - d; }
  return d;
}
fn idFromGenome(g: u32) -> vec4f {
  let hd = genomes[g * GV];
  let h0 = unpack2x16float(hd.x);
  let h1 = unpack2x16float(hd.y);
  return vec4f(h0.x, h0.y, 2.0 + 6.0 * h1.x, 0.15 + 0.85 * h1.y);
}
// Producto escalar de 8 pesos f16 (un bloque) con 8 valores.
fn dot8(v: vec4u, a: vec4f, b: vec4f) -> f32 {
  return dot(vec4f(unpack2x16float(v.x), unpack2x16float(v.y)), a)
       + dot(vec4f(unpack2x16float(v.z), unpack2x16float(v.w)), b);
}
// Lo que una célula percibe como alimento en una casilla: mezcla de nutrientes, restos y luz
// según su estrategia (la luz, llevada a la escala de los nutrientes).
fn eatField(k: u32, eff: vec3f) -> f32 {
  var v = eff.y * field[FOOD + k];
  if (P.resources > 0.5) { v += eff.z * field[DET + k] + eff.x * lightAt(k) * 0.5 * P.foodCap / max(P.lightFlux, 1e-3); }
  return v;
}
fn eatGrad(idx: u32, eff: vec3f) -> vec2f {
  let n = FW;
  let x = idx % n; let y = idx / n;
  let l = select(x - 1u, n - 1u, x == 0u);
  let r = select(x + 1u, 0u, x == n - 1u);
  let u = select(y - 1u, n - 1u, y == 0u);
  let d = select(y + 1u, 0u, y == n - 1u);
  return vec2f(eatField(y * n + r, eff) - eatField(y * n + l, eff), eatField(d * n + x, eff) - eatField(u * n + x, eff));
}
// Gradiente centrado en una rejilla toroidal cuadrada de lado n.
fn grad(base: u32, n: u32, idx: u32) -> vec2f {
  let x = idx % n; let y = idx / n;
  let l = select(x - 1u, n - 1u, x == 0u);
  let r = select(x + 1u, 0u, x == n - 1u);
  let u = select(y - 1u, n - 1u, y == 0u);
  let d = select(y + 1u, 0u, y == n - 1u);
  return vec2f(field[base + y * n + r] - field[base + y * n + l], field[base + d * n + x] - field[base + u * n + x]);
}
fn lap(base: u32, n: u32, idx: u32) -> f32 {
  let x = idx % n; let y = idx / n;
  let l = select(x - 1u, n - 1u, x == 0u);
  let r = select(x + 1u, 0u, x == n - 1u);
  let u = select(y - 1u, n - 1u, y == 0u);
  let d = select(y + 1u, 0u, y == n - 1u);
  return 0.25 * (field[base + y * n + l] + field[base + y * n + r] + field[base + u * n + x] + field[base + d * n + x]);
}

// ── Rejilla espacial ─────────────────────────────────────────────────────────
@compute @workgroup_size(${WG}) fn clearBins(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < NB) { atomicStore(&atom[BINC + gid.x], 0u); }
}

// 1) Cada célula viva se apunta en su cubeta y recuerda su posición dentro de ella.
@compute @workgroup_size(${WG}) fn countCells(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= MAXC) { return; }
  if (metaB[i].w == 0u) { return; }
  let b = binIndex(cells[RA + i].xy);
  let off = atomicAdd(&atom[BINC + b], 1u);
  lists[CKEY + i] = (b << 16u) | min(off, 65535u);
}

// 2) Suma prefija de los contadores (un solo grupo de 256 hilos).
var<workgroup> wsum: array<u32, 256>;
@compute @workgroup_size(256) fn scanBins(@builtin(local_invocation_id) lid: vec3u) {
  let t = lid.x;
  let chunk = (NB + 255u) / 256u;
  let b0 = min(t * chunk, NB);
  let b1 = min(b0 + chunk, NB);
  var own = 0u;
  for (var b = b0; b < b1; b++) { own += atomicLoad(&atom[BINC + b]); }
  wsum[t] = own;
  workgroupBarrier();
  for (var o = 1u; o < 256u; o = o * 2u) {
    var v = 0u;
    if (t >= o) { v = wsum[t - o]; }
    workgroupBarrier();
    wsum[t] += v;
    workgroupBarrier();
  }
  var run = wsum[t] - own;
  for (var b = b0; b < b1; b++) {
    lists[BSTART + b] = run;
    run += atomicLoad(&atom[BINC + b]);
  }
  if (t == 255u) {
    lists[BSTART + NB] = wsum[255];
    atomicStore(&atom[CTRL + C_SORTN], wsum[255]);
  }
}

// Tamaño de los organismos: componentes conexas de células del mismo cuerpo que se tocan.
// Cada 64 ticks: etiqueta = índice propio, enganche al menor índice vecino y salto de punteros.
// Así un cuerpo cuenta sólo sus células unidas (los fragmentos sueltos con el mismo id no suman).
fn ccRoot(i: u32) -> u32 {
  var r = atomicLoad(&atom[CC + i]);
  for (var k = 0u; k < 12u; k++) {
    let n = atomicLoad(&atom[CC + r]);
    if (n == r) { break; }
    r = n;
  }
  return r;
}
fn bodySize(i: u32) -> f32 { return max(f32(atomicLoad(&atom[CCS + ccRoot(i)])), 1.0); }
// RAUX.w empaqueta (presión, tamaño de su organismo) en dos f16: el tamaño viaja con la célula
// al reordenar y se lee de una vez (sin recorrer etiquetas).
fn auxW(p: f32, size: f32) -> f32 { return bitcast<f32>(pack2x16float(vec2f(min(p, 60000.0), min(size, 60000.0)))); }
fn cellSize(i: u32) -> f32 { return max(unpack2x16float(bitcast<u32>(cells[RAUX + i].w)).y, 1.0); }
// Tamaño que cuenta para la boca: con refugio, más allá de gapeCap no protege más.
fn gapeOf(w: f32) -> f32 { let z = max(unpack2x16float(bitcast<u32>(w)).y, 1.0); return select(z, min(z, P.gapeCap), P.gapeCap > 0.0); }
// slot1.z: índice de la célula (20 bits) | tipo celular (2 bits) | protección frente a mordiscos (7 bits).
fn sIdx(z: f32) -> u32 { return bitcast<u32>(z) & 0xFFFFFu; }
fn sFate(z: f32) -> u32 { return (bitcast<u32>(z) >> 20u) & 3u; }
fn sArmor(z: f32) -> f32 { return f32((bitcast<u32>(z) >> 22u) & 127u) / 127.0; }
fn pk(a: f32, b: f32) -> f32 { return bitcast<f32>(pack2x16float(vec2f(clamp(a, -60000.0, 60000.0), clamp(b, -60000.0, 60000.0)))); }
fn upk(x: f32) -> vec2f { return unpack2x16float(bitcast<u32>(x)); }
@compute @workgroup_size(${WG}) fn ccInit(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < MAXC) { atomicStore(&atom[CC + gid.x], gid.x); atomicStore(&atom[CCS + gid.x], 0u); }
}
@compute @workgroup_size(${WG}) fn ccHook(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x;
  if (t >= atomicLoad(&atom[CTRL + C_SORTN])) { return; }
  let s0 = slots[t * 2u];
  let i = sIdx(slots[t * 2u + 1u].z);
  let bidI = bitcast<u32>(s0.z) >> 16u;
  let ri = RADIUS_K * sqrt(max(upk(s0.w).x, 0.1));
  var li = ccRoot(i);
  let b0 = binIndex(s0.xy);
  let bx = b0 % NBX;
  let by = b0 / NBX;
  var checked = 0u;
  let maxN = u32(P.maxNeighbors);
  for (var oy = 0u; oy < 3u; oy++) {
    let yy = (by + NBX + oy - 1u) % NBX;
    for (var ox = 0u; ox < 3u; ox++) {
      let b = yy * NBX + (bx + NBX + ox - 1u) % NBX;
      let e1 = lists[BSTART + b + 1u];
      for (var q = lists[BSTART + b]; q < e1; q++) {
        if (checked >= maxN) { break; }
        let n0 = slots[q * 2u];
        let d = wrapd(n0.xy - s0.xy);
        let d2 = dot(d, d);
        if (d2 > P.perception * P.perception) { continue; }
        checked++;
        if ((bitcast<u32>(n0.z) >> 16u) != bidI) { continue; }
        let rr = (ri + RADIUS_K * sqrt(max(upk(n0.w).x, 0.1))) * 1.3;
        if (d2 > rr * rr) { continue; }
        let j = sIdx(slots[q * 2u + 1u].z);
        if (j == i) { continue; }
        let lj = atomicLoad(&atom[CC + j]);
        if (lj < li) { atomicMin(&atom[CC + li], lj); li = lj; }
        else if (li < lj) { atomicMin(&atom[CC + lj], li); }
      }
    }
  }
}
@compute @workgroup_size(${WG}) fn ccJump(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= MAXC || metaB[i].w == 0u) { return; }
  atomicStore(&atom[CC + i], ccRoot(i));
}
@compute @workgroup_size(${WG}) fn ccSize(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= MAXC || metaB[i].w == 0u) { return; }
  let w = unpack2x16float(bitcast<u32>(cells[RAUX + i].w));
  cells[RAUX + i].w = auxW(w.x, bodySize(i));
}
// Fragmentación: para cada organismo se anota su trozo conectado más grande; los trozos menores
// pasan a ser organismos nuevos (el principal conserva su identificador y su color).
fn bidSlot(b: u32) -> u32 { return pcg(b) & (MAXC - 1u); }
@compute @workgroup_size(${WG}) fn fragClear(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < MAXC) { atomicStore(&atom[BMX + gid.x], 0u); }
}
@compute @workgroup_size(${WG}) fn fragMax(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= MAXC || metaB[i].w == 0u) { return; }
  let b = bitcast<u32>(cells[RAUX + i].z);
  atomicMax(&atom[BMX + bidSlot(b)], atomicLoad(&atom[CCS + ccRoot(i)]));
}
@compute @workgroup_size(${WG}) fn fragSplit(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= MAXC || metaB[i].w == 0u) { return; }
  let b = bitcast<u32>(cells[RAUX + i].z);
  let r = ccRoot(i);
  if (atomicLoad(&atom[CCS + r]) < atomicLoad(&atom[BMX + bidSlot(b)])) {
    // Identificador nuevo del trozo, igual para todas sus células (bits 29–30 = 01: nunca forma NaN).
    let nb = (pcg(b ^ pcg(r + 0x9E3779B9u)) & 0x1FFFFFFFu) | 0x20000000u;
    cells[RAUX + i].z = bitcast<f32>(nb);
  }
}
@compute @workgroup_size(${WG}) fn ccCount(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= MAXC || metaB[i].w == 0u) { return; }
  atomicAdd(&atom[CCS + ccRoot(i)], 1u);
}

// 3) Copia compacta de cada célula en su hueco: las vecinas quedan contiguas en memoria.
@compute @workgroup_size(${WG}) fn scatterCells(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= MAXC) { return; }
  if (metaB[i].w == 0u) { return; }
  let key = lists[CKEY + i];
  let q = (lists[BSTART + (key >> 16u)] + (key & 0xFFFFu)) * 2u;
  let pv = cells[RA + i];
  let idv = cells[RID + i];
  let body = cells[RBODY + i];
  let ou = cells[ROUT + i];
  // .z empaqueta el tono (f16, 16 bits bajos) y el cuerpo (16 bits altos).
  let aux = cells[RAUX + i];
  let bid = bitcast<u32>(aux.z) & 0xFFFFu;
  let hz = (pack2x16float(vec2f(idv.x, 0.0)) & 0xFFFFu) | (bid << 16u);
  // Todo lo que una vecina necesita saber de esta célula va aquí, para no leer memoria suelta:
  // [x, y, tono|cuerpo, (masa, vx)] [(energía, vy), (ataque·dieta, tamaño para la boca), índice|tipo|protección, (defensa, adhesión)]
  let bodies = P.bodies > 0.5;
  // Tipo celular (2 bits altos de la generación): 0 germen, 1–3 soma.
  let fate = select(0u, metaB[i].z >> 30u, bodies && P.germline > 0.5);
  let armor = select(0.0, P.somaBonus * funcLevels(metaB[i].w - 1u, fate, P.openFunctions > 0.5).x, fate != 0u);
  let ix = i | (fate << 20u) | (u32(clamp(armor, 0.0, 1.0) * 127.0 + 0.5) << 22u);
  let gs = select(1.0, gapeOf(aux.w), bodies && P.gape > 0.0);
  let def = min(aux.x * ou.x, 60000.0);
  slots[q] = vec4f(pv.x, pv.y, bitcast<f32>(hz), pk(body.x, pv.z));
  slots[q + 1u] = vec4f(pk(body.y, pv.w), pk(ou.y * idv.y, gs), bitcast<f32>(ix), pk(def, ou.x));
}

// ── Reordenación espacial ────────────────────────────────────────────────────
// Cada cierto número de ticks las células vivas se recolocan en memoria en orden de
// cubeta: las vecinas en el espacio pasan a ser vecinas en memoria y todas las
// pasadas (pensar, metabolismo, dibujar) leen de forma mucho más coherente.
@compute @workgroup_size(${WG}) fn orderInit(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x;
  if (t >= atomicLoad(&atom[CTRL + C_SORTN])) { return; }
  lists[CKEY + t] = sIdx(slots[t * 2u + 1u].z);
}
fn gatherPair(t: u32, ra: u32, rb: u32) {
  if (t >= atomicLoad(&atom[CTRL + C_SORTN])) { return; }
  let i = lists[CKEY + t];
  slots[t * 2u] = cells[ra + i];
  slots[t * 2u + 1u] = cells[rb + i];
}
fn putPair(t: u32, ra: u32, rb: u32) {
  if (t >= atomicLoad(&atom[CTRL + C_SORTN])) { return; }
  cells[ra + t] = slots[t * 2u];
  cells[rb + t] = slots[t * 2u + 1u];
}
@compute @workgroup_size(${WG}) fn gather0(@builtin(global_invocation_id) gid: vec3u) { gatherPair(gid.x, RA, RBODY); }
@compute @workgroup_size(${WG}) fn put0(@builtin(global_invocation_id) gid: vec3u) { putPair(gid.x, RA, RBODY); }
@compute @workgroup_size(${WG}) fn gather1(@builtin(global_invocation_id) gid: vec3u) { gatherPair(gid.x, RSTATE, ROUT); }
@compute @workgroup_size(${WG}) fn put1(@builtin(global_invocation_id) gid: vec3u) { putPair(gid.x, RSTATE, ROUT); }
@compute @workgroup_size(${WG}) fn gather2(@builtin(global_invocation_id) gid: vec3u) { gatherPair(gid.x, RACT, RID); }
@compute @workgroup_size(${WG}) fn put2(@builtin(global_invocation_id) gid: vec3u) { putPair(gid.x, RACT, RID); }
@compute @workgroup_size(${WG}) fn gather3(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x;
  if (t >= atomicLoad(&atom[CTRL + C_SORTN])) { return; }
  let i = lists[CKEY + t];
  slots[t * 2u] = cells[RAUX + i];
  slots[t * 2u + 1u] = bitcast<vec4f>(metaB[i]);
}
@compute @workgroup_size(${WG}) fn put3(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x;
  if (t >= MAXC) { return; }
  let n = atomicLoad(&atom[CTRL + C_SORTN]);
  if (t < n) {
    cells[RAUX + t] = slots[t * 2u];
    metaB[t] = bitcast<vec4u>(slots[t * 2u + 1u]);
  } else {
    metaB[t] = vec4u(0u);
  }
}
// La lista de huecos libres pasa a ser [MAX-1 … n]: los nacimientos rellenan desde n.
@compute @workgroup_size(${WG}) fn freeRebuild(@builtin(global_invocation_id) gid: vec3u) {
  let k = gid.x;
  if (k >= MAXC) { return; }
  let n = atomicLoad(&atom[CTRL + C_SORTN]);
  if (k < MAXC - n) { lists[FREE + k] = MAXC - 1u - k; }
  if (k == 0u) { atomicStore(&atom[CTRL + C_FREE], MAXC - n); atomicStore(&atom[CTRL + C_ALIVE], n); }
}

// ── Percepción, red neuronal y acciones ──────────────────────────────────────
// Se lanza en orden espacial: hilos vecinos comparten caché y, casi siempre, genoma.
@compute @workgroup_size(${WG}) fn think(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x;
  if (t >= atomicLoad(&atom[CTRL + C_SORTN])) { return; }
  thinkCell(sIdx(slots[t * 2u + 1u].z), brainTurn(t));
}

// Turno de la red: se reparte por grupos de 32 hilos para no dividir un grupo SIMD.
fn brainTurn(t: u32) -> bool {
  let be = max(u32(P.brainEvery), 1u);
  return ((t >> 5u) + tickNow()) % be == 0u;
}

// ── Intercambio de vecinas (reordenamiento del tejido, como las transiciones T1 o el modelo de Potts) ──
// En un tejido rígido las células no pueden adelantarse unas a otras, así que los dominios de un mismo
// tipo no llegan a formarse. Cada tick, la mitad de las células (las «proponentes», al azar) elige una
// vecina de otro tipo del mismo cuerpo y propone cambiar de sitio con ella si así ganan contactos con
// su propio tipo. La ganancia se pondera con 1 + el gen de cohesión de cada tipo: la evolución puede
// reforzar que un tipo se agrupe. Cada receptora acepta a lo sumo una propuesta (la de mayor prioridad).
fn swapParity(i: u32, t: u32) -> u32 { return pcg(i ^ pcg(t * 0x2545F491u)) & 1u; }
@compute @workgroup_size(${WG}) fn swapPropose(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= MAXC || P.swapRate <= 0.0 || P.germline < 0.5 || P.bodies < 0.5) { return; }
  let mt = metaB[i];
  if (mt.w == 0u) { return; }
  // Una célula suelta no tiene con quién intercambiarse: sale antes de recorrer a sus vecinas.
  if (cellSize(i) < 3.0) { return; }
  let t = atomicLoad(&atom[CTRL + C_TICK]);
  if (swapParity(i, t) != 0u) { return; }
  seedRng(i, t ^ 0x51u);
  if (rnd() >= P.swapRate) { return; }
  let g = mt.w - 1u;
  let fa = mt.z >> 30u;
  let pa = cells[RA + i].xy;
  let ra = RADIUS_K * sqrt(max(cells[RBODY + i].x, 0.1));
  let bid = bitcast<u32>(cells[RAUX + i].z) & 0xFFFFu;
  let b0 = binIndex(pa);
  let bx = b0 % NBX;
  let by = b0 / NBX;
  let R2 = P.perception * P.perception;
  // 1) Una vecina en contacto, del mismo cuerpo y de otro tipo, que sea receptora (al azar entre ellas).
  var j = NONE;
  var fb = 0u;
  var pb = vec2f(0.0);
  var cand = 0.0;
  for (var oy = 0u; oy < 3u; oy++) {
    let yy = (by + NBX + oy - 1u) % NBX;
    for (var ox = 0u; ox < 3u; ox++) {
      let b = yy * NBX + (bx + NBX + ox - 1u) % NBX;
      for (var s = lists[BSTART + b]; s < lists[BSTART + b + 1u]; s++) {
        let n0 = slots[s * 2u];
        if ((bitcast<u32>(n0.z) >> 16u) != bid) { continue; }
        let n1 = slots[s * 2u + 1u];
        let k = sIdx(n1.z);
        let fk = sFate(n1.z);
        if (k == i || fk == fa || swapParity(k, t) != 1u) { continue; }
        let dd = length(wrapd(n0.xy - pa));
        if (dd > (ra + RADIUS_K * sqrt(max(upk(n0.w).x, 0.1))) * 1.25) { continue; }
        cand += 1.0;
        if (rnd() * cand < 1.0) { j = k; fb = fk; pb = n0.xy; }
      }
    }
  }
  if (j == NONE) { return; }
  atomicAdd(&atom[CTRL + C_SWAPC], 1u);
  // 2) Contactos con cada tipo en los dos sitios (sin contar a la pareja).
  let dpb = wrapd(pb - pa);
  var aA = 0.0; var aB = 0.0; var bA = 0.0; var bB = 0.0;
  var seen = 0u;
  for (var oy = 0u; oy < 3u; oy++) {
    let yy = (by + NBX + oy - 1u) % NBX;
    for (var ox = 0u; ox < 3u; ox++) {
      let b = yy * NBX + (bx + NBX + ox - 1u) % NBX;
      for (var s = lists[BSTART + b]; s < lists[BSTART + b + 1u]; s++) {
        let n0 = slots[s * 2u];
        if ((bitcast<u32>(n0.z) >> 16u) != bid) { continue; }
        let d = wrapd(n0.xy - pa);
        if (dot(d, d) > R2) { continue; }
        let n1 = slots[s * 2u + 1u];
        let k = sIdx(n1.z);
        if (k == i || k == j) { continue; }
        let fk = sFate(n1.z);
        if (fk != fa && fk != fb) { continue; }
        seen++;
        if (seen > 48u) { break; }
        let c = (ra + RADIUS_K * sqrt(max(upk(n0.w).x, 0.1))) * 1.25;
        let inA = select(0.0, 1.0, length(d) < c);
        let inB = select(0.0, 1.0, length(d - dpb) < c);
        if (fk == fa) { aA += inA; aB += inB; } else { bA += inA; bB += inB; }
      }
    }
  }
  // Peso de cada tipo: 1 más su gen de cohesión (la evolución puede reforzar el agrupamiento de un
  // tipo). Con sólo el gen el empuje era demasiado débil: los genes suelen quedar cerca de cero.
  let wa = 1.0 + clamp(gene(g, fa), 0.0, 2.0);
  let wb = 1.0 + clamp(gene(g, fb), 0.0, 2.0);
  let dE = wa * (aB - aA) + wb * (bA - bB);
  // Sólo si gana contactos con su tipo (aceptar también los neutros, como una temperatura, no ayudó).
  if (dE < 0.5) { return; }
  let prio = (min(u32(max(dE, 0.0) * 64.0), 2047u) << 21u) | ((pcg(i ^ t) & 1u) << 20u);
  atomicMax(&atom[SWP + j], prio | i | 0x80000000u);
}
@compute @workgroup_size(${WG}) fn swapApply(@builtin(global_invocation_id) gid: vec3u) {
  let j = gid.x;
  if (j >= MAXC) { return; }
  let v = atomicLoad(&atom[SWP + j]);
  if (v == 0u) { return; }
  atomicStore(&atom[SWP + j], 0u);
  let i = v & 0xFFFFFu;
  if (metaB[i].w == 0u || metaB[j].w == 0u) { return; }
  atomicAdd(&atom[CTRL + C_SWAPS], 1u);
  let pi = cells[RB + i];
  let pj = cells[RB + j];
  cells[RB + i] = vec4f(pj.xy, pi.zw);
  cells[RB + j] = vec4f(pi.xy, pj.zw);
}

fn thinkCell(i: u32, thinkNow: bool) {
  let mt = metaB[i];
  if (mt.w == 0u) { return; }
  let g = mt.w - 1u;
  let pv = cells[RA + i];
  let body = cells[RBODY + i];
  let st = cells[RSTATE + i];
  let po = cells[ROUT + i];
  let act = cells[RACT + i];
  let idv = cells[RID + i];
  let aux = cells[RAUX + i];
  let bidI = bitcast<u32>(aux.z) & 0xFFFFu;
  let bodyMode = P.bodies > 0.5;
  // Línea germinal: el bit alto de la generación marca el soma (no se divide).
  let germMode = P.germline > 0.5 && bodyMode;
  let fate = select(0u, mt.z >> 30u, germMode);   // 0 germen, 1–3 tipos de soma
  let soma = fate != 0u;
  let myL = funcLevels(g, fate, P.openFunctions > 0.5);   // protección, absorción, movimiento
  let myCoh = select(0.0, clamp(gene(g, fate), 0.0, 2.0), germMode && (P.typeCohesion > 0.0 || P.homoAdh > 0.0));
  let useGape = P.gape > 0.0 && bodyMode;

  let m = body.x;
  let e = body.y;
  let ri = RADIUS_K * sqrt(m);
  let hueI = idv.x;
  let diet = idv.y;
  let adh = po.x;
  let att = po.y * diet;
  // El soma no se reproducirá nunca: cede su excedente a su cuerpo (alimenta al germen).
  let shareBudget = select(po.z * P.shareRate * max(e, 0.0), P.shareRate * 3.0 * max(e - 0.4 * m, 0.0), soma);
  let eRatio = e / m;
  let R2 = P.perception * P.perception;
  let maxN = u32(P.maxNeighbors);

  var sep = vec2f(0.0);
  var push = vec2f(0.0);
  var kinV = vec2f(0.0);
  var kinL = 0.0;
  var kinT = vec3f(0.0);   // tensor de direcciones a las vecinas del cuerpo (xx, yy, xy): eje local del tejido
  // Polaridad (gen 14): eje propio de la célula y cuánto se pega por los polos (> 0) o por los costados (< 0).
  // (polForce ≠ 0: prueba de laboratorio con la misma polaridad para todos.)
  let polG = select(0.0, select(tanhs(gene(g, 14u)), P.polForce, P.polForce != 0.0), germMode && P.divPolarity > 0.5);
  let axI = vec2f(cos(body.w), sin(body.w));
  // Porosidad (gen 15, heredable): cuánto contacto real hay con cada vecina del cuerpo. Un tejido
  // poroso deja llegar el alimento al interior (con exposición) pero protege poco (la defensa en
  // grupo cuenta contactos); uno denso protege bien y su interior come menos. Es un compromiso:
  // qué conviene depende de cuánta depredación y cuánta comida haya.
  let porOn = germMode && P.porosity > 0.5;
  let porI = select(0.0, select(1.0 / (1.0 + exp(-2.0 * gene(g, 15u))), P.porForce, P.porForce > 0.0), porOn);
  let contactF = 1.0 - 0.8 * porI;
  var forV = vec2f(0.0);
  var nN = 0.0;
  var nK = 0.0;
  var gain = 0.0;
  // RSTATE.z = [daño reciente, imagen de búsqueda aprendida] (dos f16). La imagen se corre hacia la
  // firma de lo que la célula muerde: el «aprendizaje» de la imagen de búsqueda (Tinbergen).
  let stz = unpack2x16float(bitcast<u32>(st.z));
  var lv = vec2f(0.0);
  var spent = 0.0;
  var kinTouch = 0.0;
  var mv = vec2f(0.0);
  var mw = 0.0;

  let b0 = binIndex(pv.xy);
  let bx = b0 % NBX;
  let by = b0 / NBX;
  var checked = 0u;
  var binTot = 0u;
  var pressure = 0.0;
  for (var oy = 0u; oy < 3u; oy++) {
    let yy = (by + NBX + oy - 1u) % NBX;
    for (var ox = 0u; ox < 3u; ox++) {
      let xx = (bx + NBX + ox - 1u) % NBX;
      let b = yy * NBX + xx;
      let s0 = lists[BSTART + b];
      let s1 = lists[BSTART + b + 1u];
      binTot += s1 - s0;
      for (var s = s0; s < s1; s++) {
        if (checked >= maxN) { break; }
        let q = s * 2u;
        let n0 = slots[q];
        let d = wrapd(n0.xy - pv.xy);
        let d2 = dot(d, d);
        if (d2 > R2) { continue; }
        let n1 = slots[q + 1u];
        let j = sIdx(n1.z);
        let fateJ = sFate(n1.z);
        if (j == i) { continue; }
        let nw = unpack2x16float(bitcast<u32>(n1.w));
        checked++;
        let zb = bitcast<u32>(n0.z);
        // kin = mismo linaje (no se muerden); mate = mismo cuerpo en modo cuerpos (si no, = kin):
        // adhesión, reparto de energía, defensa y sentidos de «pariente» van por cuerpo.
        let kin = hueDist(unpack2x16float(zb & 0xFFFFu).x, hueI) < P.kinDist;
        let mate = select(kin, (zb >> 16u) == bidI, bodyMode);
        nN += 1.0;
        if (mate) { nK += 1.0; kinV += d; kinL += sqrt(d2); kinT += vec3f(d.x * d.x, d.y * d.y, d.x * d.y) / (d2 + 1e-4); } else { forV += d; }
        let mv0 = upk(n0.w);
        let mj = max(mv0.x, 0.1);
        // Mismo tipo celular y mismo cuerpo: se compactan más según su gen de cohesión (adhesión
        // diferencial: así el tipo más cohesivo se agrupa en dominios y ocupa su sitio).
        let sameT = mate && germMode && fateJ == fate;
        let rr = (ri + RADIUS_K * sqrt(mj)) * select(1.0, 1.0 / (1.0 + 0.3 * P.typeCohesion * myCoh), sameT) * select(1.0, 1.0 + 0.22 * porI, mate && porOn);
        let dist = sqrt(d2) + 1e-5;
        if (dist < rr) {
          // Dentro del mismo cuerpo, más rígidas: se tocan sin apilarse aunque la adhesión sea fuerte.
          let stiff = P.stiffness * select(1.0, 1.0 + P.mateStiffness * select(1.0 - P.hetSlide, 1.0, sameT || !germMode), mate && bodyMode);
          let r = d * (stiff * (rr - dist) / dist);
          sep -= r;
          push -= r;
          pressure += (rr - dist) / rr;
        } else if (bodyMode && !mate && dist < rr * (1.0 + P.bodyGap)) {
          // Borde entre organismos: cuerpos distintos se mantienen separados (una «pared» entre ellos).
          let rg = rr * (1.0 + P.bodyGap);
          let r = d * (P.stiffness * 0.5 * (rg - dist) / dist);
          sep -= r;
          push -= r;
        } else if (mate && dist < rr * P.adhRange) {
          // Adhesión propia o mutua (media geométrica): con la mutua, las más cohesivas van al centro.
          // Adhesión diferencial (Steinberg): germen con germen se pega más → núcleo dentro, soma fuera.
          // Adhesión homotípica: el mismo tipo celular del mismo cuerpo se pega más, según su gen de
          // cohesión. El tipo más cohesivo queda dentro y los tipos forman dominios (organelas).
          let hom = select(1.0, 1.0 + (P.typeCohesion + P.homoAdh) * myCoh, sameT) * select(1.0, 1.0 + P.germCohesion, sameT && fate == 0u);
          // Adhesión polar: con polaridad > 0 se pega más a las vecinas alineadas con su eje (cadenas,
          // filamentos); con < 0, a las de los costados (láminas, formas compactas).
          let cA = dot(d, axI) / dist;
          let polF = max(0.15, 1.0 + polG * (2.0 * cA * cA - 1.0));
          let a = mix(adh, sqrt(adh * nw.y), P.adhMutual) * hom * polF;
          if (a > 0.0) { sep += d * (a * P.adhesion * (dist - rr) / dist); }
        }
        if (dist < rr * 1.3 && mate) {
          kinTouch += 1.0;
          // Uniones: las vecinas pegadas del mismo cuerpo arrastran la velocidad de la célula.
          if (P.bond > 0.0) {
            let a = mix(adh, sqrt(adh * nw.y), P.adhMutual);
            mv += vec2f(mv0.y, upk(n1.x).y) * a;
            mw += a;
          }
        }
        if (dist < rr * 1.15) {
          if (!kin && !mate && att > 0.02) {
            let ay = upk(n1.y);
            let a = att - 0.6 * ay.x;
            if (a > 0.0) {
              // Las presas pegadas a parientes se defienden mejor (nw.x = contactos·adhesión).
              var bm = min(a * P.bite * m / (1.0 + P.groupDefense * nw.x), mj * 0.5);
              // El soma que dedica sus genes a proteger recibe menos daño.
              if (germMode) { bm *= 1.0 - sArmor(n1.z); }
              // Boca: un organismo mayor que gape × el de la depredadora apenas se puede morder.
              if (useGape) {
                let gf = clamp(P.gape * gapeOf(aux.w) / ay.y, 0.0, 1.0);
                bm *= gf * gf;
              }
              // Arrecife: refugio, morder rinde menos entre sus recovecos.
              if (P.regions > 0.5) { bm *= 1.0 - 0.6 * field[REGW + 3u * FN + foodIdx(pv.xy)]; }
              // Preferencias: la depredadora rinde según cuánto se parece la firma de la presa a su imagen de búsqueda.
              if (P.preyPref > 0.5) {
                let wj = metaB[j].w;
                if (wj != 0u) {
                  let sj = signatureOf(wj - 1u);
                  bm = min(bm * preyMatch(sj, stz.y, prefWidth(g), P.prefPow), mj * 0.5);
                  // Aprende de las presas que encuentra (no sólo de las que muerde bien): así la imagen se
                  // corre hacia la presa más común de su zona, como el cambio de presa de Murdoch.
                  lv += vec2f(cos(6.2831853 * sj), sin(6.2831853 * sj));
                }
              }
              let ej = max(upk(n1.x).x, 0.0);
              gain += (bm + ej * (bm / mj)) * P.predYield;
              atomicAdd(&atom[DMG + j], u32(bm * FX));
            }
          } else if (mate && shareBudget > spent && upk(n1.x).x / mj < eRatio) {
            let give = min(shareBudget * 0.34, shareBudget - spent);
            spent += give;
            atomicAdd(&atom[XFER + j], u32(give * 0.9 * FX));
          }
        }
      }
    }
  }

  // Cada tipo ocupa su lugar según su función (como en un embrión: la epidermis fuera, las gónadas
  // dentro). La célula estima si está en el borde de su organismo (sus parientes quedan hacia un solo
  // lado) y, cuanto más central sea su sitio, más empuja hacia dentro; las demás quedan desplazadas
  // hacia fuera. Germen → centro; absorción → a media altura; movimiento → cerca del borde;
  // protección → borde. Con funciones abiertas, el sitio sale de la mezcla que dicten sus genes.
  if (germMode && P.typeSorting > 0.0 && nK > 0.0) {
    let asym = length(kinV) / (kinL + 1e-3);
    var pref = 0.0;
    if (soma) { pref = (myL.x * 1.0 + myL.y * 0.55 + myL.z * 0.85) / (myL.x + myL.y + myL.z + 1e-4); }
    // Cada célula busca su profundidad: asym ≈ 0 en el centro y ≈ 0,5–0,6 en el borde. Si está más
    // afuera que su sitio, va hacia sus parientes (dentro); si está más adentro, se aleja (fuera).
    let kd = kinV / (length(kinV) + 1e-4);
    sep += kd * (P.typeSorting * (asym - 0.55 * pref));
  }

  // Si se llegó al tope de vecinas (zona apiñada), la repulsión vista se queda corta:
  // se escala con una estimación de cuántas vecinas hay de verdad en el radio de percepción.
  if (checked >= maxN) {
    let comp = clamp(f32(binTot) * 0.349 / f32(checked), 1.0, 3.0);
    sep += push * (comp - 1.0);
    push *= comp;
    pressure *= comp;
  }

  // Salidas por defecto: las del tick anterior (la red se evalúa cada brainEvery ticks).
  var thrust = act.z;
  var turn = act.w;
  var nAdh = po.x;
  var nAtt = po.y;
  var nShr = po.z;
  var nDiv = po.w;
  var eA = act.x;
  var eB = act.y;
  var m0 = st.x;
  var m1 = st.y;
  // RAUX.y empaqueta (soltar a la hija, hacer soma a la hija) en dos f16.
  let auxY = unpack2x16float(bitcast<u32>(aux.y));
  var det = auxY.x;
  var sInt = auxY.y;
  let fi = foodIdx(pv.xy);
  let si = sigIdx(pv.xy);
  seedRng(i, tickNow() * 2654435761u + 11u);
  if (thinkNow) {
    // Sentidos en el marco propio (adelante / izquierda).
    let th = body.w;
    let fwd = vec2f(cos(th), sin(th));
    let lft = vec2f(-fwd.y, fwd.x);
    let fScale = 2.0 / (P.foodCap + 1e-3);
    // Con recursos múltiples cada célula «huele» lo que come: nutrientes, restos o luz, en la
    // proporción de su estrategia. Si no, sólo nutrientes.
    let effS = select(vec3f(0.0, 1.0, 0.0), pow(trophicAlloc(g), vec3f(P.tradeoff)), P.resources > 0.5);
    let fG = eatGrad(fi, effS) * fScale * 4.0;
    let aC = field[SIG + si];
    let bC = field[SIG + SN + si];
    let aG = grad(SIG, SW, si) * 2.0;
    let bG = grad(SIG + SN, SW, si) * 2.0;
    let kv = kinV / (length(kinV) + 1.0);
    let fv = forV / (length(forV) + 1.0);

    let i0 = vec4f(1.0, clamp(e / m, -1.0, 2.0) - 0.5, m / idv.z, tanhs(eatField(fi, effS) * fScale));
    let i1 = vec4f(tanhs(dot(fG, fwd)), tanhs(dot(fG, lft)), nN / 8.0, select(0.0, nK / nN, nN > 0.0));
    let i2 = vec4f(dot(kv, fwd), dot(kv, lft), dot(fv, fwd), dot(fv, lft));
    let i3 = vec4f(tanhs(aC * 0.5), tanhs(dot(aG, fwd)), tanhs(dot(aG, lft)), tanhs(bC * 0.5));
    let i4 = vec4f(tanhs(dot(bG, fwd)), tanhs(dot(bG, lft)), unpack2x16float(bitcast<u32>(st.z)).x, st.x);
    // Con línea germinal, la última entrada dice si la célula es soma (si no, su edad).
    // Con entrada de profundidad (modo cuerpos), el reloj interno se cambia por «cuán al borde de mi
    // organismo estoy»: −1 en el centro (parientes en todas direcciones), +1 en el borde o sola.
    let depthIn = select(1.0, clamp(length(kinV) / (kinL + 1e-3) * 4.0 - 1.0, -1.0, 1.0), nK > 0.0);
    let clk = select(sin(body.z * 0.07), depthIn, bodyMode && P.depthInput > 0.5);
    let i5 = vec4f(st.y, clk, rnd() * 2.0 - 1.0, select(body.z / P.maxAge, f32(fate) / 3.0, germMode));

    // Red neuronal (código desenrollado, generado en JS).
    let go = g * GV;
${nnWGSL()}

    thrust = tanhs(o0);
    turn = tanhs(o1) * 0.35;
    nAdh = max(tanhs(o2), 0.0);
    nAtt = max(tanhs(o3), 0.0);
    nShr = max(tanhs(o4), 0.0);
    eA = max(tanhs(o5), 0.0);
    eB = max(tanhs(o6), 0.0);
    nDiv = max(tanhs(o7), 0.0);
    m0 = tanhs(o8);
    m1 = tanhs(o9);
    det = tanhs(o10);
    // Destino de la próxima hija: germen (−1) o un tipo de soma (1 coraza, 2 absorbente, 3 motora).
    var ft = 1.0;
    if (P.somaTypes >= 2.0 && o12 > max(o13, 0.0)) { ft = 2.0; }
    if (P.somaTypes >= 3.0 && o13 > max(o12, 0.0)) { ft = 3.0; }
    sInt = select(-1.0, ft, o11 > 0.0);
  }

  var nth = body.w + turn + (rnd() - 0.5) * 0.1;
  // Polaridad de división (gen 14, heredable): la célula que puede dividirse alinea su eje —y con él
  // el de la división— hacia afuera de su organismo (gen > 0: crece por las puntas, filamentos y
  // ramas) o a lo largo del borde (gen < 0: crece alrededor, formas redondas y compactas).
  // Todas las células del organismo se alinean (la adhesión por los polos necesita que ambas lo estén).
  if (germMode && P.divPolarity > 0.5 && nK > 0.0) {
    let pol = polG;
    // Eje del tejido alrededor: dirección principal de las vecinas (en una cadena, a lo largo de ella).
    // Si el vecindario es parejo (sin eje claro), se usa la dirección hacia afuera del organismo.
    let tA = 0.5 * atan2(2.0 * kinT.z, kinT.x - kinT.y);
    let aniso = length(vec2f(kinT.x - kinT.y, 2.0 * kinT.z)) / (kinT.x + kinT.y + 1e-4);
    let out = -kinV / (length(kinV) + 1e-4);
    let along = select(out, vec2f(cos(tA), sin(tA)), aniso > 0.3);
    let ax = select(vec2f(-along.y, along.x), along, pol > 0.0);
    var ta = atan2(ax.y, ax.x);
    // El eje no tiene sentido: se toma el extremo más cercano a donde ya mira la célula.
    var dth = ta - nth;
    dth = dth - 6.2831853 * floor((dth + 3.1415927) / 6.2831853);
    if (abs(dth) > 1.5707963) { dth = dth - sign(dth) * 3.1415927; }
    nth = nth + dth * 0.35 * abs(pol);
  }
  nth = nth - 6.2831853 * floor(nth / 6.2831853);
  // La célula motora es soma especializado en moverse (y con las uniones arrastra al organismo).
  let spd = idv.w * select(thrust * 0.3, thrust, thrust > 0.0) * (1.0 + 2.0 * P.somaBonus * myL.z);
  let tv = vec2f(cos(nth), sin(nth)) * spd;
  var nv = pv.zw + (tv - pv.zw) * 0.25;
  if (mw > 0.0) { nv = mix(nv, mv / mw, min(P.bond * mw / (mw + 1.0), 0.95)); }
  // Inhibición por contacto: no se puede seguir empujando contra las células que ya se tocan.
  let pl = length(push);
  if (P.contactInh > 0.0 && pl > 1e-4) {
    let pd = push / pl;
    let into = dot(nv, pd);
    if (into < 0.0) { nv -= pd * (into * P.contactInh); }
  }
  var np = vec2f(wrapf(pv.x + nv.x + sep.x * 0.3, P.W), wrapf(pv.y + nv.y + sep.y * 0.3, P.H));
  // Barreras: no se puede entrar en una pared (sí salir, si una célula quedó adentro).
  if (P.barriers > 0.0 && isWall(foodIdx(np), P.barriers) && !isWall(foodIdx(pv.xy), P.barriers)) {
    np = pv.xy; nv = -nv * 0.5;
  }
  cells[RB + i] = vec4f(np, nv);
  cells[RBODY + i].w = nth;

  if (eA > 0.01) { atomicAdd(&atom[SDEP + si], u32(eA * P.emitRate * FX)); }
  if (eB > 0.01) { atomicAdd(&atom[SDEP + SN + si], u32(eB * P.emitRate * FX)); }
  // Pegarse cuesta: sólo compensa donde hay amenaza (el borde del cuerpo).
  spent += (eA + eB) * P.emitCost + att * P.attackCost * m + nAdh * P.adhCost;
  // La señal B acumulada puede ser tóxica (desecho): castiga el centro de las colonias densas.
  if (P.sigTox > 0.0) { spent += P.sigTox * field[SIG + SN + si]; }
  if (gain > 0.0) { atomicAdd(&atom[XFER + i], u32(gain * FX)); }
  var img = stz.y;
  if (P.preyPref > 0.5 && dot(lv, lv) > 1e-12) {
    let tgt = fract(atan2(lv.y, lv.x) / 6.2831853);
    img = fract(img + P.learnRate * (fract(tgt - img + 0.5) - 0.5));
  }
  cells[RSTATE + i] = vec4f(m0, m1, bitcast<f32>(pack2x16float(vec2f(stz.x, img))), spent);
  // Zona de crecimiento (gen 14): con polaridad > 0 sólo se dividen las puntas (pocas vecinas del
  // cuerpo en contacto), como las hifas de un hongo o un alga filamentosa: el organismo crece en
  // filamentos y ramas. Con < 0 sólo se divide el interior (muchas vecinas): crece compacto.
  if (polG > 0.0 && kinTouch > mix(6.0, 2.0, polG)) { nDiv = 0.0; }
  if (polG < 0.0 && nK > 0.0 && kinTouch < mix(0.0, 4.0, -polG)) { nDiv = 0.0; }
  // Soma que se divide sólo en su sitio: si está más adentro de la profundidad que le toca según su
  // función (la misma del orden por tipo), no se divide. Así los dominios crecen donde deben estar.
  if (soma && P.somaAtSite > 0.5 && P.somaDivs > 0.0) {
    let asymS = select(1.0, length(kinV) / (kinL + 1e-3), nK > 0.0);
    let prefS = (myL.x * 1.0 + myL.y * 0.55 + myL.z * 0.85) / (myL.x + myL.y + myL.z + 1e-4);
    if (asymS < 0.55 * prefS - 0.1) { nDiv = 0.0; }
  }
  cells[ROUT + i] = vec4f(nAdh, nAtt, nShr, nDiv);
  cells[RACT + i] = vec4f(eA, eB, thrust, turn);
  // Una célula que se queda sola (sin nadie de su cuerpo cerca dos ticks seguidos) empieza el suyo.
  // Sólo si vio a todas sus vecinas (en zonas apiñadas el tope podría ocultar a las de su cuerpo).
  let alone = bodyMode && nK == 0.0 && aux.x == 0.0 && checked < maxN;
  let ownBody = select(aux.z, bitcast<f32>(mt.x), alone);
  // RAUX = [contactos con el propio cuerpo, ganas de soltar a la hija, cuerpo (bits), presión]
  let mySz = unpack2x16float(bitcast<u32>(aux.w)).y;
  // RAUX.x = contactos efectivos (con la porosidad): de ahí salen la exposición y la defensa en grupo.
  cells[RAUX + i] = vec4f(kinTouch * contactF, bitcast<f32>(pack2x16float(vec2f(det, sInt))), ownBody, auxW(pressure, mySz));
  let herb = 1.0 - diet;
  // Superficie: rodeada por su propio cuerpo, toca menos medio y absorbe menos.
  // La absorbente es soma especializado en alimentarse: pide (y recibe) más nutrientes.
  let absorbF = 1.0 + 2.0 * P.somaBonus * myL.y;
  let expo = (1.0 - P.exposure * clamp(kinTouch * contactF / 6.0, 0.0, 1.0)) * absorbF;
  let feed = P.uptake * m * herb * herb;
  if (P.resources > 0.5) {
    // Recursos múltiples: pide de cada recurso según su estrategia, con rendimiento convexo
    // (reparto^k): especializarse rinde más que repartirse. La luz no depende de estar rodeada
    // (llega de arriba), pero se reparte entre todas las de la casilla: eso es la sombra.
    let eff = pow(trophicAlloc(g), vec3f(P.tradeoff));
    atomicAdd(&atom[DEML + fi], u32(feed * absorbF * eff.x * DEMS));
    atomicAdd(&atom[DEM + fi], u32(feed * expo * eff.y * DEMS));
    atomicAdd(&atom[DEMD + fi], u32(feed * expo * eff.z * DEMS));
  } else {
    atomicAdd(&atom[DEM + fi], u32(feed * expo * DEMS));
  }
}

// ── Reparto justo de nutrientes ──────────────────────────────────────────────
@compute @workgroup_size(${WG}) fn shareFood(@builtin(global_invocation_id) gid: vec3u) {
  let k = gid.x;
  if (k >= FN) { return; }
  let d = f32(takeAtom(DEM + k)) / DEMS;
  let f = field[FOOD + k];
  let take = min(f, d);
  field[FOOD + k] = f - take;
  field[SHR + k] = select(0.0, take / max(d, 1e-9), d > 0.0);
  if (P.resources > 0.5) {
    // Luz: no se acumula; cada tick llega lightAt y se reparte (si sobra, se pierde).
    let dl = f32(takeAtom(DEML + k)) / DEMS;
    field[LSHR + k] = select(0.0, min(lightAt(k), dl) / max(dl, 1e-9), dl > 0.0);
    // Restos: se agotan como los nutrientes.
    let dd = f32(takeAtom(DEMD + k)) / DEMS;
    let fd = field[DET + k];
    let td = min(fd, dd);
    field[DET + k] = fd - td;
    field[DSHR + k] = select(0.0, td / max(dd, 1e-9), dd > 0.0);
  }
}

// ── Metabolismo, muerte y petición de división ───────────────────────────────
@compute @workgroup_size(${WG}) fn metabolism(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= MAXC) { return; }
  let mt = metaB[i];
  if (mt.w == 0u) { return; }
  let nb = cells[RB + i];
  let body = cells[RBODY + i];
  let st = cells[RSTATE + i];
  let idv = cells[RID + i];
  let fi = foodIdx(cells[RA + i].xy);
  var m = body.x;
  var e = body.y;
  let herb = 1.0 - idv.y;
  let mfate = select(0u, mt.z >> 30u, P.germline > 0.5 && P.bodies > 0.5);
  let absorbF = 1.0 + 2.0 * P.somaBonus * funcLevels(mt.w - 1u, mfate, P.openFunctions > 0.5).y;
  let expo = (1.0 - P.exposure * clamp(cells[RAUX + i].x / 6.0, 0.0, 1.0)) * absorbF;
  let feed = P.uptake * m * herb * herb * P.foodYield;
  if (P.resources > 0.5) {
    let eff = pow(trophicAlloc(mt.w - 1u), vec3f(P.tradeoff));
    e += feed * (absorbF * eff.x * field[LSHR + fi] + expo * (eff.y * field[SHR + fi] + eff.z * P.detYield * field[DSHR + fi]));
  } else {
    e += feed * expo * field[SHR + fi];
  }
  e += f32(takeAtom(XFER + i)) / FX;
  let dmg = f32(takeAtom(DMG + i)) / FX;
  var killed = false;
  if (dmg > 0.0) {
    let frac = min(dmg / m, 1.0);
    e -= max(e, 0.0) * frac;
    m -= dmg;
    killed = m < 0.3;
  }
  let isSoma = mfate != 0u;
  let thrift = select(1.0, 1.0 - 0.5 * P.somaBonus, isSoma);
  var moveC = P.moveCost;
  if (P.regions > 0.5) {
    // Fumarolas: el agua es tóxica (cuesta mantenerse). Mar abierto: moverse cuesta la mitad.
    let rw = regionW(fi);
    e -= 0.004 * rw.z;
    moveC *= 1.0 - 0.5 * openW(rw);
  }
  e -= (P.cellCost + P.basal * m) * thrift + moveC * m * dot(nb.zw, nb.zw) + st.w;
  let reserve = 0.4 * m;
  // El soma deja de crecer al llegar a su masa de división: el excedente queda para repartir.
  if (e > reserve && !(isSoma && m >= idv.z)) {
    let dm = min((e - reserve) * 0.1, 0.02 * m);
    m += dm;
    e -= dm * P.growCost;
  }
  let age = body.z + 1.0;
  seedRng(i ^ 0xA511E9B3u, tickNow() * 2246822519u + 3u);
  let ar = age / P.maxAge;
  let old = ar > 0.6 && rnd() < 0.004 * ar * ar * ar * ar;
  // Una célula con estado no finito muere (red de seguridad: si no, nunca cumpliría e <= 0).
  let broken = notFinite(e) || notFinite(m) || notFinite(nb.x) || notFinite(nb.y) || notFinite(nb.z);
  if (killed || e <= 0.0 || old || m < 0.3 || broken) {
    metaB[i].w = 0u;
    let slot = atomicAdd(&atom[CTRL + C_FREE], 1u);
    lists[FREE + slot] = i;
    atomicSub(&atom[CTRL + C_ALIVE], 1u);
    atomicAdd(&atom[CTRL + C_DEATHS], 1u);
    if (killed) { atomicAdd(&atom[CTRL + C_KILLS], 1u); }
    atomicSub(&atom[GREF + mt.w - 1u], 1u);
    // Lo que deja al morir: con recursos múltiples, casi todo queda como restos (que se mineralizan
    // despacio); si no, vuelve directo como nutriente.
    // (El cuerpo entero queda como restos; la fracción recycle sólo se pierde al pasar directo a nutriente.)
    let dead = max(m, 0.0) + max(e, 0.0);
    let toDet = select(0.0, P.detFrac, P.resources > 0.5);
    atomicAdd(&atom[DEP + fi], u32(dead * P.recycle * (1.0 - toDet) * FX));
    if (toDet > 0.0) { atomicAdd(&atom[DEPD + fi], u32(dead * toDet * FX)); }
    return;
  }
  cells[RA + i] = nb;
  cells[RBODY + i] = vec4f(m, e, age, body.w);
  let szk = unpack2x16float(bitcast<u32>(cells[RSTATE + i].z));
  cells[RSTATE + i].z = bitcast<f32>(pack2x16float(vec2f(min(dmg / max(m, 0.1) * 8.0, 1.0), szk.y)));
  // Inhibición de la proliferación por contacto: apretada (presión alta) no se divide.
  let crowded = P.crowdLimit > 0.0 && unpack2x16float(bitcast<u32>(cells[RAUX + i].w)).x > P.crowdLimit;
  // El soma sólo se divide si le quedan divisiones (bits 26–29): crece en su sitio, como un tejido.
  let somaLeft = (mt.z >> 26u) & 15u;
  // Ciclo celular: una célula recién dividida (o nacida) espera cycleMin ticks antes de volver a dividirse.
  if (m >= idv.z && cells[ROUT + i].w > 0.25 && !crowded && (!isSoma || somaLeft > 0u) && age >= P.cycleMin) {
    let r = atomicAdd(&atom[CTRL + C_BIRTH], 1u);
    if (r < BCAP) { lists[BREQ + r] = i; }
  }
}

// ── División (con mutación del genoma) ───────────────────────────────────────
fn mutW(w: f32, mr: f32) -> f32 {
  let u = rnd();
  var r = w;
  if (u < 0.08 * mr) { r += gauss() * 0.3; }
  else if (u < 0.082 * mr) { r = gauss(); }
  return clamp(r, -8.0, 8.0);
}
fn mutGene(v: f32) -> f32 {
  if (rnd() < 0.3) { return clamp(v + gauss() * 0.06, 0.0, 1.0); }
  return v;
}
fn mutPair(u: u32, mr: f32) -> u32 {
  let w = unpack2x16float(u);
  return pack2x16float(vec2f(mutW(w.x, mr), mutW(w.y, mr)));
}
fn mutateGenome(src: u32, dst: u32) {
  let so = src * GV;
  let d = dst * GV;
  let mr = P.mutation;
  let hd = genomes[so];
  let h0 = unpack2x16float(hd.x);
  let h1 = unpack2x16float(hd.y);
  var hue = h0.x + gauss() * 0.015;
  if (rnd() < 0.05) { hue += gauss() * 0.25; }
  hue = hue - floor(hue);
  // Cabecera: [tono|dieta] [masa div.|velocidad] [tick de nacimiento] [genoma padre]
  genomes[d] = vec4u(pack2x16float(vec2f(hue, mutGene(h0.y))), pack2x16float(vec2f(mutGene(h1.x), mutGene(h1.y))), tickNow(), src);
  for (var k = 1u; k < GV; k++) {
    let v = genomes[so + k];
    genomes[d + k] = vec4u(mutPair(v.x, mr), mutPair(v.y, mr), mutPair(v.z, mr), mutPair(v.w, mr));
  }
}

@compute @workgroup_size(${WG}) fn births(@builtin(global_invocation_id) gid: vec3u) {
  let r = gid.x;
  if (r >= BCAP) { return; }
  let nbr = min(atomicLoad(&atom[CTRL + C_BIRTH]), BCAP);
  let fc = atomicLoad(&atom[CTRL + C_FREE]);
  if (r >= min(nbr, fc)) { return; }
  let c = lists[FREE + fc - 1u - r];
  let p = lists[BREQ + r];
  let pv = cells[RA + p];
  let body = cells[RBODY + p];
  let mt = metaB[p];
  let pg = mt.w - 1u;
  let e = body.y * (1.0 - P.divCost);
  let hm = body.x * 0.5;
  let he = e * 0.5;
  seedRng(c ^ 0x68E31DA4u, tickNow() * 3266489917u + r);
  let th = body.w;
  let off = vec2f(cos(th), sin(th)) * (RADIUS_K * sqrt(hm));
  var dpA = vec2f(wrapf(pv.x + off.x, P.W), wrapf(pv.y + off.y, P.H));
  var dpC = vec2f(wrapf(pv.x - off.x, P.W), wrapf(pv.y - off.y, P.H));
  // Barreras: una hija no puede nacer dentro de una pared (si no, la cruzaría).
  if (P.barriers > 0.0) {
    if (isWall(foodIdx(dpA), P.barriers)) { dpA = pv.xy; }
    if (isWall(foodIdx(dpC), P.barriers)) { dpC = pv.xy; }
  }
  cells[RA + p] = vec4f(dpA, pv.z, pv.w);
  cells[RA + c] = vec4f(dpC, pv.z, pv.w);
  cells[RB + c] = cells[RA + c];
  cells[RBODY + p] = vec4f(hm, he, 0.0, th);
  var cth = th + gauss() * 0.3;
  cth = cth - 6.2831853 * floor(cth / 6.2831853);
  cells[RBODY + c] = vec4f(hm, he, 0.0, cth);
  let st = cells[RSTATE + p];
  // La hija hereda la imagen de búsqueda aprendida por la madre (no el daño).
  cells[RSTATE + c] = vec4f(st.x, st.y, bitcast<f32>(pack2x16float(vec2f(0.0, unpack2x16float(bitcast<u32>(st.z)).y))), 0.0);
  cells[ROUT + c] = cells[ROUT + p];
  cells[RACT + c] = cells[RACT + p];
  let nid = atomicAdd(&atom[CTRL + C_NEXTID], 1u);
  var cg = pg;
  // Una madre de soma (con divisiones restantes) tiene una hija de su mismo tipo, en su organismo,
  // sin mutar: el soma nunca funda organismos ni transmite cambios (la línea germinal queda intacta).
  let mFate = select(0u, mt.z >> 30u, P.germline > 0.5 && P.bodies > 0.5);
  let somaMom = mFate != 0u;
  if (!somaMom && rnd() < P.mutProb * P.mutation) {
    let k = atomicAdd(&atom[CTRL + C_GMUT], 1u);
    let gfc = atomicLoad(&atom[CTRL + C_GFREE]);
    if (k < gfc) {
      let ng = lists[GFREE + gfc - 1u - k];
      mutateGenome(pg, ng);
      lists[GALLOC + ng] = 1u;
      atomicStore(&atom[GREF + ng], 1u);
      cg = ng;
    }
  }
  if (cg == pg) { atomicAdd(&atom[GREF + pg], 1u); }
  // Cuerpo de la hija: el de la madre, salvo que la madre «quiera soltarla» (propágulo) o que la
  // hija sea mutante (cuello de botella unicelular: cada organismo es un clon).
  let pa = cells[RAUX + p];
  let pd = unpack2x16float(bitcast<u32>(pa.y));
  let psz = unpack2x16float(bitcast<u32>(pa.w)).y;
  // Ciclo de vida: un organismo que ya alcanzó su tamaño adulto (heredable, gen 13) no crece más;
  // las hijas de su germen se sueltan y fundan organismos nuevos (como los gonidios de Volvox).
  let adult = P.adultMin + P.adultSpan / (1.0 + exp(-gene(pg, 13u)));
  let grown = P.lifeCycle > 0.5 && P.germline > 0.5 && psz >= adult;
  // Con ciclo de vida, el organismo sólo se reproduce al ser adulto: la red ya no suelta hijas antes.
  let early = pd.x > 0.0 && !(P.lifeCycle > 0.5 && P.germline > 0.5);
  let newBody = P.bodies > 0.5 && !somaMom && (early || cg != pg || grown);
  let cb = select(pa.z, bitcast<f32>(nid), newBody);
  // Línea germinal: la madre decide si la hija es soma; quien funda un cuerpo es siempre germen.
  var cfate = select(0u, u32(clamp(round(pd.y), 0.0, 3.0)), P.germline > 0.5 && P.bodies > 0.5 && pd.y > 0.5 && !newBody);
  if (somaMom) { cfate = mFate; }
  // La hija hereda el tamaño del organismo de la madre (1 si funda uno nuevo).
  cells[RAUX + c] = vec4f(0.0, 0.0, cb, auxW(0.0, select(psz, 1.0, newBody)));
  // La hija hereda el trozo de la madre (o es su propio trozo si funda cuerpo) hasta el próximo recuento.
  atomicStore(&atom[CC + c], select(atomicLoad(&atom[CC + p]), c, bitcast<u32>(cb) != bitcast<u32>(pa.z)));
  cells[RID + c] = idFromGenome(cg);
  let gen = ((mt.z & 0x03FFFFFFu) + 1u) & 0x03FFFFFFu;
  // Divisiones restantes: el soma nuevo que sale del germen recibe somaDivs; madre e hija de soma
  // gastan una cada una.
  let mLeft = (mt.z >> 26u) & 15u;
  let pLeft = select(0u, max(mLeft, 1u) - 1u, somaMom);
  let cLeft = select(select(0u, u32(clamp(P.somaDivs, 0.0, 15.0)), cfate != 0u), pLeft, somaMom);
  metaB[c] = vec4u(nid, mt.x, gen | (cLeft << 26u) | (cfate << 30u), cg + 1u);
  metaB[p].z = (mt.z & 0xC0000000u) | (pLeft << 26u) | gen;
}

@compute @workgroup_size(1) fn commit() {
  let nbr = min(atomicLoad(&atom[CTRL + C_BIRTH]), BCAP);
  let fc = atomicLoad(&atom[CTRL + C_FREE]);
  let gr = min(nbr, fc);
  atomicStore(&atom[CTRL + C_FREE], fc - gr);
  atomicAdd(&atom[CTRL + C_ALIVE], gr);
  atomicAdd(&atom[CTRL + C_BIRTHS], gr);
  atomicStore(&atom[CTRL + C_BIRTH], 0u);
  let gm = atomicLoad(&atom[CTRL + C_GMUT]);
  let gfc = atomicLoad(&atom[CTRL + C_GFREE]);
  atomicStore(&atom[CTRL + C_GFREE], gfc - min(gm, gfc));
  atomicStore(&atom[CTRL + C_GMUT], 0u);
  atomicAdd(&atom[CTRL + C_TICK], 1u);
}

// Libera genomas sin células vivas.
@compute @workgroup_size(${WG}) fn genomeGC(@builtin(global_invocation_id) gid: vec3u) {
  let g = gid.x;
  if (g >= GMAX) { return; }
  if (lists[GALLOC + g] == 0u) { return; }
  if (atomicLoad(&atom[GREF + g]) != 0u) { return; }
  lists[GALLOC + g] = 0u;
  let s = atomicAdd(&atom[CTRL + C_GFREE], 1u);
  lists[GFREE + s] = g;
}

// ── Campos: nutrientes y señales ─────────────────────────────────────────────
fn capacityAt(k: u32) -> f32 {
  let t = f32(tickNow());
  let x = (f32(k % FW) + 0.5) * FOODRES;
  let y = (f32(k / FW) + 0.5) * FOODRES;
  var v = 0.0;
  for (var w = 0u; w < 6u; w++) {
    let wv = P.waves[w];
    v += P.amps[w / 4u][w % 4u] * sin(wv.x * x + wv.y * y + wv.z + wv.w * t * P.patchDrift);
  }
  v = v * P.waveNorm * 2.2;
  let q = clamp(0.5 + 0.5 * v, 0.0, 1.0);
  let season = 1.0 + P.seasonAmp * sin(6.2831853 * t / P.seasonPeriod);
  var reg = 1.0;
  if (P.regions > 0.5) {
    // Nutrientes: altísimos en las fumarolas, escasos en el fondo y en mar abierto.
    let w = regionW(k);
    reg = 0.6 * w.x + 0.25 * w.y + 3.5 * w.z + 1.0 * w.w + 0.45 * openW(w);
  }
  return P.foodCap * P.fertility * season * reg * (0.04 + 0.96 * pow(q, P.patchPow));
}

@compute @workgroup_size(${WG}) fn foodInit(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < FN) {
    field[FOOD + gid.x] = capacityAt(gid.x);
    // Con recursos múltiples el mundo arranca con un sedimento orgánico parejo: sin él, las
    // descomponedoras fundadoras se mueren de hambre antes de que haya muertos.
    field[DET + gid.x] = select(0.0, 0.4 * P.foodCap * P.fertility, P.resources > 0.5);
  }
}

@compute @workgroup_size(${WG}) fn foodUpdate(@builtin(global_invocation_id) gid: vec3u) {
  let k = gid.x;
  if (k >= FN) { return; }
  let c = field[FOOD + k];
  var f = c + P.diffusion * 0.25 * (lap(FOOD, FW, k) - c);
  f += f32(takeAtom(DEP + k)) / FX;
  // regenLogistic: el nutriente rebrota desde lo que queda; lo agotado sólo se repone por difusión.
  let cap = capacityAt(k);
  f += P.regen * (cap - f) * mix(1.0, min(f / max(cap, 1e-3), 1.0) + 0.02, P.regenLogistic);
  field[FTMP + k] = max(f, 0.0);
}

// Región dominante de una casilla: 0 mar abierto, 1 someras, 2 fondo, 3 fumarolas, 4 arrecife.
fn regionOf(k: u32) -> u32 {
  let w = regionW(k);
  var best = openW(w); var r = 0u;
  if (w.x > best) { best = w.x; r = 1u; }
  if (w.y > best) { best = w.y; r = 2u; }
  if (w.z > best) { best = w.z; r = 3u; }
  if (w.w > best) { best = w.w; r = 4u; }
  return r;
}
fn learnedImage(i: u32) -> f32 { return unpack2x16float(bitcast<u32>(cells[RSTATE + i].z)).y; }

// Luz que llega a una casilla por tick: franja iluminada y franja oscura (aguas someras y profundas)
// que siguen a las estaciones. Se reparte entre las células que la piden (sombra).
fn lightAt(k: u32) -> f32 {
  let t = f32(tickNow());
  let y = (f32(k / FW) + 0.5) * FOODRES;
  let band = 0.5 + 0.5 * cos(6.2831853 * y / P.H);
  let season = 1.0 + P.seasonAmp * sin(6.2831853 * t / P.seasonPeriod);
  if (P.regions > 0.5) {
    // Con regiones: mucha luz en las someras, algo en el arrecife y el mar abierto, nada en el fondo ni en las fumarolas.
    let w = regionW(k);
    return P.lightFlux * season * (1.3 * w.x + 0.7 * w.w + 0.3 * openW(w));
  }
  return P.lightFlux * season * (1.0 - P.lightBands + P.lightBands * band);
}

// Restos: se difunden poco y se mineralizan despacio (vuelven al campo de nutrientes).
@compute @workgroup_size(${WG}) fn detUpdate(@builtin(global_invocation_id) gid: vec3u) {
  let k = gid.x;
  if (k >= FN) { return; }
  let c = field[DET + k];
  var d = c + P.diffusion * P.detDiff * (lap(DET, FW, k) - c);
  d += f32(takeAtom(DEPD + k)) / FX;
  // «Nieve marina»: en el fondo cae materia orgánica desde arriba.
  if (P.regions > 0.5 && P.resources > 0.5) { d += 0.02 * P.fertility * field[REGW + FN + k]; }
  let rate = select(1.0, P.detDecay, P.resources > 0.5);
  let mineral = rate * max(d, 0.0);
  if (mineral > 0.0) { atomicAdd(&atom[DEP + k], u32(mineral * FX)); }
  field[DTMP + k] = max(d - mineral, 0.0);
}

@compute @workgroup_size(${WG}) fn detCopy(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < FN) { field[DET + gid.x] = field[DTMP + gid.x]; }
}

@compute @workgroup_size(${WG}) fn foodCopy(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < FN) { field[FOOD + gid.x] = field[FTMP + gid.x]; }
}

@compute @workgroup_size(${WG}) fn sigUpdate(@builtin(global_invocation_id) gid: vec3u) {
  let k = gid.x;
  if (k >= 2u * SN) { return; }
  let ch = k / SN;
  let c = k % SN;
  let base = SIG + ch * SN;
  let v = field[base + c];
  let D = select(P.sigDA, P.sigDB, ch == 1u);
  let decay = select(P.sigDecayA, P.sigDecayB, ch == 1u);
  var nv = v + D * (lap(base, SW, c) - v);
  nv += f32(takeAtom(SDEP + k)) / FX;
  // Quórum: toda célula suelta un poco de B. Dentro de una colonia B es máxima en el centro
  // y baja hacia el borde: información posicional gratuita para la red (bandera francesa).
  // Se toma del recuento de la rejilla espacial (sin atómicas): células de la cubeta × área.
  if (ch == 1u && P.quorum > 0.0) {
    let sp = (vec2f(f32(c % SW), f32(c / SW)) + 0.5) * SIGRES;
    let b = binIndex(sp);
    let cnt = f32(lists[BSTART + b + 1u] - lists[BSTART + b]);
    nv += P.quorum * cnt * (SIGRES * SIGRES) / (P.perception * P.perception);
  }
  field[STMP + k] = nv * (1.0 - decay);
}

@compute @workgroup_size(${WG}) fn sigCopy(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < 2u * SN) { field[SIG + gid.x] = field[STMP + gid.x]; }
}

// ── Minimapa: suma de colores de las células por píxel (MN × MN) ─────────────
@compute @workgroup_size(${WG}) fn miniClear(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < MN * MN * 4u) { atomicStore(&atom[MINI + gid.x], 0u); }
}
@compute @workgroup_size(${WG}) fn miniAccum(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= MAXC || metaB[i].w == 0u) { return; }
  let pv = cells[RA + i].xy;
  if (notFinite(pv.x) || notFinite(pv.y)) { return; }
  let px = min(u32(pv.x / P.W * f32(MN)), MN - 1u);
  let py = min(u32(pv.y / P.H * f32(MN)), MN - 1u);
  let c = colorOf(u32(P.miniMode), P.germline > 0.5 && P.bodies > 0.5, P.openFunctions > 0.5, i, cells[RBODY + i], cells[RID + i]);
  let k = MINI + (py * MN + px) * 4u;
  atomicAdd(&atom[k], u32(clamp(c.r, 0.0, 4.0) * 64.0));
  atomicAdd(&atom[k + 1u], u32(clamp(c.g, 0.0, 4.0) * 64.0));
  atomicAdd(&atom[k + 2u], u32(clamp(c.b, 0.0, 4.0) * 64.0));
  atomicAdd(&atom[k + 3u], 1u);
}

// ── Herramientas ─────────────────────────────────────────────────────────────
// Copia el genoma "entrante" (hueco GMAX, escrito desde la CPU) a un hueco libre.
@compute @workgroup_size(1) fn allocGenome() {
  let gfc = atomicLoad(&atom[CTRL + C_GFREE]);
  if (gfc == 0u) { atomicStore(&atom[CTRL + C_SPAWNG], NONE); return; }
  let g = lists[GFREE + gfc - 1u];
  atomicStore(&atom[CTRL + C_GFREE], gfc - 1u);
  lists[GALLOC + g] = 1u;
  atomicStore(&atom[GREF + g], 0u);
  for (var k = 0u; k < GV; k++) { genomes[g * GV + k] = genomes[GMAX * GV + k]; }
  let hd = genomes[g * GV];
  genomes[g * GV] = vec4u(hd.x, hd.y, tickNow(), NONE);
  atomicStore(&atom[CTRL + C_SPAWNG], g);
}

@compute @workgroup_size(${WG}) fn spawn(@builtin(global_invocation_id) gid: vec3u) {
  let r = gid.x;
  let g = atomicLoad(&atom[CTRL + C_SPAWNG]);
  if (g == NONE) { return; }
  let fc = atomicLoad(&atom[CTRL + C_FREE]);
  if (r >= min(P.spawnCount, fc)) { return; }
  let c = lists[FREE + fc - 1u - r];
  seedRng(c ^ 0x1B873593u, P.frameSeed + r * 7919u);
  let a = rnd() * 6.2831853;
  let rad = sqrt(rnd()) * P.toolR;
  let pos = vec2f(wrapf(P.toolX + cos(a) * rad, P.W), wrapf(P.toolY + sin(a) * rad, P.H));
  let idv = idFromGenome(g);
  let m = idv.z * (0.5 + rnd() * 0.4);
  cells[RA + c] = vec4f(pos, 0.0, 0.0);
  cells[RB + c] = vec4f(pos, 0.0, 0.0);
  cells[RBODY + c] = vec4f(m, m * 0.8, floor(rnd() * 200.0), rnd() * 6.2831853);
  // Imagen de búsqueda de partida: la innata del genoma (gen 20).
  cells[RSTATE + c] = vec4f(0.0, 0.0, bitcast<f32>(pack2x16float(vec2f(0.0, searchImageOf(g)))), 0.0);
  cells[ROUT + c] = vec4f(0.0);
  cells[RACT + c] = vec4f(0.0);
  let nid = atomicAdd(&atom[CTRL + C_NEXTID], 1u);
  cells[RAUX + c] = vec4f(0.0, 0.0, bitcast<f32>(nid), auxW(0.0, 1.0));
  atomicStore(&atom[CC + c], c);
  cells[RID + c] = idv;
  atomicAdd(&atom[GREF + g], 1u);
  metaB[c] = vec4u(nid, 0u, 0u, g + 1u);
}

@compute @workgroup_size(1) fn spawnCommit() {
  if (atomicLoad(&atom[CTRL + C_SPAWNG]) == NONE) { return; }
  let fc = atomicLoad(&atom[CTRL + C_FREE]);
  let gr = min(P.spawnCount, fc);
  atomicStore(&atom[CTRL + C_FREE], fc - gr);
  atomicAdd(&atom[CTRL + C_ALIVE], gr);
}

@compute @workgroup_size(${WG}) fn killArea(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= MAXC) { return; }
  let mt = metaB[i];
  if (mt.w == 0u) { return; }
  let d = wrapd(cells[RA + i].xy - vec2f(P.toolX, P.toolY));
  if (dot(d, d) > P.toolR * P.toolR) { return; }
  metaB[i].w = 0u;
  let slot = atomicAdd(&atom[CTRL + C_FREE], 1u);
  lists[FREE + slot] = i;
  atomicSub(&atom[CTRL + C_ALIVE], 1u);
  atomicAdd(&atom[CTRL + C_DEATHS], 1u);
  atomicSub(&atom[GREF + mt.w - 1u], 1u);
}

@compute @workgroup_size(${WG}) fn addFood(@builtin(global_invocation_id) gid: vec3u) {
  let k = gid.x;
  if (k >= FN) { return; }
  let p = vec2f((f32(k % FW) + 0.5) * FOODRES, (f32(k / FW) + 0.5) * FOODRES);
  let dist = length(wrapd(p - vec2f(P.toolX, P.toolY)));
  if (dist > P.toolR) { return; }
  field[FOOD + k] += P.toolAmount * (1.0 - dist / (P.toolR + FOODRES));
}

// ── Estadísticas, muestras e inspección ──────────────────────────────────────
fn traitVec(i: u32) -> array<f32, 12> {
  let idv = cells[RID + i];
  let o = cells[ROUT + i];
  let a = cells[RACT + i];
  let st = cells[RSTATE + i];
  var t: array<f32, 12>;
  t[0] = idv.x;
  t[1] = idv.y;
  t[2] = (idv.z - 2.0) / 6.0;
  t[3] = (idv.w - 0.15) / 0.85;
  t[4] = o.x;
  t[5] = o.y;
  t[6] = o.z;
  t[7] = a.x;
  t[8] = a.y;
  t[9] = a.z * 0.5 + 0.5;
  t[10] = st.x * 0.5 + 0.5;
  t[11] = o.w;
  return t;
}

@compute @workgroup_size(${WG}) fn clearStats(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < STATS_N) { atomicStore(&atom[STATS + gid.x], 0u); }
}

// Cada grupo acumula en memoria compartida y suma una sola vez al total.
// 0–47 histograma de linaje · 48–58 medias de rasgos · 59 depredadoras · 60 generación máx. ·
// 61 vivas · 62 masa · 63 en organismos (≥ 2) · 64 en organismos ≥ 20 · 65 nº de organismos ×1000
// (suma de 1/tamaño) · 66 suma de tamaños/4 · 67–70 germen y soma 1–3 · 71 reserva e/m ×100.
var<workgroup> wst: array<atomic<u32>, 128>;
@compute @workgroup_size(64) fn stats(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  atomicStore(&wst[li], 0u);
  atomicStore(&wst[64u + li], 0u);
  workgroupBarrier();
  let i = gid.x;
  if (i < MAXC) {
    let mt = metaB[i];
    if (mt.w != 0u) {
      let t = traitVec(i);
      atomicAdd(&wst[min(u32(t[0] * 48.0), 47u)], 1u);
      for (var k = 1u; k < 12u; k++) {
        atomicAdd(&wst[47u + k], u32(clamp(t[k], 0.0, 1.0) * 1000.0));
      }
      if (t[5] * t[1] > 0.15) { atomicAdd(&wst[59u], 1u); }
      atomicMax(&wst[60u], mt.z & 0x03FFFFFFu);
      atomicAdd(&wst[61u], 1u);
      let bd = cells[RBODY + i];
      atomicAdd(&wst[62u], u32(bd.x * 100.0));
      atomicAdd(&wst[71u], u32(clamp(bd.y / max(bd.x, 0.1), 0.0, 2.0) * 100.0));
      if (P.bodies > 0.5) {
        let sz = cellSize(i);
        if (sz >= 2.0) {
          atomicAdd(&wst[63u], 1u);
          if (sz >= 20.0) { atomicAdd(&wst[64u], 1u); }
          atomicAdd(&wst[65u], u32(1000.0 / sz));
          atomicAdd(&wst[66u], u32(sz * 0.25));
        }
        if (P.germline > 0.5) { atomicAdd(&wst[67u + (mt.z >> 30u)], 1u); }
      }
      // 80–95: firmas de las presas · 96–111: imágenes de búsqueda de las cazadoras (16 clases) ·
      // 112: suma de σ de las cazadoras ×1000 · 113: cazadoras (dieta ≥ 0,4).
      if (P.preyPref > 0.5) {
        let gq = mt.w - 1u;
        if (cells[RID + i].y >= 0.4) {
          atomicAdd(&wst[96u + min(u32(learnedImage(i) * 16.0), 15u)], 1u);
          atomicAdd(&wst[112u], u32(prefWidth(gq) * 1000.0));
          atomicAdd(&wst[113u], 1u);
        } else {
          atomicAdd(&wst[80u + min(u32(signatureOf(gq) * 16.0), 15u)], 1u);
        }
      }
      // 72–75: estrategia dominante (recursos múltiples): luz, nutrientes, restos, caza.
      if (P.resources > 0.5) {
        if (cells[RID + i].y >= 0.4) { atomicAdd(&wst[75u], 1u); }
        else {
          let a = trophicAlloc(mt.w - 1u);
          let ks = select(select(2u, 1u, a.y >= a.z), 0u, a.x >= a.y && a.x >= a.z);
          atomicAdd(&wst[72u + ks], 1u);
        }
      }
    }
  }
  workgroupBarrier();
  let v = atomicLoad(&wst[li]);
  if (v != 0u) {
    if (li == 60u) { atomicMax(&atom[STATS + 60u], v); } else { atomicAdd(&atom[STATS + li], v); }
  }
  let v2 = atomicLoad(&wst[64u + li]);
  if (v2 != 0u) { atomicAdd(&atom[STATS + 64u + li], v2); }
}

// ── Resumen por genoma (ranking de linajes) ──────────────────────────────────
@compute @workgroup_size(${WG}) fn clearGacc(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x < GMAX * 8u) { atomicStore(&atom[GACC + gid.x], 0u); }
}

@compute @workgroup_size(${WG}) fn genomeAccum(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= MAXC) { return; }
  let mt = metaB[i];
  if (mt.w == 0u) { return; }
  let o = cells[ROUT + i];
  let a = cells[RACT + i];
  let p = cells[RA + i].xy;
  let ax = p.x / P.W * 6.2831853;
  let ay = p.y / P.H * 6.2831853;
  let base = GACC + (mt.w - 1u) * 8u;
  atomicAdd(&atom[base], u32(o.x * 100.0));
  atomicAdd(&atom[base + 1u], u32(o.y * 100.0));
  atomicAdd(&atom[base + 2u], u32(o.z * 100.0));
  atomicAdd(&atom[base + 3u], u32((a.x + a.y) * 50.0));
  // Centro circular (el mundo es un toro): medias de cos y sin.
  atomicAdd(&atom[base + 4u], u32((cos(ax) + 1.0) * 100.0));
  atomicAdd(&atom[base + 5u], u32((sin(ax) + 1.0) * 100.0));
  atomicAdd(&atom[base + 6u], u32((cos(ay) + 1.0) * 100.0));
  atomicAdd(&atom[base + 7u], u32((sin(ay) + 1.0) * 100.0));
}

@compute @workgroup_size(${WG}) fn genomeSummary(@builtin(global_invocation_id) gid: vec3u) {
  let g = gid.x;
  if (g >= GMAX) { return; }
  let o = GSUM + g * GSUM_N;
  if (lists[GALLOC + g] == 0u) { outb[o] = 0u; return; }
  outb[o] = atomicLoad(&atom[GREF + g]);
  let h = genomes[g * GV];
  outb[o + 1u] = h.x;
  outb[o + 2u] = h.y;
  outb[o + 3u] = h.z;
  outb[o + 4u] = h.w;
  for (var k = 0u; k < 8u; k++) { outb[o + 5u + k] = atomicLoad(&atom[GACC + g * 8u + k]); }
}

@compute @workgroup_size(${WG}) fn sampleCells(@builtin(global_invocation_id) gid: vec3u) {
  let k = gid.x;
  if (k >= SAMPLE_N) { return; }
  seedRng(k * 0x9E3779B1u + 1u, P.frameSeed);
  var found = NONE;
  for (var t = 0u; t < 48u; t++) {
    let idx = min(u32(rnd() * f32(MAXC)), MAXC - 1u);
    if (metaB[idx].w != 0u) { found = idx; break; }
  }
  let o = SAMP + k * TS;
  if (found == NONE) { outb[o] = bitcast<u32>(f32(-1.0)); return; }
  let t = traitVec(found);
  for (var q = 0u; q < TS; q++) { outb[o + q] = bitcast<u32>(t[q]); }
}

@compute @workgroup_size(1) fn pickClear() {
  atomicStore(&atom[PICK], NONE);
  atomicStore(&atom[PICK + 1u], NONE);
  for (var k = 2u; k < 16u; k++) { atomicStore(&atom[PICK + k], 0u); }
}

// Modos: 1 la célula más cercana a un punto · 2 una célula por id (o una hija si murió) ·
// 3 un organismo por su id de cuerpo (prefiere la célula que ya se seguía, luego el germen) ·
// 4 un organismo al azar de al menos pickR células (cada célula vota: los grandes salen más) ·
// 5 el organismo más grande.
@compute @workgroup_size(${WG}) fn pickFind(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= MAXC) { return; }
  let mt = metaB[i];
  if (mt.w == 0u) { return; }
  if (P.pickMode == 1u) {
    let dist = length(wrapd(cells[RA + i].xy - vec2f(P.pickX, P.pickY)));
    if (dist < P.pickR) { atomicMin(&atom[PICK], (min(u32(dist * 64.0), 1023u) << 20u) | i); }
  } else if (P.pickMode == 2u) {
    if (mt.x == P.selId) { atomicMin(&atom[PICK], i); }
    if (mt.y == P.selId) { atomicMin(&atom[PICK + 1u], i); }
  } else if (P.pickMode == 3u) {
    if (bitcast<u32>(cells[RAUX + i].z) == P.selBody) {
      let pr = select(select(1u, 2u, (mt.z >> 30u) != 0u), 0u, mt.x == P.selId);
      atomicMin(&atom[PICK], (pr << 20u) | i);
    }
    if (mt.x == P.selId) { atomicMin(&atom[PICK + 1u], i); }
  } else if (P.pickMode == 4u) {
    if (cellSize(i) >= P.pickR) { atomicMax(&atom[PICK + 2u], ((pcg(i ^ P.frameSeed) & 0xFFFu) << 20u) | i | 0x80000000u); }
  } else if (P.pickMode == 5u) {
    // El más grande: primero el tamaño máximo (sin tope); pickBig elige después una de sus células.
    atomicMax(&atom[PICK + 12u], u32(cellSize(i)));
  }
}

@compute @workgroup_size(${WG}) fn pickBig(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= MAXC || P.pickMode != 5u || metaB[i].w == 0u) { return; }
  if (u32(cellSize(i)) == atomicLoad(&atom[PICK + 12u])) { atomicMax(&atom[PICK + 2u], i | 0x80000000u); }
}

// Decide la célula elegida (PICK+3), si es un relevo (PICK+4) y su cuerpo (PICK+5).
@compute @workgroup_size(1) fn pickResolve() {
  let v0 = atomicLoad(&atom[PICK]);
  let v1 = atomicLoad(&atom[PICK + 1u]);
  let v2 = atomicLoad(&atom[PICK + 2u]);
  var idx = NONE;
  var followed = 0u;
  if (P.pickMode == 1u || P.pickMode == 3u) {
    if (v0 != NONE) { idx = v0 & 0xFFFFFu; } else if (v1 != NONE) { idx = v1; followed = 2u; }
  } else if (P.pickMode == 2u) {
    if (v0 != NONE) { idx = v0; } else if (v1 != NONE) { idx = v1; followed = 1u; }
  } else if (v2 != 0u) { idx = v2 & 0xFFFFFu; }
  atomicStore(&atom[PICK + 3u], idx);
  atomicStore(&atom[PICK + 4u], followed);
  if (idx != NONE) { atomicStore(&atom[PICK + 5u], bitcast<u32>(cells[RAUX + idx].z)); }
}

// Composición y centro del organismo de la célula elegida: células por tipo (PICK+6..9) y suma de
// desplazamientos respecto a ella en 1/16 de unidad (PICK+10, 11; enteros con signo).
@compute @workgroup_size(${WG}) fn orgAccum(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= MAXC || P.bodies < 0.5 || metaB[i].w == 0u) { return; }
  let idx = atomicLoad(&atom[PICK + 3u]);
  if (idx == NONE || bitcast<u32>(cells[RAUX + i].z) != atomicLoad(&atom[PICK + 5u])) { return; }
  atomicAdd(&atom[PICK + 6u + (metaB[i].z >> 30u)], 1u);
  let d = wrapd(cells[RA + i].xy - cells[RA + idx].xy);
  atomicAdd(&atom[PICK + 10u], bitcast<u32>(i32(round(d.x * 16.0))));
  atomicAdd(&atom[PICK + 11u], bitcast<u32>(i32(round(d.y * 16.0))));
}

@compute @workgroup_size(1) fn pickWrite() {
  let idx = atomicLoad(&atom[PICK + 3u]);
  let followed = atomicLoad(&atom[PICK + 4u]);
  if (idx == NONE) { outb[INSP] = 0u; return; }
  let mt = metaB[idx];
  let pv = cells[RA + idx];
  let body = cells[RBODY + idx];
  let st = cells[RSTATE + idx];
  let idv = cells[RID + idx];
  let t = traitVec(idx);
  outb[INSP] = 1u;
  outb[INSP + 1u] = followed;
  outb[INSP + 2u] = idx;
  outb[INSP + 3u] = mt.x;
  outb[INSP + 4u] = mt.y;
  outb[INSP + 5u] = mt.z & 0x03FFFFFFu;
  outb[INSP + 6u] = mt.w - 1u;
  outb[INSP + 7u] = atomicLoad(&atom[GREF + mt.w - 1u]);
  outb[INSP + 8u] = bitcast<u32>(pv.x);
  outb[INSP + 9u] = bitcast<u32>(pv.y);
  outb[INSP + 10u] = bitcast<u32>(body.x);
  outb[INSP + 11u] = bitcast<u32>(body.y);
  outb[INSP + 12u] = bitcast<u32>(body.z);
  outb[INSP + 13u] = bitcast<u32>(idv.z);
  outb[INSP + 14u] = bitcast<u32>(idv.w);
  outb[INSP + 15u] = bitcast<u32>(st.y);
  for (var q = 0u; q < 12u; q++) { outb[INSP + 16u + q] = bitcast<u32>(t[q]); }
  let bid = bitcast<u32>(cells[RAUX + idx].z);
  outb[INSP + 28u] = bid;
  outb[INSP + 29u] = u32(cellSize(idx));
  outb[INSP + 30u] = mt.z >> 30u;
  // Organismo: células por tipo, centro y funciones de cada tipo de soma según su genoma.
  let nOrg = atomicLoad(&atom[PICK + 6u]) + atomicLoad(&atom[PICK + 7u]) + atomicLoad(&atom[PICK + 8u]) + atomicLoad(&atom[PICK + 9u]);
  for (var k = 0u; k < 4u; k++) { outb[INSP + 31u + k] = atomicLoad(&atom[PICK + 6u + k]); }
  let sum = vec2f(f32(bitcast<i32>(atomicLoad(&atom[PICK + 10u]))), f32(bitcast<i32>(atomicLoad(&atom[PICK + 11u]))));
  let cq = pv.xy + sum / (16.0 * max(f32(nOrg), 1.0));
  let cen = vec2f(wrapf(cq.x, P.W), wrapf(cq.y, P.W));
  outb[INSP + 35u] = bitcast<u32>(cen.x);
  outb[INSP + 36u] = bitcast<u32>(cen.y);
  let open = P.openFunctions > 0.5;
  for (var t = 1u; t <= 3u; t++) {
    let fl = funcLevels(mt.w - 1u, t, open);
    outb[INSP + 34u + 3u * t] = bitcast<u32>(fl.x);
    outb[INSP + 35u + 3u * t] = bitcast<u32>(fl.y);
    outb[INSP + 36u + 3u * t] = bitcast<u32>(fl.z);
  }
  outb[INSP + 46u] = bitcast<u32>(P.adultMin + P.adultSpan / (1.0 + exp(-gene(mt.w - 1u, 13u))));
  outb[INSP + 47u] = bitcast<u32>(tanhs(gene(mt.w - 1u, 14u)));
  outb[INSP + 48u] = bitcast<u32>(1.0 / (1.0 + exp(-2.0 * gene(mt.w - 1u, 15u))));
  let ta = trophicAlloc(mt.w - 1u);
  outb[INSP + 49u] = bitcast<u32>(ta.x);
  outb[INSP + 50u] = bitcast<u32>(ta.y);
  outb[INSP + 51u] = bitcast<u32>(ta.z);
  outb[INSP + 52u] = bitcast<u32>(signatureOf(mt.w - 1u));
  outb[INSP + 53u] = bitcast<u32>(unpack2x16float(bitcast<u32>(cells[RSTATE + idx].z)).y);
  outb[INSP + 54u] = bitcast<u32>(prefWidth(mt.w - 1u));
  outb[INSP + 55u] = regionOf(foodIdx(pv.xy));
}
`;
  }

  // Color de una célula según el modo (común al render y al minimapa).
  function colorWGSL() {
    return /* wgsl */ `
// Gen k (0–15) de forma y función del genoma g (bloques 1 y 2):
// 0–3 cohesión [germen, t1, t2, t3] · 4–6 t1 [protección, absorción, movimiento] · 7–9 t2 · 10–12 t3.
fn gene(g: u32, k: u32) -> f32 {
  let v = genomes[g * GV + 1u + (k >> 3u)];
  let s = k & 7u;
  let w = select(select(v.x, v.y, s >= 2u), select(v.z, v.w, s >= 6u), s >= 4u);
  let h = unpack2x16float(w);
  return select(h.x, h.y, (s & 1u) == 1u);
}
// Nivel de cada función (protección, absorción, movimiento) de un tipo de soma. Con funciones
// abiertas sale de los genes: reparto normalizado con rendimiento convexo (w^1,5), así especializarse
// compensa pero el reparto lo decide la evolución. Si no, cada tipo hace una sola cosa.
fn funcLevels(g: u32, t: u32, open: bool) -> vec3f {
  if (t == 0u) { return vec3f(0.0); }
  if (!open) { return vec3f(select(0.0, 1.0, t == 1u), select(0.0, 1.0, t == 2u), select(0.0, 1.0, t == 3u)); }
  let b = 4u + 3u * (t - 1u);
  let w = max(vec3f(gene(g, b), gene(g, b + 1u), gene(g, b + 2u)), vec3f(0.0)) + vec3f(0.02);
  return pow(w / (w.x + w.y + w.z), vec3f(1.5));
}
// Regiones: pesos [someras, fondo, fumarolas, arrecife] de la casilla k; el mar abierto es 1 − suma.
fn regionW(k: u32) -> vec4f {
  return vec4f(field[REGW + k], field[REGW + FN + k], field[REGW + 2u * FN + k], field[REGW + 3u * FN + k]);
}
fn openW(w: vec4f) -> f32 { return max(1.0 - w.x - w.y - w.z - w.w, 0.0); }
// Barrera: pared en el borde entre regiones, salvo en los pasos (la fracción 1 − thr del borde).
fn isWall(k: u32, thr: f32) -> bool { let q = field[WALL + k]; return thr > 0.0 && q > 0.0 && q <= thr; }
// Depredadoras con preferencias: firma química de superficie (gen 19), imagen de búsqueda (gen 20),
// ambas como un ángulo de 0 a 1, y especificidad (gen 21) como el ancho σ de la preferencia.
fn signatureOf(g: u32) -> f32 { return fract(0.5 * gene(g, 19u)); }
// Imagen de búsqueda innata (gen 20): el punto de partida; la que usa cada cazadora se aprende (RSTATE.z).
fn searchImageOf(g: u32) -> f32 { return fract(0.5 * gene(g, 20u)); }
fn prefWidth(g: u32) -> f32 { return 0.05 + 0.45 / (1.0 + exp(-gene(g, 21u))); }
// Rendimiento del mordisco según la coincidencia entre firma e imagen: una campana de ancho σ con
// altura (0,2/σ)^k (prefPow, 0,5 por defecto). La especialista (σ chico) rinde el doble con su presa y casi nada con las demás;
// la generalista (σ grande) muerde a todas, pero menos.
fn preyMatch(sig: f32, img: f32, sg: f32, k: f32) -> f32 {
  let dd = abs(sig - img);
  let dc = min(dd, 1.0 - dd);
  return pow(0.2 / sg, k) * exp(-dc * dc / (2.0 * sg * sg));
}
// Estrategia de alimentación (recursos múltiples, genes 16–18): reparto entre luz, nutrientes y restos.
fn trophicAlloc(g: u32) -> vec3f {
  let w = max(vec3f(gene(g, 16u), gene(g, 17u), gene(g, 18u)), vec3f(0.0)) + vec3f(0.02);
  return w / (w.x + w.y + w.z);
}
fn hsv(h: f32, s: f32, v: f32) -> vec3f {
  let k = vec3f(1.0, 2.0 / 3.0, 1.0 / 3.0);
  let p = abs(fract(vec3f(h) + k) * 6.0 - vec3f(3.0));
  return v * mix(vec3f(1.0), clamp(p - vec3f(1.0), vec3f(0.0), vec3f(1.0)), s);
}
fn colorOf(mode: u32, gl: bool, open: bool, ii: u32, body: vec4f, idv: vec4f) -> vec3f {
  let m = max(body.x, 0.1);
  var c: vec3f;
  if (mode == 0u) {
    c = hsv(idv.x, 0.85, 1.0);
  } else if (mode == 1u) {
    let ou = cells[ROUT + ii];
    c = vec3f(0.07) + vec3f(ou.y, ou.x, ou.z) * 0.93;
  } else if (mode == 2u) {
    let t = clamp(body.y / (0.8 * m), 0.0, 1.0);
    c = vec3f(0.35 + 0.65 * t, 0.05 + 0.85 * t * t, 0.55 * (1.0 - t) + 0.1);
  } else if (mode == 4u) {
    // Estado interno: proyección fija de memoria y salidas de la red a un tono. Los clones en
    // distinta posición reciben entradas distintas, así que se ven capas y tipos celulares.
    let st = cells[RSTATE + ii];
    let ou = cells[ROUT + ii];
    let a = cells[RACT + ii];
    let s0 = vec4f(a.z, a.w * 2.857, ou.x, ou.y);
    let s1 = vec4f(ou.z, a.x, a.y, ou.w);
    let p0 = dot(s0, vec4f(0.9, 0.5, -0.7, 0.6)) + dot(s1, vec4f(-0.5, 0.8, -0.4, 0.3)) + 1.1 * st.x - 0.6 * st.y;
    let p1 = dot(s0, vec4f(-0.4, 0.7, 0.8, -0.3)) + dot(s1, vec4f(0.6, -0.5, 0.9, -0.6)) + 0.5 * st.x + 1.2 * st.y;
    let h = atan2(p1, p0) * 0.1591549 + 0.5;
    let sat = clamp(0.35 + length(vec2f(p0, p1)) * 0.5, 0.0, 1.0);
    c = mix(hsv(h, sat, 1.0), hsv(idv.x, 0.9, 1.0), 0.1);
  } else if (mode == 5u) {
    // Cuerpo: cada organismo con su variación del color de su linaje; el borde (pocas vecinas
    // del mismo cuerpo) brilla más, así se ve la membrana.
    let ax = cells[RAUX + ii];
    var hb = bitcast<u32>(ax.z) * 747796405u + 2891336453u;
    hb = ((hb >> ((hb >> 28u) + 4u)) ^ hb) * 277803737u;
    hb = (hb >> 22u) ^ hb;
    let r1 = f32(hb & 0x3FFu) / 1023.0;
    let r2 = f32((hb >> 10u) & 0x3FFu) / 1023.0;
    let rim = clamp((5.0 - ax.x) / 3.0, 0.0, 1.0);
    c = hsv(fract(idv.x + (r1 - 0.5) * 0.3), 0.5 + 0.45 * r2, 0.3 + 0.7 * rim);
    // Con línea germinal: el germen (el «núcleo») con el color de su organismo, claro; el soma
    // (la «membrana») con el color complementario, más oscuro. Saturados para que no se lave a blanco.
    if (gl) {
      let hb2 = fract(idv.x + (r1 - 0.5) * 0.2);
      if ((metaB[ii].z >> 30u) == 0u) { c = hsv(hb2, 0.7, 1.0); }
      else { c = hsv(fract(hb2 + 0.5), 0.95, 0.38 + 0.3 * rim); }
    }
  } else if (mode == 6u) {
    // Tipos celulares: paleta fija por tipo, igual en todos los organismos.
    if (gl) {
      let ft = metaB[ii].z >> 30u;
      // El germen, atenuado: suele ser mayoría y taparía a los especialistas. El soma, por su mezcla
      // de funciones: azul protección, verde absorción, magenta movimiento (canales secundarios bajos
      // para que, aunque se apilen, conserven el tono).
      // Germen de un organismo: ámbar; célula suelta (organismo de 1): gris pardo apagado, para que
      // los organismos resalten sobre el fondo de unicelulares.
      let osz = unpack2x16float(bitcast<u32>(cells[RAUX + ii].w)).y;
      if (ft == 0u && osz < 1.5) { c = vec3f(0.16, 0.14, 0.12); }
      else if (ft == 0u) { c = vec3f(0.8, 0.45, 0.04); }
      else {
        let L = funcLevels(metaB[ii].w - 1u, ft, open);
        let k = L / max(max(L.x, max(L.y, L.z)), 1e-3);
        c = k.x * vec3f(0.12, 0.32, 1.0) + k.y * vec3f(0.12, 0.9, 0.2) + k.z * vec3f(1.0, 0.1, 0.62);
        c = c / max(max(c.x, max(c.y, c.z)), 1.0);
      }
    } else { c = hsv(idv.x, 0.5, 0.45); }
  } else if (mode == 8u) {
    // Firma: tono = firma química de la célula. Las cazadoras, pálidas, con el tono de la firma que buscan.
    let gq = metaB[ii].w - 1u;
    if (idv.y >= 0.4) { c = hsv(unpack2x16float(bitcast<u32>(cells[RSTATE + ii].z)).y, 0.3, 1.0); }
    else { c = hsv(signatureOf(gq), 0.85, 0.95); }
  } else if (mode == 7u) {
    // Estrategia: verde = luz · azul = nutrientes · ocre = restos · rojo = caza (dieta carnívora).
    let a = pow(trophicAlloc(metaB[ii].w - 1u), vec3f(2.0));
    let k = a / max(max(a.x, max(a.y, a.z)), 1e-3);
    var hc = k.x * vec3f(0.25, 0.95, 0.2) + k.y * vec3f(0.15, 0.5, 1.0) + k.z * vec3f(0.95, 0.6, 0.12);
    hc = hc / max(max(hc.x, max(hc.y, hc.z)), 1.0);
    c = mix(hc, vec3f(1.0, 0.12, 0.1), clamp((idv.y - 0.15) / 0.4, 0.0, 1.0));
  } else {
    let a = cells[RACT + ii];
    c = vec3f(0.06) + a.x * vec3f(1.0, 0.15, 0.75) + a.y * vec3f(0.1, 0.85, 1.0);
  }
  let et = clamp(body.y / m, 0.0, 1.0);
  c *= 0.7 + 0.5 * et;
  return c;
}
`;
  }

  function renderWGSL(L, p) {
    return constsWGSL(L, p) + colorWGSL() + /* wgsl */ `
struct RP {
  W: f32, H: f32, cw: f32, ch: f32,
  fade: f32, colorMode: u32, showFood: u32, showSig: u32,
  selIdx: u32, selId: u32, hasSel: u32, toneGain: f32,
  dpr: f32, foodScale: f32, sigScale: f32, scale: f32,
  cx: f32, cy: f32, follow: u32, intensity: f32,
  cursor: vec4f,
  cursorColor: vec4f,
  rs: f32, highlight: u32, texW: f32, texH: f32,
  bloom: f32, germ: f32, openF: f32, selBody: u32,
  resources: f32, lightBands: f32, regions: f32, barriers: f32,
};
@group(0) @binding(0) var<uniform> R: RP;
@group(0) @binding(1) var<storage, read> cells: array<vec4f>;
@group(0) @binding(2) var<storage, read> metaB: array<vec4u>;
@group(0) @binding(3) var<storage, read> field: array<f32>;
@group(0) @binding(4) var accum: texture_2d<f32>;
@group(0) @binding(5) var samp: sampler;
@group(0) @binding(6) var<storage, read> genomes: array<vec4u>;

struct VO {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) col: vec3f,
  @location(2) rad: f32,
  @location(3) head: vec2f,
};

fn wrapW(d: vec2f) -> vec2f {
  var r = d;
  if (r.x > R.W * 0.5) { r.x -= R.W; } else if (r.x < -R.W * 0.5) { r.x += R.W; }
  if (r.y > R.H * 0.5) { r.y -= R.H; } else if (r.y < -R.H * 0.5) { r.y += R.H; }
  return r;
}
fn wrapPos(p: vec2f) -> vec2f {
  return vec2f(p.x - floor(p.x / R.W) * R.W, p.y - floor(p.y / R.H) * R.H);
}
fn selValid() -> bool {
  if (R.hasSel != 1u || R.selIdx >= MAXC) { return false; }
  let mt = metaB[R.selIdx];
  return mt.x == R.selId && mt.w != 0u;
}
// Centro de la cámara: fijo, o la célula seleccionada si se la está siguiendo.
fn viewCenter() -> vec2f {
  if (R.follow == 1u && selValid()) { return cells[RA + R.selIdx].xy; }
  return vec2f(R.cx, R.cy);
}

@vertex fn vsCell(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  var o: VO;
  o.pos = vec4f(-2.0, -2.0, 0.0, 1.0);
  o.uv = vec2f(0.0);
  o.col = vec3f(0.0);
  o.rad = 1.0;
  o.head = vec2f(1.0, 0.0);
  if (metaB[ii].w == 0u) { return o; }
  let pv = cells[RA + ii];
  let body = cells[RBODY + ii];
  let idv = cells[RID + ii];
  let m = max(body.x, 0.1);
  let rpx = RADIUS_K * sqrt(m) * R.scale;
  // Halo gaussiano compacto (≈2,6σ) cuando la célula es pequeña en pantalla; disco cuando es grande.
  let sg = max(0.7 / R.rs, rpx * 0.7);
  let half = select(sg * 2.6, rpx + 1.5, rpx > 2.5);
  let sp = vec2f(R.cw, R.ch) * 0.5 + wrapW(pv.xy - viewCenter()) * R.scale;
  if (sp.x < -half || sp.y < -half || sp.x > R.cw + half || sp.y > R.ch + half) { return o; }
  let corner = vec2f(f32(vi & 1u), f32(vi >> 1u)) * 2.0 - 1.0;
  let q = sp + corner * half;
  o.pos = vec4f(q.x / R.cw * 2.0 - 1.0, 1.0 - q.y / R.ch * 2.0, 0.0, 1.0);
  o.uv = corner * half;
  o.rad = rpx;
  o.head = vec2f(cos(body.w), sin(body.w));
  o.col = cellColor(ii, body, idv);
  return o;
}

fn cellColor(ii: u32, body: vec4f, idv: vec4f) -> vec3f {
  var c = colorOf(R.colorMode, R.germ > 0.5, R.openF > 0.5, ii, body, idv);
  if (R.highlight != NONE && metaB[ii].w - 1u != R.highlight) { c = vec3f(dot(c, vec3f(0.33))) * 0.05; }
  // Organismo seleccionado: el resto del mundo queda en penumbra y sin color.
  // Organismo seleccionado: el resto queda atenuado y algo desaturado, pero con su color, para que
  // se siga viendo el contexto (vecinos, depredadores, alimento); el organismo resalta un poco.
  if (R.selBody != NONE) {
    if (bitcast<u32>(cells[RAUX + ii].z) != R.selBody) { c = mix(vec3f(dot(c, vec3f(0.3))), c, 0.55) * 0.5; }
    else { c = c * 1.2; }
  }
  return c;
}

// Con poco zoom: un punto de 1 px por célula (1 vértice en vez de 4 y ~1 fragmento en vez de ~20).
struct PO {
  @builtin(position) pos: vec4f,
  @location(0) col: vec3f,
};
@vertex fn vsPoint(@builtin(vertex_index) ii: u32) -> PO {
  var o: PO;
  o.pos = vec4f(-2.0, -2.0, 0.0, 1.0);
  o.col = vec3f(0.0);
  if (metaB[ii].w == 0u) { return o; }
  let pv = cells[RA + ii];
  let sp = vec2f(R.cw, R.ch) * 0.5 + wrapW(pv.xy - viewCenter()) * R.scale;
  o.pos = vec4f(sp.x / R.cw * 2.0 - 1.0, 1.0 - sp.y / R.ch * 2.0, 0.0, 1.0);
  o.col = cellColor(ii, cells[RBODY + ii], cells[RID + ii]) * R.intensity;
  return o;
}
@fragment fn fsPoint(v: PO) -> @location(0) vec4f {
  return vec4f(v.col, 1.0);
}

@fragment fn fsCell(v: VO) -> @location(0) vec4f {
  let d = length(v.uv);
  if (v.rad < 2.5) {
    // Lejos: mancha luminosa normalizada en píxeles reales para no quemar zonas densas.
    let sg = max(0.7 / R.rs, v.rad * 0.7);
    let sa = sg * R.rs;
    let a = exp(-d * d / (2.0 * sg * sg)) * min(1.0, 0.72 / (sa * sa)) * R.intensity;
    return vec4f(v.col * a, 1.0);
  }
  // Cerca: disco con borde oscuro y un lado más claro hacia donde mira (polaridad).
  let edge = 1.0 - smoothstep(v.rad - 0.8, v.rad + 0.8, d);
  if (edge <= 0.0) { discard; }
  let r = d / v.rad;
  let pol = 0.8 + 0.3 * dot(v.uv / max(d, 1e-3), v.head) * min(r * 2.0, 1.0);
  let rim = mix(1.0, 0.4, smoothstep(0.72, 1.0, r));
  return vec4f(v.col * edge * pol * rim * 0.85, 1.0);
}

// Mucho zoom: discos opacos que se tapan entre sí (mezcla «encima», no suma), con membrana oscura y,
// si caben, un núcleo; así un tejido apretado se ve como células y no como una mancha.
@fragment fn fsDisc(v: VO) -> @location(0) vec4f {
  let d = length(v.uv);
  let rad = max(v.rad, 1.2);
  let a = 1.0 - smoothstep(rad - 0.7, rad + 0.7, d);
  if (a <= 0.0) { discard; }
  let r = d / rad;
  let pol = 0.85 + 0.25 * dot(v.uv / max(d, 1e-3), v.head) * min(r * 2.0, 1.0);
  let mem = mix(1.0, 0.3, smoothstep(0.74, 0.96, r));
  let nuc = select(1.0, mix(0.55, 1.0, smoothstep(0.2, 0.3, r)), rad > 7.0);
  return vec4f(v.col * (pol * mem * nuc * 0.9 * a), a);
}

@vertex fn vsFull(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment fn fsFade(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  let c = textureLoad(accum, vec2i(fc.xy), 0);
  return vec4f(c.rgb * R.fade, 1.0);
}

fn ringMask(dpx: f32, radius: f32, width: f32) -> f32 {
  return 1.0 - smoothstep(0.0, width, abs(dpx - radius));
}

@fragment fn fsPresent(@builtin(position) fc: vec4f) -> @location(0) vec4f {
  // La acumulación puede estar a menor resolución (R.rs): se escala con filtro bilineal.
  let lim = vec2f(R.cw, R.ch) * R.rs - vec2f(0.5);
  let uv = min(fc.xy * R.rs, lim) / vec2f(R.texW, R.texH);
  var c = textureSampleLevel(accum, samp, uv, 0.0).rgb;
  if (R.bloom > 0.0) {
    // Resplandor barato: 4 muestras diagonales alrededor.
    let px = 1.5 / vec2f(R.texW, R.texH);
    let g = textureSampleLevel(accum, samp, uv + vec2f(px.x, px.y), 0.0).rgb
          + textureSampleLevel(accum, samp, uv + vec2f(-px.x, px.y), 0.0).rgb
          + textureSampleLevel(accum, samp, uv + vec2f(px.x, -px.y), 0.0).rgb
          + textureSampleLevel(accum, samp, uv + vec2f(-px.x, -px.y), 0.0).rgb;
    c += g * R.bloom;
  }
  let center = viewCenter();
  let w = wrapPos(center + (fc.xy - vec2f(R.cw, R.ch) * 0.5) / R.scale);
  if (R.showFood == 1u) {
    let fx = min(u32(w.x / FOODRES), FW - 1u);
    let fy = min(u32(w.y / FOODRES), FW - 1u);
    let v = min(field[FOOD + fy * FW + fx] * R.foodScale, 1.2);
    c += v * vec3f(0.04, 0.13, 0.11);
    if (R.resources > 0.5) {
      // Restos (pardo) y franja iluminada (un velo cálido): las regiones del mundo.
      let dv = min(field[DET + fy * FW + fx] * R.foodScale * 2.0, 1.2);
      c += dv * vec3f(0.12, 0.07, 0.02);
      if (R.regions < 0.5) {
        let band = 0.5 + 0.5 * cos(6.2831853 * w.y / R.H);
        c += (1.0 - R.lightBands + R.lightBands * band) * vec3f(0.035, 0.03, 0.008);
      }
    }
    if (R.regions > 0.5) {
      // Tinte de cada región: someras ámbar, fondo azul noche, fumarolas rojo, arrecife violeta, mar abierto verde agua.
      let rw = regionW(fy * FW + fx);
      c += rw.x * vec3f(0.07, 0.055, 0.01) + rw.y * vec3f(0.0, 0.005, 0.05) + rw.z * vec3f(0.11, 0.025, 0.0)
         + rw.w * vec3f(0.07, 0.0, 0.08) + openW(rw) * vec3f(0.0, 0.04, 0.045);
    }
    if (isWall(fy * FW + fx, R.barriers)) { c = max(c, vec3f(0.30, 0.30, 0.33)); }
  }
  if (R.showSig == 1u) {
    let sx = min(u32(w.x / SIGRES), SW - 1u);
    let sy = min(u32(w.y / SIGRES), SW - 1u);
    let a = 1.0 - exp(-field[SIG + sy * SW + sx] * R.sigScale);
    let b = 1.0 - exp(-field[SIG + SN + sy * SW + sx] * R.sigScale);
    c += a * vec3f(0.45, 0.05, 0.35) + b * vec3f(0.03, 0.3, 0.42);
  }
  var o = vec3f(1.0) - exp(-c * R.toneGain);
  if (selValid() && R.selBody == NONE) {
    let sp = cells[RA + R.selIdx].xy;
    let rr = RADIUS_K * sqrt(max(cells[RBODY + R.selIdx].x, 0.1)) * R.scale;
    let k = ringMask(length(wrapW(w - sp)) * R.scale, rr + 9.0 * R.dpr, 1.6 * R.dpr);
    o = mix(o, vec3f(1.0), k * 0.95);
  }
  if (R.cursor.w > 0.5) {
    let k = ringMask(length(wrapW(w - R.cursor.xy)) * R.scale, R.cursor.z * R.scale, 1.2 * R.dpr);
    o = mix(o, R.cursorColor.rgb, k * R.cursorColor.a);
  }
  return vec4f(o, 1.0);
}
`;
  }

  // ── Motor ─────────────────────────────────────────────────────────────────
  const COMPUTE_ENTRIES = [
    ['clearBins', WG], ['countCells', WG], ['scanBins', 256], ['scatterCells', WG], ['think', WG],
    ['orderInit', WG], ['gather0', WG], ['put0', WG], ['gather1', WG], ['put1', WG], ['gather2', WG], ['put2', WG],
    ['gather3', WG], ['put3', WG], ['freeRebuild', WG], ['shareFood', WG], ['metabolism', WG],
    ['births', WG], ['commit', 1], ['genomeGC', WG], ['foodInit', WG], ['foodUpdate', WG],
    ['foodCopy', WG], ['detUpdate', WG], ['detCopy', WG], ['sigUpdate', WG], ['sigCopy', WG], ['allocGenome', 1], ['spawn', WG],
    ['spawnCommit', 1], ['killArea', WG], ['addFood', WG], ['clearStats', WG], ['stats', WG],
    ['sampleCells', WG], ['pickClear', 1], ['pickFind', WG], ['pickBig', WG], ['pickResolve', 1], ['orgAccum', WG], ['pickWrite', 1],
    ['clearGacc', WG], ['genomeAccum', WG], ['genomeSummary', WG],
    ['ccInit', WG], ['ccHook', WG], ['ccJump', WG], ['ccCount', WG], ['ccSize', WG],
    ['fragClear', WG], ['fragMax', WG], ['fragSplit', WG], ['swapPropose', WG], ['swapApply', WG],
    ['miniClear', WG], ['miniAccum', WG],
  ];

  class GpuEngine {
    static async create(canvas, worldSize) {
      if (!navigator.gpu) throw new Error('este navegador no tiene WebGPU');
      // Algunos celulares no devuelven adaptador si se pide el de alto rendimiento: se prueba sin preferencia.
      let adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }).catch(() => null);
      if (!adapter) adapter = await navigator.gpu.requestAdapter().catch(() => null);
      if (!adapter) throw new Error('el navegador tiene WebGPU, pero no encontró una GPU compatible');
      const lim = adapter.limits;
      // El mundo más grande que entra en los límites de esta GPU (los celulares suelen admitir 512).
      const fits = sz => NREG * WORLDS[sz].MAX * 16 <= Math.min(lim.maxStorageBufferBindingSize, lim.maxBufferSize);
      const maxWorld = [2048, 1024, 768, 512].find(fits);
      if (!maxWorld) throw new Error(`la GPU sólo admite buffers de ${Math.round(lim.maxStorageBufferBindingSize / 1048576)} MB`);
      if (!WORLDS[worldSize] || worldSize > maxWorld) worldSize = Math.min(WORLDS[worldSize] ? worldSize : GPU_DEFAULTS.worldSize, maxWorld);
      const features = adapter.features.has('timestamp-query') ? ['timestamp-query'] : [];
      const device = await adapter.requestDevice({
        requiredFeatures: features,
        requiredLimits: {
          maxStorageBufferBindingSize: lim.maxStorageBufferBindingSize,
          maxBufferSize: lim.maxBufferSize,
          maxStorageBuffersPerShaderStage: Math.max(8, Math.min(lim.maxStorageBuffersPerShaderStage, 10)),
        },
      });
      const eng = new GpuEngine(canvas, device, adapter);
      eng.maxWorld = maxWorld;
      await eng.configure(worldSize || Math.min(GPU_DEFAULTS.worldSize, maxWorld));
      return eng;
    }

    constructor(canvas, device, adapter) {
      this.kind = 'gpu';
      this.label = 'WebGPU · modelo neuronal';
      this.canvas = canvas;
      this.device = device;
      this.adapter = adapter;
      this.ctx = canvas.getContext('webgpu');
      this.format = navigator.gpu.getPreferredCanvasFormat();
      this.ctx.configure({ device, format: this.format, alphaMode: 'opaque' });
      this.p = Object.assign({}, GPU_DEFAULTS);
      this.traits = TRAITS;
      this.colorModes = COLOR_MODES;
      this.worldSizes = Object.keys(WORLDS).map(Number);
      this.tick = 0;
      this.statsEvery = 25;
      this.lastStatsTick = -1e9;
      this.tools = [];
      this.inspectReq = null;
      this.wantSample = false;
      this.inFlight = false;
      this.tickBudget = 8;
      this.cur = 0;
      this.ready = false;
      this.lostReason = null;
      this.onStats = null; this.onSample = null; this.onInspect = null; this.onError = null;
      this.uData = new ArrayBuffer(140 * 4);
      this.uf = new Float32Array(this.uData);
      this.uu = new Uint32Array(this.uData);
      this.rData = new ArrayBuffer(40 * 4);
      this.rf = new Float32Array(this.rData);
      this.ru = new Uint32Array(this.rData);
      device.lost.then(info => {
        this.ready = false;
        this.lostReason = info.message || info.reason;
        if (this.onError) this.onError('Se perdió el dispositivo GPU: ' + this.lostReason);
      });
      device.addEventListener('uncapturederror', ev => {
        console.error('[FSim GPU]', ev.error.message);
        if (this.onError) this.onError(ev.error.message);
      });
    }

    get W() { return this.L.W; }
    get H() { return this.L.W; }
    get maxCells() { return this.L.MAX; }

    season() { return 1 + this.p.seasonAmp * Math.sin((2 * Math.PI * this.tick) / this.p.seasonPeriod); }

    async configure(size) {
      const dev = this.device;
      this.ready = false;
      this.p.worldSize = size;
      const L = (this.L = makeLayout(size, this.p));
      if (this.buffers) for (const b of Object.values(this.buffers)) b.destroy();
      if (this.textures) for (const t of this.textures) t.destroy();

      const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
      const mk = (n, usage, label) => dev.createBuffer({ size: n, usage, label });
      this.buffers = {
        uniform: mk(140 * 4, GPUBufferUsage.UNIFORM | CD, 'params'),
        runiform: mk(40 * 4, GPUBufferUsage.UNIFORM | CD, 'render-params'),
        cells: mk(NREG * L.MAX * 16, S | CD | CS, 'cells'),
        meta: mk(L.MAX * 16, S | CD | CS, 'meta'),
        atom: mk(L.ATOM_N * 4, S | CD | CS, 'atom'),
        lists: mk(L.LISTS_N * 4, S | CD | CS, 'lists'),
        field: mk(L.FIELD_N * 4, S | CD | CS, 'field'),
        genomes: mk((L.GMAX + 1) * GV * 16, S | CD | CS, 'genomes'),
        out: mk(L.OUT_N * 4, S | CS, 'out'),
        slots: mk(L.MAX * 32, S, 'slots'),
        rbGenomes: mk(L.GMAX * GSUM_N * 4, GPUBufferUsage.MAP_READ | CD, 'rb-genomes'),
        rbStats: mk((CTRL_N + STATS_N) * 4, GPUBufferUsage.MAP_READ | CD, 'rb-stats'),
        rbSample: mk(SAMPLE_N * TS * 4, GPUBufferUsage.MAP_READ | CD, 'rb-sample'),
        rbInsp: mk(INSP_N * 4, GPUBufferUsage.MAP_READ | CD, 'rb-insp'),
        rbMini: mk(MN * MN * 16, GPUBufferUsage.MAP_READ | CD, 'rb-mini'),
      };
      this.rb = { stats: { buf: this.buffers.rbStats, busy: false }, sample: { buf: this.buffers.rbSample, busy: false }, insp: { buf: this.buffers.rbInsp, busy: false }, genomes: { buf: this.buffers.rbGenomes, busy: false }, mini: { buf: this.buffers.rbMini, busy: false } };

      // Pipelines de cómputo.
      dev.pushErrorScope('validation');
      const cmod = dev.createShaderModule({ code: computeWGSL(L, this.p), label: 'fsim-compute' });
      const rmod = dev.createShaderModule({ code: renderWGSL(L, this.p), label: 'fsim-render' });
      for (const [mod, name] of [[cmod, 'cómputo'], [rmod, 'render']]) {
        const info = await mod.getCompilationInfo();
        const errs = info.messages.filter(m => m.type === 'error');
        if (errs.length) {
          const msg = errs.map(m => `${name} ${m.lineNum}:${m.linePos} ${m.message}`).join('\n');
          console.error(msg);
          throw new Error('Error compilando WGSL:\n' + msg);
        }
      }

      const vis = GPUShaderStage.COMPUTE;
      const cbgl = dev.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: vis, buffer: { type: 'uniform' } },
          ...[1, 2, 3, 4, 5, 6, 7, 8].map(b => ({ binding: b, visibility: vis, buffer: { type: 'storage' } })),
        ],
      });
      const cpl = dev.createPipelineLayout({ bindGroupLayouts: [cbgl] });
      const pipes = await Promise.all(COMPUTE_ENTRIES.map(([name]) =>
        dev.createComputePipelineAsync({ layout: cpl, compute: { module: cmod, entryPoint: name }, label: name })));
      this.cp = {};
      COMPUTE_ENTRIES.forEach(([name, wg], k) => { this.cp[name] = { pipe: pipes[k], wg }; });
      const B = this.buffers;
      this.cbg = dev.createBindGroup({
        layout: cbgl,
        entries: [
          { binding: 0, resource: { buffer: B.uniform } },
          { binding: 1, resource: { buffer: B.cells } },
          { binding: 2, resource: { buffer: B.meta } },
          { binding: 3, resource: { buffer: B.atom } },
          { binding: 4, resource: { buffer: B.lists } },
          { binding: 5, resource: { buffer: B.field } },
          { binding: 6, resource: { buffer: B.genomes } },
          { binding: 7, resource: { buffer: B.out } },
          { binding: 8, resource: { buffer: B.slots } },
        ],
      });

      // Pipelines de render.
      const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
      const rbgl = dev.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: VF, buffer: { type: 'uniform' } },
          { binding: 1, visibility: VF, buffer: { type: 'read-only-storage' } },
          { binding: 2, visibility: VF, buffer: { type: 'read-only-storage' } },
          { binding: 3, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
          { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
          { binding: 5, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
          { binding: 6, visibility: VF, buffer: { type: 'read-only-storage' } },
        ],
      });
      const rpl = dev.createPipelineLayout({ bindGroupLayouts: [rbgl] });
      const add = { srcFactor: 'one', dstFactor: 'one', operation: 'add' };
      const over = { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' };
      [this.fadePipe, this.cellPipe, this.presentPipe, this.pointPipe, this.discPipe] = await Promise.all([
        dev.createRenderPipelineAsync({
          layout: rpl, vertex: { module: rmod, entryPoint: 'vsFull' },
          fragment: { module: rmod, entryPoint: 'fsFade', targets: [{ format: 'rgba16float' }] },
          primitive: { topology: 'triangle-list' },
        }),
        dev.createRenderPipelineAsync({
          layout: rpl, vertex: { module: rmod, entryPoint: 'vsCell' },
          fragment: { module: rmod, entryPoint: 'fsCell', targets: [{ format: 'rgba16float', blend: { color: add, alpha: add } }] },
          primitive: { topology: 'triangle-strip' },
        }),
        dev.createRenderPipelineAsync({
          layout: rpl, vertex: { module: rmod, entryPoint: 'vsFull' },
          fragment: { module: rmod, entryPoint: 'fsPresent', targets: [{ format: this.format }] },
          primitive: { topology: 'triangle-list' },
        }),
        dev.createRenderPipelineAsync({
          layout: rpl, vertex: { module: rmod, entryPoint: 'vsPoint' },
          fragment: { module: rmod, entryPoint: 'fsPoint', targets: [{ format: 'rgba16float', blend: { color: add, alpha: add } }] },
          primitive: { topology: 'point-list' },
        }),
        dev.createRenderPipelineAsync({
          layout: rpl, vertex: { module: rmod, entryPoint: 'vsCell' },
          fragment: { module: rmod, entryPoint: 'fsDisc', targets: [{ format: 'rgba16float', blend: { color: over, alpha: over } }] },
          primitive: { topology: 'triangle-strip' },
        }),
      ]);
      this.rbgl = rbgl;
      this.sampler = dev.createSampler({ magFilter: 'linear', minFilter: 'linear' });
      this.createRenderTargets();
      const err = await dev.popErrorScope();
      if (err) throw new Error('Error de validación WebGPU: ' + err.message);
      this.view = { cx: L.W / 2, cy: L.W / 2, zoom: 1, follow: false };
      this.ready = true;
    }

    /** Texturas de acumulación a la resolución del canvas (se rehacen al redimensionar). */
    createRenderTargets() {
      const dev = this.device, B = this.buffers;
      if (this.textures) for (const t of this.textures) t.destroy();
      const w = Math.max(1, this.canvas.width), h = Math.max(1, this.canvas.height);
      this.textures = [0, 1].map(() => dev.createTexture({
        size: [w, h], format: 'rgba16float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      }));
      this.texViews = this.textures.map(t => t.createView());
      this.rbg = [0, 1].map(k => dev.createBindGroup({
        layout: this.rbgl,
        entries: [
          { binding: 0, resource: { buffer: B.runiform } },
          { binding: 1, resource: { buffer: B.cells } },
          { binding: 2, resource: { buffer: B.meta } },
          { binding: 3, resource: { buffer: B.field } },
          { binding: 4, resource: this.texViews[k] },
          { binding: 5, resource: this.sampler },
          { binding: 6, resource: { buffer: B.genomes } },
        ],
      }));
      this.viewChanged = true;
    }

    // ── Cámara ──────────────────────────────────────────────────────────────
    /** Píxeles por unidad de mundo con zoom 1: el mundo cubre el lado mayor (sin franjas vacías). */
    get baseScale() { return Math.max(this.canvas.width, this.canvas.height) / this.L.W; }
    get scale() { return this.baseScale * this.view.zoom; }
    /** Zona visible en unidades de mundo: centro y semiancho / semialto. */
    viewRect() {
      const c = this.cameraCenter(), s = this.scale;
      return { cx: c.x, cy: c.y, hw: this.canvas.width / s / 2, hh: this.canvas.height / s / 2, W: this.L.W };
    }
    /** Centra la cámara en un punto del mundo (deja de seguir a la célula). */
    centerOn(x, y) {
      const W = this.L.W, v = this.view;
      v.follow = false;
      v.cx = ((x % W) + W) % W; v.cy = ((y % W) + W) % W;
      this.viewChanged = true;
    }
    /** Coordenadas CSS relativas al canvas → mundo. */
    screenToWorld(x, y) {
      const k = this.canvas.width / Math.max(1, this.canvas.clientWidth);
      const c = this.cameraCenter(), W = this.L.W, s = this.scale;
      const wx = c.x + (x * k - this.canvas.width / 2) / s;
      const wy = c.y + (y * k - this.canvas.height / 2) / s;
      return { x: ((wx % W) + W) % W, y: ((wy % W) + W) % W };
    }
    cameraCenter() {
      const v = this.view;
      if (v.follow && this.followPos) return this.followPos;
      return { x: v.cx, y: v.cy };
    }
    zoomAt(x, y, factor) {
      const v = this.view, before = this.screenToWorld(x, y);
      const z = Math.min(80, Math.max(1, v.zoom * factor));
      if (z === v.zoom) return;
      const k = this.canvas.width / Math.max(1, this.canvas.clientWidth);
      if (!v.follow) {
        const s = this.baseScale * z, W = this.L.W;
        v.cx = (((before.x - (x * k - this.canvas.width / 2) / s) % W) + W) % W;
        v.cy = (((before.y - (y * k - this.canvas.height / 2) / s) % W) + W) % W;
      }
      v.zoom = z;
      this.viewChanged = true;
    }
    panBy(dx, dy) {
      const v = this.view;
      if (v.follow) return;
      const k = this.canvas.width / Math.max(1, this.canvas.clientWidth), s = this.scale, W = this.L.W;
      v.cx = (((v.cx - (dx * k) / s) % W) + W) % W;
      v.cy = (((v.cy - (dy * k) / s) % W) + W) % W;
      this.viewChanged = true;
    }
    resetView() {
      Object.assign(this.view, { cx: this.L.W / 2, cy: this.L.W / 2, zoom: 1, follow: false });
      this.viewChanged = true;
    }
    setFollow(on, pos) {
      const v = this.view;
      if (!on && v.follow && this.followPos) { v.cx = this.followPos.x; v.cy = this.followPos.y; }
      v.follow = on;
      if (pos) this.followPos = pos;
      this.viewChanged = true;
    }

    // ── Parámetros ──────────────────────────────────────────────────────────
    writeUniform(opts) {
      const f = this.uf, u = this.uu, p = this.p, L = this.L;
      opts = opts || {};
      f[0] = L.W; f[1] = L.W; f[2] = L.NBX / L.W; f[3] = p.foodRes;
      f[4] = p.uptake; f[5] = p.foodYield; f[6] = p.growCost; f[7] = p.basal;
      f[8] = p.cellCost; f[9] = p.moveCost; f[10] = p.divCost; f[11] = p.maxAge;
      f[12] = p.recycle; f[13] = p.bite; f[14] = p.predYield; f[15] = p.attackCost;
      f[16] = p.shareRate; f[17] = p.emitRate; f[18] = p.emitCost; f[19] = p.adhesion;
      f[20] = p.regen; f[21] = p.diffusion; f[22] = p.foodCap; f[23] = p.fertility;
      f[24] = p.seasonAmp; f[25] = p.seasonPeriod; f[26] = p.patchDrift; f[27] = this.waveNorm || 1;
      f[28] = p.mutation; f[29] = p.mutProb; f[30] = p.perception; f[31] = p.maxNeighbors;
      f[32] = p.kinDist; f[33] = p.sigRes; f[34] = p.sigDA; f[35] = p.sigDecayA;
      f[36] = p.sigDB; f[37] = p.sigDecayB; f[38] = p.brainEvery; f[39] = p.groupDefense;
      const t = opts.tool;
      f[40] = t ? t.x : 0; f[41] = t ? t.y : 0; f[42] = t ? t.r : 0; f[43] = t ? (t.amount || 0) : 0;
      const pk = opts.pick;
      f[44] = pk && pk.mode === 'pick' ? pk.x : 0; f[45] = pk && pk.mode === 'pick' ? pk.y : 0;
      f[46] = pk && pk.mode === 'pick' ? pk.r : 0; f[47] = p.patchPow;
      u[48] = t && t.type === 'spawn' ? t.count : 0;
      u[49] = pk && pk.mode === 'body' ? pk.body >>> 0 : 0xFFFFFFFF;
      u[50] = pk ? PICK_MODES[pk.mode] || 0 : 0;
      u[51] = pk && (pk.mode === 'id' || pk.mode === 'body') ? pk.id >>> 0 : 0;
      if (pk && pk.mode === 'find') f[46] = pk.minSize || 8;
      u[52] = (Math.random() * 4294967295) >>> 0;
      f[53] = p.adhCost || 0; f[54] = p.adhMutual || 0; f[55] = p.regenLogistic || 0;
      const w = this.waves || [];
      for (let k = 0; k < 6; k++) {
        const wv = w[k] || { kx: 0, ky: 0, ph: 0, w: 0, a: 0 };
        f[56 + k * 4] = wv.kx; f[57 + k * 4] = wv.ky; f[58 + k * 4] = wv.ph; f[59 + k * 4] = wv.w;
        f[80 + k] = wv.a;
      }
      f[86] = 0; f[87] = 0;
      f[88] = p.adhRange || 1.8; f[89] = p.stiffness || 1; f[90] = p.contactInh || 0; f[91] = p.crowdLimit || 0;
      f[92] = p.quorum || 0; f[93] = p.sigTox || 0; f[94] = p.bodies ? 1 : 0; f[95] = p.bond || 0;
      f[96] = p.gape || 0; f[97] = p.exposure || 0; f[98] = p.gapeCap || 0; f[99] = this.miniMode || 0;
      f[100] = p.germline ? 1 : 0; f[101] = p.somaBonus || 0; f[102] = p.germCohesion || 0; f[103] = p.bodyGap || 0;
      f[104] = p.somaTypes || 1; f[105] = p.typeCohesion || 0; f[106] = p.openFunctions ? 1 : 0; f[107] = p.typeSorting || 0;
      f[108] = p.lifeCycle ? 1 : 0; f[109] = p.adultMin || 15; f[110] = p.fragmentation ? 1 : 0; f[111] = p.mateStiffness || 0;
      f[112] = p.depthInput ? 1 : 0; f[113] = p.hetSlide || 0; f[114] = p.homoAdh || 0; f[115] = p.swapRate || 0;
      f[116] = p.somaDivs || 0; f[117] = p.somaAtSite ? 1 : 0; f[118] = p.divPolarity ? 1 : 0; f[119] = p.polForce || 0;
      f[120] = p.adultSpan || 300; f[121] = p.porosity ? 1 : 0; f[122] = p.porForce || 0; f[123] = p.cycleMin || 0;
      f[124] = p.resources ? 1 : 0; f[125] = p.lightFlux ?? 0.25; f[126] = p.lightBands ?? 0.85; f[127] = p.detDecay ?? 0.0003;
      f[128] = p.detFrac ?? 0.85; f[129] = p.tradeoff || 2; f[130] = p.detDiff ?? 0.3; f[131] = p.detYield ?? 1;
      f[132] = p.preyPref ? 1 : 0; f[133] = p.prefPow ?? 0.5; f[134] = p.learnRate ?? 0.05; f[135] = p.regions ? 1 : 0;
      f[136] = p.barriers || 0; f[137] = 0; f[138] = 0; f[139] = 0;
      this.device.queue.writeBuffer(this.buffers.uniform, 0, this.uData);
    }

    dispatch(pass, name, n) {
      const e = this.cp[name];
      pass.setPipeline(e.pipe);
      pass.dispatchWorkgroups(Math.max(1, Math.ceil(n / e.wg)));
    }

    encodeTick(pass, reorder, sizes, k) {
      const L = this.L;
      if (reorder) {
        this.dispatch(pass, 'clearBins', L.NB);
        this.dispatch(pass, 'countCells', L.MAX);
        this.dispatch(pass, 'scanBins', 256);
        this.dispatch(pass, 'scatterCells', L.MAX);
        for (const n of ['orderInit', 'gather0', 'put0', 'gather1', 'put1', 'gather2', 'put2', 'gather3', 'put3', 'freeRebuild']) {
          this.dispatch(pass, n, L.MAX);
        }
        this.reorders = (this.reorders || 0) + 1;
      }
      this.dispatch(pass, 'clearBins', L.NB);
      this.dispatch(pass, 'countCells', L.MAX);
      this.dispatch(pass, 'scanBins', 256);
      this.dispatch(pass, 'scatterCells', L.MAX);
      // Tamaño de los organismos (boca de las depredadoras, inspector): componentes conexas,
      // repartidas en varios ticks entre dos reordenaciones (los índices no cambian) para no dar tirones.
      if (sizes >= 0 && this.p.bodies) {
        if (sizes === 0) this.dispatch(pass, 'ccInit', L.MAX);
        if (sizes <= 4) { this.dispatch(pass, 'ccHook', L.MAX); this.dispatch(pass, 'ccJump', L.MAX); }
        if (sizes === 4) {
          this.dispatch(pass, 'ccJump', L.MAX); this.dispatch(pass, 'ccCount', L.MAX); this.dispatch(pass, 'ccSize', L.MAX);
          if (this.p.fragmentation) { this.dispatch(pass, 'fragClear', L.MAX); this.dispatch(pass, 'fragMax', L.MAX); this.dispatch(pass, 'fragSplit', L.MAX); }
        }
      }
      this.dispatch(pass, 'think', L.MAX);
      // Intercambio de vecinas: cada `swapEvery` ticks (cuesta ~25 % de un tick cada vez).
      if (this.p.swapRate > 0 && this.p.germline && this.p.bodies && (k | 0) % (this.p.swapEvery || 1) === 0) { this.dispatch(pass, 'swapPropose', L.MAX); this.dispatch(pass, 'swapApply', L.MAX); }
      this.dispatch(pass, 'shareFood', L.FN);
      this.dispatch(pass, 'metabolism', L.MAX);
      this.dispatch(pass, 'births', BCAP);
      this.dispatch(pass, 'commit', 1);
      this.dispatch(pass, 'genomeGC', L.GMAX);
      if (this.p.resources || this.detDirty) {
        this.dispatch(pass, 'detUpdate', L.FN);
        this.dispatch(pass, 'detCopy', L.FN);
        this.detDirty = !!this.p.resources;
      }
      this.dispatch(pass, 'foodUpdate', L.FN);
      this.dispatch(pass, 'foodCopy', L.FN);
      this.dispatch(pass, 'sigUpdate', 2 * L.SN);
      this.dispatch(pass, 'sigCopy', 2 * L.SN);
    }

    // ── Genomas ─────────────────────────────────────────────────────────────
    randomGenome(rand, hue) {
      const g = new Float32Array(GF);
      const gauss = () => {
        let u = 0; while (u === 0) u = rand();
        return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
      };
      // Cabecera: tono, dieta, gen de masa de división, gen de velocidad.
      g[0] = hue === undefined ? rand() : hue;
      g[1] = rand() < 0.2 ? 0.3 + rand() * 0.5 : rand() * 0.12;
      g[2] = rand();
      g[3] = rand();
      // Genes de forma y función (bloques 1–2): cohesión de cada tipo celular [germen, t1, t2, t3]
      // y, para cada tipo de soma, cuánto dedica a proteger, absorber y moverse.
      for (let k = 8; k < 12; k++) g[k] = rand() * 2;
      for (let k = 12; k < 21; k++) g[k] = gauss() * 0.6;
      g[22] = gauss() * 0.8;   // gen 14: polaridad de división
      g[23] = gauss() * 0.8;   // gen 15: porosidad del tejido
      g[21] = gauss();   // tamaño adulto (ciclo de vida): 15 + 300·sigmoide(gen)
      // Bloque 3 (genes 16–23): estrategia de alimentación [luz, nutrientes, restos]; el resto, libre.
      for (let k = 24; k < 27; k++) g[k] = gauss() * 0.8;
      g[27] = rand() * 2;   // gen 19: firma (ángulo = fract(gen/2))
      g[28] = rand() * 2;   // gen 20: imagen de búsqueda
      g[29] = gauss();      // gen 21: especificidad (σ de 0,05 a 0,5)
      const s1 = 1.3 / Math.sqrt(NI), s2 = 1.6 / Math.sqrt(NH);
      for (let k = 8 * HB; k < 8 * OV; k++) g[k] = gauss() * s1;
      for (let k = 8 * OV; k < 8 * BV; k++) g[k] = gauss() * s2;
      const b = 8 * BV;
      for (let k = 0; k < NO; k++) g[b + k] = gauss() * 0.5;
      // Sesgos de partida: avanzar y dividirse un poco más; atacar, compartir y
      // emitir un poco menos. La evolución puede cambiarlo todo.
      g[b + 0] += 0.3;
      g[b + 3] -= 0.4; g[b + 4] -= 0.4;
      g[b + 5] -= 0.3; g[b + 6] -= 0.3;
      g[b + 7] += 0.6;
      g[b + 11] -= 1.0;   // hacer soma a la hija: al principio casi nunca
      return g;
    }

    /** Escribe un genoma, lo copia a un hueco libre y planta `count` células. */
    submitSpawn(genome, x, y, count, r) {
      const dev = this.device, L = this.L;
      dev.queue.writeBuffer(this.buffers.genomes, L.GMAX * GV * 16, packHalf(genome));
      this.writeUniform({ tool: { type: 'spawn', x, y, r, count } });
      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setBindGroup(0, this.cbg);
      this.dispatch(pass, 'allocGenome', 1);
      this.dispatch(pass, 'spawn', count);
      this.dispatch(pass, 'spawnCommit', 1);
      pass.end();
      dev.queue.submit([enc.finish()]);
    }

    seedFounders() {
      const p = this.p, rand = this.rand, W = this.L.W;
      const n = p.founders, off = rand();
      for (let s = 0; s < n; s++) {
        const hue = (off + s / n + (rand() - 0.5) * 0.4 / n) % 1;
        this.submitSpawn(this.randomGenome(rand, hue), rand() * W, rand() * W, p.cellsPerFounder, 16);
      }
    }

    // Mapa de regiones (con la semilla, sin tocar el sorteo de las fundadoras): fumarolas como manchas
    // gaussianas chicas; el resto se reparte entre someras, fondo, arrecife y mar abierto con ondas
    // lentas periódicas (el mundo es un toro) y un softmax, así las fronteras son graduales (ecotonos).
    regionMap() {
      const L = this.L, W = L.W, FW = L.FW, FN = L.FN, rand = mulberry32(((this.p.seed >>> 0) || 1) * 7919 + 13);
      const waves = [0, 1, 2, 3].map(() => [0, 1, 2].map(() => {
        let nx = 0, ny = 0;
        while (nx === 0 && ny === 0) { nx = Math.floor(rand() * 5) - 2; ny = Math.floor(rand() * 5) - 2; }
        return { kx: (2 * Math.PI * nx) / W, ky: (2 * Math.PI * ny) / W, ph: rand() * 2 * Math.PI, a: 0.6 + rand() * 0.6 };
      }));
      const bias = [0, 0, -0.25, 0.05];   // someras, fondo, arrecife (un poco más raro), mar abierto
      const vents = Array.from({ length: Math.max(4, Math.round(6 * (W / 1024) ** 2)) }, () => [rand() * W, rand() * W]);
      const vr = W / 24, out = new Float32Array(5 * FN);
      for (let k = 0; k < FN; k++) {
        const x = ((k % FW) + 0.5) * this.p.foodRes, y = (Math.floor(k / FW) + 0.5) * this.p.foodRes;
        let vent = 0;
        for (const [cx, cy] of vents) {
          let dx = Math.abs(x - cx), dy = Math.abs(y - cy);
          dx = Math.min(dx, W - dx); dy = Math.min(dy, W - dy);
          vent += Math.exp(-(dx * dx + dy * dy) / (2 * vr * vr));
        }
        vent = Math.min(vent, 1);
        const z = waves.map((ws, r) => 14 * (ws.reduce((a, w) => a + w.a * Math.cos(w.kx * x + w.ky * y + w.ph), 0) / 2.4 + bias[r]));
        const mx = Math.max(...z), ez = z.map(v => Math.exp(v - mx)), se = ez.reduce((a, b) => a + b, 0);
        const rest = 1 - vent;
        out[k] = rest * ez[0] / se;            // someras
        out[FN + k] = rest * ez[1] / se;       // fondo
        out[2 * FN + k] = vent;                // fumarolas
        out[3 * FN + k] = rest * ez[2] / se;   // arrecife (mar abierto = rest · ez[3]/se, implícito)
      }
      // Barreras: casillas del borde entre regiones dominantes (grosor 2 casillas). Cada una lleva el
      // cuantil de un ruido suave; con barriers = b se cierra la fracción b del borde y los pasos quedan
      // en tramos continuos.
      const dom = new Uint8Array(FN);
      for (let k = 0; k < FN; k++) {
        const v = [Math.max(0, 1 - out[k] - out[FN + k] - out[2 * FN + k] - out[3 * FN + k]), out[k], out[FN + k], out[2 * FN + k], out[3 * FN + k]];
        let r = 0; for (let j = 1; j < 5; j++) if (v[j] > v[r]) r = j;
        dom[k] = r;
      }
      const gw = [0, 1, 2].map(() => {
        let nx = 0, ny = 0;
        while (nx === 0 && ny === 0) { nx = Math.floor(rand() * 13) - 6; ny = Math.floor(rand() * 13) - 6; }
        return { kx: (2 * Math.PI * nx) / FW, ky: (2 * Math.PI * ny) / FW, ph: rand() * 2 * Math.PI };
      });
      const edge = [];
      for (let y = 0; y < FW; y++) for (let x = 0; x < FW; x++) {
        const k = y * FW + x;
        let b = false;
        for (let dy = -1; dy <= 1 && !b; dy++) for (let dx = -1; dx <= 1; dx++) {
          if (dom[((y + dy + FW) % FW) * FW + ((x + dx + FW) % FW)] !== dom[k]) { b = true; break; }
        }
        if (b) edge.push([k, gw.reduce((a, w) => a + Math.cos(w.kx * x + w.ky * y + w.ph), 0)]);
      }
      edge.sort((a, b) => a[1] - b[1]);
      edge.forEach(([k], j) => { out[4 * FN + k] = (j + 1) / edge.length; });
      return out;
    }

    reset(seed) {
      if (!this.ready) return;
      const dev = this.device, L = this.L, p = this.p, B = this.buffers;
      if (seed !== undefined) p.seed = seed;
      this.rand = mulberry32((p.seed >>> 0) || 1);
      const rand = this.rand;
      this.waves = [];
      let norm = 0;
      for (let k = 0; k < 6; k++) {
        let nx = 0, ny = 0;
        while (nx === 0 && ny === 0) { nx = Math.floor(rand() * 7) - 3; ny = Math.floor(rand() * 7) - 3; }
        const a = 0.6 + rand() * 0.6;
        norm += a;
        this.waves.push({ kx: (2 * Math.PI * nx) / L.W, ky: (2 * Math.PI * ny) / L.W, ph: rand() * Math.PI * 2, w: (rand() - 0.5) * 0.0016, a });
      }
      this.waveNorm = 1 / norm;

      const enc = dev.createCommandEncoder();
      enc.clearBuffer(B.meta); enc.clearBuffer(B.atom); enc.clearBuffer(B.lists); enc.clearBuffer(B.field);
      dev.queue.submit([enc.finish()]);
      const free = new Uint32Array(L.MAX);
      for (let k = 0; k < L.MAX; k++) free[k] = L.MAX - 1 - k;
      dev.queue.writeBuffer(B.lists, L.FREE * 4, free);
      const gfree = new Uint32Array(L.GMAX);
      for (let k = 0; k < L.GMAX; k++) gfree[k] = L.GMAX - 1 - k;
      dev.queue.writeBuffer(B.lists, L.GFREE * 4, gfree);
      dev.queue.writeBuffer(B.field, L.REGW * 4, this.regionMap());
      const ctrl = new Uint32Array(12);
      ctrl[0] = L.MAX; ctrl[3] = 1; ctrl[8] = L.GMAX;
      dev.queue.writeBuffer(B.atom, L.CTRL * 4, ctrl);
      this.writeUniform({});
      const e2 = dev.createCommandEncoder();
      const pass = e2.beginComputePass();
      pass.setBindGroup(0, this.cbg);
      this.dispatch(pass, 'foodInit', L.FN);
      pass.end();
      for (const v of this.texViews) {
        e2.beginRenderPass({ colorAttachments: [{ view: v, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] }).end();
      }
      dev.queue.submit([e2.finish()]);
      this.seedFounders();
      this.tick = 0;
      this.lastStatsTick = -1e9;
      this.extinctSince = -1;
      this.tools.length = 0;
      this.inspectReq = null;
    }

    // ── Interfaz pública ────────────────────────────────────────────────────
    queueTool(t) {
      if (t.type === 'spawn') {
        t.genome = this.randomGenome(Math.random);
        t.count = t.count || 400;
      }
      if (t.type === 'food') t.amount = 0.35 * this.p.foodCap;
      // Las brochas sólo necesitan la última posición pendiente.
      if (t.type !== 'spawn' && this.tools.length && this.tools[this.tools.length - 1].type === t.type) {
        this.tools[this.tools.length - 1] = t;
      } else this.tools.push(t);
    }
    /** Pide una consulta de célula u organismo. Los pedidos del usuario (clic, «Otro», «El más grande»)
     *  no se pisan con la consulta periódica del seguimiento mientras esperan su turno. */
    requestInspect(req) {
      const user = r => r && (r.mode === 'pick' || r.mode === 'find' || r.mode === 'biggest');
      if (user(this.inspectReq) && !user(req)) return;
      this.inspectReq = req;
    }
    requestSample() { this.wantSample = true; }
    requestGenomes() { this.wantGenomes = true; }
    /** Pide el minimapa coloreado con el modo dado (lineage, behavior, …). */
    requestMini(mode) { this.wantMini = true; this.miniMode = COLOR_MODE_INDEX[mode] || 0; }
    setHighlight(g) { this.highlight = g == null ? null : g >>> 0; }

    resize(cssW, cssH) {
      // Resolución interna: la del dispositivo (hasta 2×), pero sin pasar de 2560 px en el lado mayor:
      // la pasada final se paga por píxel y, con zoom 1, el mundo no tiene más detalle que eso.
      const dpr = Math.min(window.devicePixelRatio || 1, 2, 2560 / Math.max(1, cssW, cssH));
      this.canvas.style.width = cssW + 'px';
      this.canvas.style.height = cssH + 'px';
      const w = Math.max(1, Math.round(cssW * dpr)), h = Math.max(1, Math.round(cssH * dpr));
      const changed = w !== this.canvas.width || h !== this.canvas.height;
      this.canvas.width = w;
      this.canvas.height = h;
      this.dpr = dpr;
      if (changed && this.rbgl) this.createRenderTargets();
    }

    readback(rb, fn) {
      rb.busy = true;
      rb.buf.mapAsync(GPUMapMode.READ).then(() => {
        const data = rb.buf.getMappedRange().slice(0);
        rb.buf.unmap();
        rb.busy = false;
        fn(data);
      }).catch(() => { rb.busy = false; });
    }

    frame(ticksWanted, view) {
      if (!this.ready || this.inFlight) return 0;
      const dev = this.device, L = this.L, B = this.buffers;

      // Herramienta pendiente (una por frame).
      let tool = this.tools.shift() || null;
      if (tool && tool.type === 'spawn') {
        this.submitSpawn(tool.genome, tool.x, tool.y, tool.count, tool.r);
        tool = null;
      }
      if (this.pendingReseed) { this.pendingReseed = false; this.seedFounders(); }

      const ticks = Math.max(0, Math.min(ticksWanted | 0, this.tickBudget));
      const doStats = !this.rb.stats.busy && this.tick + ticks - this.lastStatsTick >= this.statsEvery;
      const doSample = this.wantSample && !this.rb.sample.busy;
      const pick = !this.rb.insp.busy ? this.inspectReq : null;
      const doGenomes = this.wantGenomes && !this.rb.genomes.busy;
      const doMini = this.wantMini && !this.rb.mini.busy;
      this.writeUniform({ tool, pick });

      const enc = dev.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setBindGroup(0, this.cbg);
      if (tool && tool.type === 'food') this.dispatch(pass, 'addFood', L.FN);
      if (tool && tool.type === 'kill') this.dispatch(pass, 'killArea', L.MAX);
      for (let t = 0; t < ticks; t++) {
        const k = this.tick + t;
        const ph = (k % 64) - 8;   // fase del recuento de organismos: ticks 8–12 de cada 64
        this.encodeTick(pass, this.p.reorderEvery > 0 && k % this.p.reorderEvery === 0, ph >= 0 && ph <= 4 ? ph : -1, k);
      }
      if (doStats) { this.dispatch(pass, 'clearStats', STATS_N); this.dispatch(pass, 'stats', L.MAX); }
      if (doSample) this.dispatch(pass, 'sampleCells', SAMPLE_N);
      if (pick) { this.dispatch(pass, 'pickClear', 1); this.dispatch(pass, 'pickFind', L.MAX); if (pick.mode === 'biggest') this.dispatch(pass, 'pickBig', L.MAX); this.dispatch(pass, 'pickResolve', 1); this.dispatch(pass, 'orgAccum', L.MAX); this.dispatch(pass, 'pickWrite', 1); }
      if (doGenomes) { this.dispatch(pass, 'clearGacc', L.GMAX * 8); this.dispatch(pass, 'genomeAccum', L.MAX); this.dispatch(pass, 'genomeSummary', L.GMAX); }
      if (doMini) { this.dispatch(pass, 'miniClear', MN * MN * 4); this.dispatch(pass, 'miniAccum', L.MAX); }
      pass.end();
      if (doStats) enc.copyBufferToBuffer(B.atom, L.CTRL * 4, B.rbStats, 0, (CTRL_N + STATS_N) * 4);
      if (doSample) enc.copyBufferToBuffer(B.out, L.SAMP * 4, B.rbSample, 0, SAMPLE_N * TS * 4);
      if (pick) enc.copyBufferToBuffer(B.out, L.INSP * 4, B.rbInsp, 0, INSP_N * 4);
      if (doGenomes) enc.copyBufferToBuffer(B.out, L.GSUM * 4, B.rbGenomes, 0, L.GMAX * GSUM_N * 4);
      if (doMini) enc.copyBufferToBuffer(B.atom, L.MINI * 4, B.rbMini, 0, MN * MN * 16);

      dev.queue.submit([enc.finish()]);
      this.tick += ticks;

      // Medimos sólo el cómputo para ajustar cuántos ticks caben por frame.
      this.inFlight = true;
      const t0 = performance.now();
      dev.queue.onSubmittedWorkDone().then(() => {
        this.inFlight = false;
        const dt = performance.now() - t0;
        this.gpuMs = dt;
        if (ticks > 0) this.msPerTick = dt / ticks;
        if (ticks >= this.tickBudget) {
          if (dt > 14 && this.tickBudget > 1) this.tickBudget = Math.max(1, Math.floor(this.tickBudget * 0.8));
          else if (dt < 9) this.tickBudget = Math.min(64, this.tickBudget + 1);
        }
      });

      if (view) {
        const enc2 = dev.createCommandEncoder();
        this.encodeRender(enc2, view);
        dev.queue.submit([enc2.finish()]);
      }

      if (doStats) {
        this.lastStatsTick = this.tick;
        this.readback(this.rb.stats, buf => this.handleStats(buf));
      }
      if (doSample) {
        this.wantSample = false;
        this.readback(this.rb.sample, buf => this.handleSample(buf));
      }
      if (pick) {
        this.inspectReq = null;
        this.readback(this.rb.insp, buf => this.handleInspect(buf, pick));
      }
      if (doGenomes) {
        this.wantGenomes = false;
        this.readback(this.rb.genomes, buf => this.handleGenomes(buf));
      }
      if (doMini) {
        this.wantMini = false;
        this.readback(this.rb.mini, buf => { if (this.onMini) this.onMini(new Uint32Array(buf), MN); });
      }
      return ticks;
    }

    encodeRender(enc, view, tw) {
      const L = this.L, f = this.rf, u = this.ru, p = this.p, cam = this.view;
      const modes = COLOR_MODE_INDEX;
      const sel = view.selected;
      f[0] = L.W; f[1] = L.W; f[2] = this.canvas.width; f[3] = this.canvas.height;
      // Sin estelas en el frame en que se mueve la cámara (o si la cámara sigue a una célula).
      f[4] = view.trails && !this.viewChanged && !cam.follow ? 0.6 : 0;
      u[5] = modes[view.colorMode] || 0; u[6] = view.showFood ? 1 : 0; u[7] = view.showSignals ? 1 : 0;
      u[8] = sel ? sel.idx >>> 0 : 0; u[9] = sel ? sel.id >>> 0 : 0; u[10] = sel ? 1 : 0; f[11] = 1.2;
      f[12] = this.dpr || 1; f[13] = 1 / (p.foodCap * Math.max(0.3, p.fertility) * (1 + p.seasonAmp)); f[14] = 0.35;
      f[15] = this.scale;
      f[16] = cam.cx; f[17] = cam.cy; u[18] = cam.follow && sel ? 1 : 0; f[19] = 0.9;
      const c = view.cursor;
      f[20] = c ? c.x : 0; f[21] = c ? c.y : 0; f[22] = c ? c.r : 0; f[23] = c ? 1 : 0;
      const cc = (c && c.rgba) || [1, 1, 1, 0.5];
      f[24] = cc[0]; f[25] = cc[1]; f[26] = cc[2]; f[27] = cc[3];
      // Nivel de detalle: con poco zoom, puntos sobre una acumulación a la resolución del
      // mundo; con zoom medio, halos a media resolución; con mucho zoom, discos a resolución completa.
      const pointMode = cam.zoom < 1.6;
      const big = Math.max(this.canvas.width, this.canvas.height);
      const rs = pointMode ? Math.min(1, Math.max(0.3, (L.W * cam.zoom) / big))
        : cam.zoom < 2.5 ? Math.min(1, Math.max(0.5, 1100 / big)) : 1;
      f[32] = pointMode ? 0.16 : 0; f[33] = p.germline && p.bodies ? 1 : 0; f[34] = p.openFunctions ? 1 : 0;
      u[35] = sel && sel.body != null ? sel.body >>> 0 : 0xFFFFFFFF;
      f[36] = p.resources ? 1 : 0; f[37] = p.lightBands ?? 0.85; f[38] = p.regions ? 1 : 0; f[39] = p.barriers || 0;
      this.pointMode = pointMode;
      if (rs !== this.lastRs) { this.lastRs = rs; f[4] = 0; }
      f[28] = rs; u[29] = this.highlight == null ? 0xFFFFFFFF : this.highlight;
      f[30] = this.textures[0].width; f[31] = this.textures[0].height;
      this.renderScale = rs;
      this.device.queue.writeBuffer(this.buffers.runiform, 0, this.rData);
      this.viewChanged = false;

      const cur = this.cur, prev = 1 - cur;
      const rp = enc.beginRenderPass({
        timestampWrites: tw ? { querySet: tw.querySet, beginningOfPassWriteIndex: tw.beginningOfPassWriteIndex } : undefined,
        colorAttachments: [{ view: this.texViews[cur], loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      });
      rp.setBindGroup(0, this.rbg[prev]);
      rp.setViewport(0, 0, Math.ceil(this.canvas.width * rs), Math.ceil(this.canvas.height * rs), 0, 1);
      rp.setPipeline(this.fadePipe);
      rp.draw(3);
      if (this.pointMode) {
        rp.setPipeline(this.pointPipe);
        rp.draw(L.MAX);
      } else {
        // Discos opacos cuando una célula típica mide al menos ~2,5 px de radio en pantalla.
        rp.setPipeline(this.scale * RADIUS_K >= 2.5 ? this.discPipe : this.cellPipe);
        rp.draw(4, L.MAX);
      }
      rp.end();
      const pp = enc.beginRenderPass({
        timestampWrites: tw ? { querySet: tw.querySet, endOfPassWriteIndex: tw.endOfPassWriteIndex } : undefined,
        colorAttachments: [{ view: this.ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      });
      pp.setBindGroup(0, this.rbg[cur]);
      pp.setPipeline(this.presentPipe);
      pp.draw(3);
      pp.end();
      this.cur = prev;
    }

    handleStats(buf) {
      const a = new Uint32Array(buf), s = CTRL_N;
      const n = a[s + 61];
      const hist = new Float32Array(48);
      let lineages = 0;
      for (let b = 0; b < 48; b++) {
        hist[b] = n ? a[s + b] / n : 0;
        if (hist[b] > 0.01) lineages++;
      }
      const means = [0];
      for (let k = 1; k < 12; k++) means.push(n ? a[s + 47 + k] / 1000 / n : 0);
      const st = {
        tick: a[4], n, alive: a[2], hist, means, lineages,
        predators: n ? a[s + 59] / n : 0,
        maxGen: a[s + 60],
        meanMass: n ? a[s + 62] / 100 / n : 0,
        // Multicelularidad (modo cuerpos) y estado energético.
        inOrg: n ? a[s + 63] / n : 0,
        inOrg20: n ? a[s + 64] / n : 0,
        organisms: Math.round(a[s + 65] / 1000),
        orgSizeCell: a[s + 63] ? (a[s + 66] * 4) / a[s + 63] : 0,
        fates: [a[s + 67], a[s + 68], a[s + 69], a[s + 70]],
        reserve: n ? a[s + 71] / 100 / n : 0,
        strategies: this.p.resources ? [a[s + 72], a[s + 73], a[s + 74], a[s + 75]] : null,
        prey: this.p.preyPref ? {
          sig: Array.from(a.subarray(s + 80, s + 96)), img: Array.from(a.subarray(s + 96, s + 112)),
          width: a[s + 113] ? a[s + 112] / 1000 / a[s + 113] : 0, hunters: a[s + 113],
        } : null,
        genomes: this.L.GMAX - a[8],
        births: a[5], deaths: a[6], kills: a[7], swaps: a[12], swapTries: a[13],
        season: this.season(),
      };
      this.lastStats = st;
      if (n === 0 && this.p.autoReseed) {
        if (this.extinctSince < 0) this.extinctSince = this.tick;
        else if (this.tick - this.extinctSince > 100) { this.pendingReseed = true; this.extinctSince = -1; }
      } else this.extinctSince = -1;
      if (this.onStats) this.onStats(st);
    }

    handleGenomes(buf) {
      const u = new Uint32Array(buf), L = this.L, W = L.W, TAU = Math.PI * 2;
      const ids = [];
      let total = 0;
      for (let g = 0; g < L.GMAX; g++) {
        const ref = u[g * GSUM_N];
        if (ref) { ids.push(g); total += ref; }
      }
      ids.sort((a, b) => u[b * GSUM_N] - u[a * GSUM_N]);
      const top = ids.slice(0, 12).map(g => {
        const o = g * GSUM_N, n = u[o];
        const m = k => u[o + 5 + k] / n / 100;
        const circ = (c, s2) => {
          const cx = c - 1, sx = s2 - 1;
          return { pos: ((Math.atan2(sx, cx) / TAU) * W + W) % W, conc: Math.hypot(cx, sx) };
        };
        const X = circ(m(4), m(5)), Y = circ(m(6), m(7));
        return {
          id: g, clones: n, share: n / Math.max(1, total),
          hue: fromHalf(u[o + 1] & 0xffff), diet: fromHalf(u[o + 1] >>> 16),
          divMass: 2 + 6 * fromHalf(u[o + 2] & 0xffff), speed: 0.15 + 0.85 * fromHalf(u[o + 2] >>> 16),
          born: u[o + 3], parent: u[o + 4] === 0xFFFFFFFF ? null : u[o + 4],
          adhesion: m(0), attack: m(1), sharing: m(2), emission: m(3),
          x: X.pos, y: Y.pos, spread: Math.min(X.conc, Y.conc),
        };
      });
      if (this.onGenomes) this.onGenomes({ top, distinct: ids.length, total, tick: this.tick });
    }

    handleSample(buf) {
      const f = new Float32Array(buf);
      const out = new Float32Array(SAMPLE_N * TS);
      let c = 0;
      for (let k = 0; k < SAMPLE_N; k++) {
        if (!(f[k * TS] >= 0)) continue;
        out.set(f.subarray(k * TS, k * TS + TS), c * TS);
        c++;
      }
      if (this.onSample) this.onSample({ data: out, count: c, stride: TS });
    }

    handleInspect(buf, req) {
      const u = new Uint32Array(buf), f = new Float32Array(buf);
      let desc = null;
      if (u[0] === 1) {
        desc = {
          followed: u[1] === 1, moved: u[1] === 2, idx: u[2], id: u[3], parent: u[4], gen: u[5], genome: u[6], clones: u[7],
          x: f[8], y: f[9], mass: f[10], energy: f[11], age: f[12], divMass: f[13], speed: f[14],
          hue: f[16], traits: Array.from(f.subarray(16, 28)),
        };
        desc.extra = [
          { label: 'Genoma', text: `#${desc.genome}` },
          { label: 'Clones vivos', text: desc.clones.toLocaleString('es-ES') },
          { label: 'Memoria 2', text: f[15].toFixed(2) },
        ];
        if (this.p.resources) {
          const ta = [f[49], f[50], f[51]];
          desc.strategy = { light: ta[0], nutrients: ta[1], detritus: ta[2] };
          desc.extra.push({ label: 'Estrategia', text: strategyText(ta) });
        }
        if (this.p.regions) desc.extra.push({ label: 'Región', text: REGION_NAMES[u[55]] || '—' });
        if (this.p.preyPref) {
          desc.extra.push({ label: 'Firma', text: `${Math.round(f[52] * 100)} / 100` });
          if (f[17] >= 0.4) desc.extra.push({ label: 'Busca', text: `firma ${Math.round(f[53] * 100)} · ${f[54] < 0.15 ? 'especialista' : f[54] > 0.3 ? 'generalista' : 'intermedia'} (σ ${f[54].toFixed(2)})` });
        }
        if (this.p.bodies) desc.extra.push({ label: 'Organismo', text: `#${u[28]} · ${u[29].toLocaleString('es-ES')} ${u[29] === 1 ? 'célula' : 'células'}` });
        if (this.p.bodies) {
          const counts = Array.from(u.subarray(31, 35));
          const funcs = [1, 2, 3].map(t => Array.from(f.subarray(34 + 3 * t, 37 + 3 * t)));
          desc.org = {
            body: u[28], n: counts.reduce((a, b) => a + b, 0), counts, funcs,
            cx: f[35], cy: f[36], adult: this.p.lifeCycle && this.p.germline ? f[46] : 0,
            polarity: this.p.divPolarity && this.p.germline ? f[47] : null,
            porosity: this.p.porosity && this.p.germline ? f[48] : null,
            strategy: this.p.resources ? strategyText([f[49], f[50], f[51]]) : null,
            germline: !!this.p.germline, open: !!this.p.openFunctions, types: this.p.somaTypes || 1,
          };
        }
        if (this.p.bodies && this.p.germline) desc.extra.push({ label: 'Tipo', text: (this.p.openFunctions && u[30] ? `soma · tipo ${u[30]} (funciones según sus genes)` : CELL_TYPES[u[30]]) || '—' });
      }
      if (this.onInspect) this.onInspect(desc, req);
    }

    /** Perfil de un tick: tiempo GPU (ms) de cada pasada, con timestamp-query. */
    /** Perfil de un tick: tiempo GPU (ms) de cada pasada, con timestamp-query. */
    async profile() {
      const dev = this.device, L = this.L;
      if (!dev.features.has('timestamp-query')) return 'timestamp-query no disponible';
      const sizes = { clearBins: L.NB, countCells: L.MAX, scanBins: 256, scatterCells: L.MAX, think: L.MAX, shareFood: L.FN, metabolism: L.MAX, births: BCAP, commit: 1, genomeGC: L.GMAX, foodUpdate: L.FN, foodCopy: L.FN, sigUpdate: 2 * L.SN, sigCopy: 2 * L.SN };
      const steps = Object.keys(sizes).map(n => ({ name: n, run: (enc, tw) => {
        const pass = enc.beginComputePass({ timestampWrites: tw });
        pass.setBindGroup(0, this.cbg);
        this.dispatch(pass, n, sizes[n]);
        pass.end();
      } }));
      const extra = (name, list) => steps.push({ name, run: (enc, tw) => {
        const pass = enc.beginComputePass({ timestampWrites: tw });
        pass.setBindGroup(0, this.cbg);
        for (const [n, size] of list) this.dispatch(pass, n, size);
        pass.end();
      } });
      extra('·stats', [['clearStats', STATS_N], ['stats', L.MAX]]);
      extra('·sample', [['sampleCells', SAMPLE_N]]);
      extra('·pick', [['pickClear', 1], ['pickFind', L.MAX], ['pickResolve', 1], ['orgAccum', L.MAX], ['pickWrite', 1]]);
      if (this.p.bodies) {
        extra('·cc (1 de 5 ticks)', [['ccHook', L.MAX], ['ccJump', L.MAX]]);
      }
      extra('·mini', [['miniClear', MN * MN * 4], ['miniAccum', L.MAX]]);
      steps.push({ name: '·render', run: (enc, tw) => this.encodeRender(enc, { colorMode: 'lineage', showFood: true, showSignals: false, trails: true }, tw) });
      const N = steps.length;
      const qs = dev.createQuerySet({ type: 'timestamp', count: N * 2 });
      const res = dev.createBuffer({ size: N * 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      const rb = dev.createBuffer({ size: N * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      while (this.inFlight) await dev.queue.onSubmittedWorkDone();
      this.writeUniform({ pick: { mode: 'id', id: 1 } });
      const enc = dev.createCommandEncoder();
      steps.forEach((st, k) => st.run(enc, { querySet: qs, beginningOfPassWriteIndex: 2 * k, endOfPassWriteIndex: 2 * k + 1 }));
      enc.resolveQuerySet(qs, 0, N * 2, res, 0);
      enc.copyBufferToBuffer(res, 0, rb, 0, N * 16);
      dev.queue.submit([enc.finish()]);
      this.tick += 1;
      await rb.mapAsync(GPUMapMode.READ);
      const t = new BigInt64Array(rb.getMappedRange().slice(0));
      rb.unmap();
      const out = {};
      let tickMs = 0;
      steps.forEach((st, k) => {
        const ms = Number(t[2 * k + 1] - t[2 * k]) / 1e6;
        out[st.name] = +ms.toFixed(3);
        if (st.name[0] !== '·') tickMs += ms;
      });
      out.tick = +tickMs.toFixed(3);
      qs.destroy(); res.destroy(); rb.destroy();
      return out;
    }

    /** Para pruebas sin requestAnimationFrame: avanza n ticks y espera a la GPU. */
    async runTicks(n, chunk) {
      chunk = chunk || 8;
      const saved = this.tickBudget;
      let done = 0;
      while (done < n) {
        while (this.inFlight) await this.device.queue.onSubmittedWorkDone();
        this.tickBudget = Math.min(chunk, n - done);
        done += this.frame(this.tickBudget, null);
      }
      await this.device.queue.onSubmittedWorkDone();
      this.tickBudget = saved;
      return done;
    }
  }

  root.FSimGPU = { GpuEngine, GPU_DEFAULTS, WORLDS, TRAITS, COLOR_MODES, GV, NI, NH, NO };
})(window);
