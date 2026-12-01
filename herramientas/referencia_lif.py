#!/usr/bin/env python3
"""
Simulación de referencia (CPU, numpy) del modelo LIF de Shiu et al. (2024)
sobre el conectoma FlyWire 783, para validar el motor WebGPU del modo Conectoma.

Lee las tablas originales (no el binario de FSim), así comprueba también la
conversión. Mismo orden de operaciones que Brian2 en cada paso de 0,1 ms:
integrar (solución exacta) → umbral → entradas (sinápticas con 1,8 ms de
retardo y de Poisson) → reinicio.

Uso:
  python3 herramientas/referencia_lif.py CARPETA_DATOS GRUPO_JSON [HZ] [MS] [ENSAYOS]
  GRUPO_JSON: lista de root_id a estimular, p. ej. '[7205759...]'
Imprime las neuronas más activas (root_id y Hz) en JSON.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DT = 0.1           # ms
V0 = VRST = -52.0  # mV
VTH = -45.0
TM, TAU = 20.0, 5.0
TRFC = 2.2
DELAY = 18         # pasos (1,8 ms)
WSYN = 0.275       # mV por sinapsis
WPOI = WSYN * 250  # salto de Poisson


def main():
    src = Path(sys.argv[1])
    stim_ids = json.loads(sys.argv[2])
    rate = float(sys.argv[3]) if len(sys.argv) > 3 else 150.0
    t_ms = float(sys.argv[4]) if len(sys.argv) > 4 else 1000.0
    trials = int(sys.argv[5]) if len(sys.argv) > 5 else 3

    comp = pd.read_csv(src / 'Completeness_783.csv', index_col=0)
    con = pd.read_parquet(src / 'Connectivity_783.parquet')
    root = comp.index.values
    n = len(root)
    pre = con['Presynaptic_Index'].values
    srt = np.argsort(pre, kind='stable')
    post = con['Postsynaptic_Index'].values[srt]
    w = con['Excitatory x Connectivity'].values[srt].astype(np.float64)
    offs = np.zeros(n + 1, dtype=np.int64)
    np.add.at(offs, pre + 1, 1)
    offs = np.cumsum(offs)
    stim = np.flatnonzero(np.isin(root, stim_ids))

    em = np.exp(-DT / TM)
    eg = np.exp(-DT / TAU)
    A = TAU / (TAU - TM)          # v_g = A·g
    nrfc = int(round(TRFC / DT))
    steps = int(round(t_ms / DT))
    counts = np.zeros(n, dtype=np.int64)
    rng = np.random.default_rng(1)

    for trial in range(trials):
        v = np.full(n, V0)
        g = np.zeros(n)
        rfc = np.zeros(n, dtype=np.int64)   # pasos de refractario que quedan
        ring = np.zeros((DELAY, n))
        is_stim = np.zeros(n, bool)
        is_stim[stim] = True
        for s in range(steps):
            act = rfc <= 0
            # integrar (exacto para el sistema lineal v, g)
            gv = A * g
            v = np.where(act, V0 + (v - V0 - gv) * em + gv * eg, v)
            g = np.where(act, g * eg, g)
            # umbral
            spk = act & (v > VTH)
            rfc -= 1
            # entradas que llegan ahora
            slot = s % DELAY
            g += ring[slot] * WSYN
            ring[slot] = 0
            hits = stim[rng.random(len(stim)) < rate * DT * 1e-3]
            v[hits] += WPOI
            # reinicio
            idx = np.flatnonzero(spk)
            v[idx] = VRST
            g[idx] = 0
            rfc[idx] = np.where(is_stim[idx], 0, nrfc)
            counts[idx] += 1
            # programar la entrada sináptica de estas espigas
            if len(idx):
                lo, hi = offs[idx], offs[idx + 1]
                tot = int((hi - lo).sum())
                if tot:
                    rows = np.repeat(np.arange(len(idx)), hi - lo)
                    e = np.arange(tot) - np.repeat(np.cumsum(hi - lo) - (hi - lo), hi - lo) + lo[rows]
                    np.add.at(ring[slot], post[e], w[e])
        print(f'ensayo {trial + 1}: {int(counts.sum())} espigas acumuladas', file=sys.stderr)

    hz = counts / trials / (t_ms / 1000)
    top = np.argsort(-hz)[:60]
    out = [{'root_id': int(root[i]), 'hz': round(float(hz[i]), 2)} for i in top if hz[i] > 0]
    print(json.dumps({'activas': int((hz > 0).sum()), 'top': out}))


if __name__ == '__main__':
    main()
