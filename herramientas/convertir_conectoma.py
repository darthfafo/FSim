#!/usr/bin/env python3
"""
Convierte el conectoma de FlyWire (versión 783) al formato compacto que usa
el modo Conectoma de FSim (conectoma/datos/).

Entradas (descargar a una carpeta y pasarla como argumento):
  - Connectivity_783.parquet y Completeness_783.csv
      https://github.com/philshiu/Drosophila_brain_model  (Shiu et al. 2024)
  - Supplemental_file1_neuron_annotations.tsv
      https://github.com/flyconnectome/flywire_annotations (Schlegel et al. 2024)

Uso:
  python3 herramientas/convertir_conectoma.py CARPETA_DATOS [SALIDA]

Requiere pandas, pyarrow y numpy.

Salidas (SALIDA = conectoma/datos por defecto):
  neuronas.bin.gz  — por neurona (en el orden nuevo, ver abajo):
                     posición int16×3, superclase u8, neurotransmisor u8,
                     lado u8, relleno u8, tipo u16, root_id u64.
  sinapsis.bin.gz  — conexiones en CSR por neurona presináptica:
                     desplazamientos u32 (N+1), destinos como varint de la
                     diferencia con el anterior de la fila, pesos int8
                     (-128 = escape a la lista int16 que sigue).
  neuronas.json    — tablas de nombres (superclases, neurotransmisores,
                     tipos) y grupos de estímulo predefinidos.

El peso de cada conexión es «Excitatory x Connectivity» del modelo de Shiu:
número de sinapsis con signo (negativo si el neurotransmisor predicho es GABA
o glutamato). Se guardan todas las conexiones, sin umbral, igual que el modelo.

Las neuronas se reordenan por curva de Morton de su posición: las conectadas
suelen estar cerca, así los índices de destino crecen poco dentro de cada fila
y el archivo comprime mucho mejor.
"""
import gzip
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MAGIC_NEU = b'FLYN'
MAGIC_SYN = b'FLYS'
VERSION = 1


def morton3(x, y, z, bits=10):
    """Código de Morton (Z-order) de enteros en [0, 2^bits)."""
    code = np.zeros(len(x), dtype=np.uint64)
    for b in range(bits):
        for k, v in enumerate((x, y, z)):
            code |= ((v.astype(np.uint64) >> np.uint64(b)) & np.uint64(1)) << np.uint64(3 * b + k)
    return code


def varint(arr):
    """Codifica enteros no negativos (< 2^21) como varint LEB128."""
    arr = arr.astype(np.uint32)
    n1 = arr < 0x80
    n2 = (arr < 0x4000) & ~n1
    n3 = ~(n1 | n2)
    if (arr >= 1 << 21).any():
        raise ValueError('varint fuera de rango')
    lens = n1 * 1 + n2 * 2 + n3 * 3
    out = np.zeros(int(lens.sum()), dtype=np.uint8)
    pos = np.concatenate([[0], np.cumsum(lens)[:-1]])
    out[pos] = np.where(n1, arr, (arr & 0x7F) | 0x80)
    m = ~n1
    out[pos[m] + 1] = np.where(n2[m], arr[m] >> 7, ((arr[m] >> 7) & 0x7F) | 0x80)
    out[pos[n3] + 2] = arr[n3] >> 14
    return out.tobytes()


def main():
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / 'conectoma' / 'datos'
    dst.mkdir(parents=True, exist_ok=True)

    comp = pd.read_csv(src / 'Completeness_783.csv', index_col=0)
    con = pd.read_parquet(src / 'Connectivity_783.parquet')
    ann = pd.read_csv(src / 'Supplemental_file1_neuron_annotations.tsv', sep='\t', low_memory=False)
    ann = ann.drop_duplicates('root_id').set_index('root_id')

    root = comp.index.values.astype(np.int64)
    n = len(root)
    a = ann.reindex(root)
    missing = a['pos_x'].isna()
    print(f'{n} neuronas; {int(missing.sum())} sin anotación')

    # Posición: el soma si se conoce, si no un punto del esqueleto. Vóxeles 4×4×40 nm → µm.
    sx = a['soma_x'].fillna(a['pos_x']).fillna(0).values * 0.004
    sy = a['soma_y'].fillna(a['pos_y']).fillna(0).values * 0.004
    sz = a['soma_z'].fillna(a['pos_z']).fillna(0).values * 0.040
    # Sin posición: al centro del cerebro.
    known = ~missing.values
    cx, cy, cz = sx[known].mean(), sy[known].mean(), sz[known].mean()
    sx[~known], sy[~known], sz[~known] = cx, cy, cz
    pos = np.stack([sx - cx, sy - cy, sz - cz], axis=1)
    print('extensión (µm):', pos.min(0).round(), pos.max(0).round())

    # Reordenar por Morton.
    q = ((pos - pos.min(0)) / (pos.max(0) - pos.min(0)).max() * 1023).astype(np.int64)
    order = np.argsort(morton3(q[:, 0], q[:, 1], q[:, 2]), kind='stable')
    new_of_old = np.empty(n, dtype=np.int64)
    new_of_old[order] = np.arange(n)

    def table(col, fill):
        vals = a[col].fillna(fill).astype(str).values[order]
        names = sorted(set(vals))
        idx = {s: i for i, s in enumerate(names)}
        return names, np.array([idx[s] for s in vals])

    sc_names, sc = table('super_class', 'desconocida')
    nt_names, nt = table('top_nt', 'desconocido')
    side_names, side = table('side', 'desconocido')
    ct_names, ct = table('cell_type', '')
    if len(ct_names) > 65535:
        raise ValueError('demasiados tipos')

    # ── neuronas.bin ────────────────────────────────────────────────────────
    p16 = np.clip(np.round(pos[order] * 10), -32767, 32767).astype('<i2')  # décimas de µm
    rec = np.zeros(n, dtype=[('p', '<i2', 3), ('sc', 'u1'), ('nt', 'u1'), ('side', 'u1'), ('pad', 'u1'), ('ct', '<u2')])
    rec['p'] = p16
    rec['sc'], rec['nt'], rec['side'], rec['ct'] = sc, nt, side, ct
    neu = MAGIC_NEU + struct.pack('<II', VERSION, n) + rec.tobytes() + root[order].astype('<u8').tobytes()
    with gzip.open(dst / 'neuronas.bin.gz', 'wb', compresslevel=9) as f:
        f.write(neu)

    # ── sinapsis.bin ────────────────────────────────────────────────────────
    pre = new_of_old[con['Presynaptic_Index'].values]
    post = new_of_old[con['Postsynaptic_Index'].values]
    w = con['Excitatory x Connectivity'].values.astype(np.int64)
    srt = np.lexsort((post, pre))
    pre, post, w = pre[srt], post[srt], w[srt]
    e = len(pre)
    offs = np.zeros(n + 1, dtype='<u4')
    np.add.at(offs, pre + 1, 1)
    offs = np.cumsum(offs).astype('<u4')
    d = np.diff(post, prepend=0)
    first = np.r_[True, pre[1:] != pre[:-1]]
    d[first] = post[first]
    esc = (w <= -128) | (w > 127)
    w8 = np.where(esc, -128, w).astype('i1')
    wesc = w[esc].astype('<i2')
    vb = varint(d)
    syn = (MAGIC_SYN + struct.pack('<IIIII', VERSION, n, e, len(vb), len(wesc))
           + offs.tobytes() + vb + w8.tobytes() + wesc.tobytes())
    with gzip.open(dst / 'sinapsis.bin.gz', 'wb', compresslevel=9) as f:
        f.write(syn)

    # ── neuronas.json: nombres y grupos de estímulo ─────────────────────────
    def idx_where(mask):
        return np.sort(new_of_old[np.flatnonzero(mask)]).tolist()

    sub = a['cell_sub_class'].fillna('').values
    cls = a['cell_class'].fillna('').values
    sup = a['super_class'].fillna('').values
    sid = a['side'].fillna('').values
    typ = a['cell_type'].fillna('').values
    groups = []

    def add(gid, label, desc, mask):
        ix = idx_where(mask)
        if ix:
            groups.append({'id': gid, 'label': label, 'desc': desc, 'idx': ix})

    # Los 21 receptores de azúcar del ejemplo de Shiu (20 siguen en la v783).
    shiu_sugar = [720575940624963786, 720575940630233916, 720575940637568838, 720575940638202345,
                  720575940617000768, 720575940630797113, 720575940632889389, 720575940621754367,
                  720575940621502051, 720575940640649691, 720575940639332736, 720575940616885538,
                  720575940639198653, 720575940620900446, 720575940617937543, 720575940632425919,
                  720575940633143833, 720575940612670570, 720575940628853239, 720575940629176663,
                  720575940611875570]
    add('azucar', 'Azúcar (receptores del ejemplo de Shiu)',
        'Las neuronas gustativas de azúcar de un lado que estimula el ejemplo del modelo de Shiu et al. (2024). En la mosca real disparan la extensión de la probóscide.',
        np.isin(root, shiu_sugar))
    add('azucar_todas', 'Azúcar (todas)', 'Todas las neuronas gustativas anotadas como «sugar» o «sugar/low_salt».',
        np.isin(sub, ['sugar', 'sugar/low_salt']))
    add('amargo', 'Amargo', 'Neuronas gustativas de sabor amargo: en la mosca real inhiben la alimentación.', sub == 'bitter')
    add('agua', 'Agua', 'Neuronas gustativas de agua.', sub == 'water')
    add('sal', 'Sal alta', 'Neuronas gustativas de sal alta y metales pesados.', sub == 'high_salt/heavy_metal')
    add('jo', 'Mecanosensoriales del órgano de Johnston', 'Sensores de la antena (JO-C y JO-E). En el modelo de Shiu su activación dispara circuitos de acicalado de antenas.',
        (cls == 'mechanosensory') & pd.Series(typ).str.match(r'JO-[CE]').values)
    add('olfato', 'Olfativas', 'Neuronas receptoras olfativas (todas).', cls == 'olfactory')
    add('visual_r16', 'Fotorreceptores R1–6', 'Fotorreceptores externos del ojo compuesto.', pd.Series(typ).isin(['R1-6']).values)
    add('descendentes', 'Descendentes', 'Neuronas que bajan del cerebro al cordón nervioso: las órdenes motoras.', sup == 'descending')

    # Neuronas con nombre propio que conviene vigilar (lectura de salida).
    landmarks = [
        {'root_id': '720575940660219265', 'label': 'MN9', 'desc': 'Motoneurona de la probóscide: la que mide Shiu et al. al estimular azúcar.'},
    ]
    for lm in landmarks:
        hit = np.flatnonzero(root == int(lm['root_id']))
        lm['idx'] = int(new_of_old[hit[0]]) if len(hit) else -1

    meta = {
        'version': VERSION, 'release': 783, 'n': int(n), 'e': int(e),
        'superClasses': sc_names, 'neurotransmitters': nt_names, 'sides': side_names, 'cellTypes': ct_names,
        'groups': groups, 'landmarks': landmarks,
        'fuentes': [
            'Dorkenwald et al. 2024, Nature 634:124 (FlyWire, conectoma 783)',
            'Schlegel et al. 2024, Nature 634:139 (anotaciones)',
            'Shiu et al. 2024, Nature 634:210 (modelo LIF y tabla de conexiones)',
        ],
    }
    (dst / 'neuronas.json').write_text(json.dumps(meta, ensure_ascii=False, separators=(',', ':')))

    for f in ('neuronas.bin.gz', 'sinapsis.bin.gz', 'neuronas.json'):
        print(f, round((dst / f).stat().st_size / 1e6, 2), 'MB')
    print('grupos:', ', '.join(f"{g['id']}={len(g['idx'])}" for g in groups))
    print(f'{e} conexiones, {int(esc.sum())} pesos con escape')


if __name__ == '__main__':
    main()
