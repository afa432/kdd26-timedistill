"""Summarize results.jsonl into markdown tables (reproduction, gate/data-scarcity, KAN).

  python kdd26/summarize.py --root /content/drive/MyDrive/kdd26 [--out summary.md]

Paper numbers (arXiv 2502.15016v3):
- iTransformer-teacher averages over 4 horizons: Table 21/23 (TimeDistill, teacher, plain MLP).
- Per-horizon iTransformer numbers: Table 17 (baseline columns).
- Per-horizon TimeDistill numbers exist only for the ModernTCN teacher (Table 17), so they are
  not comparable to our iTransformer-teacher runs.
"""
import argparse
import json
import math
import os
import sys
import re
from collections import defaultdict

EXT = re.compile(r'_s\d+_(a[\d.]+b|tf|fb)')

import numpy as np

PAPER_AVG = {  # (TimeDistill[iTransformer], iTransformer, MLP) avg MSE/MAE over 96..720
    'ETTh1': ((0.428, 0.445), (0.468, 0.476), (0.502, 0.489)),
    'ETTh2': ((0.345, 0.397), (0.398, 0.426), (0.393, 0.438)),
    'ETTm1': ((0.354, 0.390), (0.372, 0.402), (0.391, 0.413)),
    'ETTm2': ((0.252, 0.316), (0.276, 0.337), (0.300, 0.373)),
}
PAPER_TEACHER = {  # iTransformer per horizon, Table 17
    'ETTh1': {96: (0.392, 0.423), 192: (0.428, 0.448), 336: (0.461, 0.473), 720: (0.590, 0.562)},
    'ETTh2': {96: (0.303, 0.364), 192: (0.410, 0.423), 336: (0.440, 0.450), 720: (0.439, 0.469)},
    'ETTm1': {96: (0.319, 0.367), 192: (0.347, 0.388), 336: (0.387, 0.413), 720: (0.437, 0.439)},
    'ETTm2': {96: (0.180, 0.273), 192: (0.243, 0.316), 336: (0.299, 0.352), 720: (0.382, 0.405)},
}
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def kd_of(r):
    if r.get('kd_mode') == 'label_only':
        return 'label_only'
    if not r['distillation']:
        return 'teacher' if r['model'] == 'iTransformer' else 'nokd'
    return r['kd_mode']


def load(root):
    import glob
    rows = {}
    for fp in sorted(glob.glob(os.path.join(root, 'results', 'results*.jsonl'))):   # all shards
        with open(fp) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue   # truncated line after a disconnect
                if EXT.search(r['setting']):
                    continue   # extension runs with non-default config: see analyze_ext.py
                key = (r['data'], r['pred_len'], r['model'], kd_of(r), round(r['train_frac'], 4), r['seed'])
                rows[key] = r          # last one wins (re-runs)
    return rows


def f3(x):
    return '–' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.3f}'


def repro(rows):
    out = ['## 1. Reproduction (seed 2021, 100% data, input 720, teacher iTransformer)', '',
           '| Data | H | Teacher ours | Teacher paper | DMLP without KD | TimeDistill ours |',
           '|---|---|---|---|---|---|']
    for ds in PAPER_AVG:
        acc = defaultdict(list)
        for pl in [96, 192, 336, 720]:
            g = lambda m, kd: rows.get((ds, pl, m, kd, 1.0, 2021))
            t, n, s = g('iTransformer', 'teacher'), g('DMLP', 'nokd'), g('DMLP', 'orig')
            if not (t or n or s):
                continue
            pt = PAPER_TEACHER[ds][pl]
            cell = lambda r: f"{f3(r['mse'])} / {f3(r['mae'])}" if r else '–'
            out.append(f"| {ds} | {pl} | {cell(t)} | {pt[0]:.3f} / {pt[1]:.3f} | {cell(n)} | {cell(s)} |")
            for name, r in [('t', t), ('n', n), ('s', s)]:
                if r:
                    acc[name].append((r['mse'], r['mae']))
        if all(len(acc[k]) == 4 for k in 'tns'):
            m = {k: np.mean(acc[k], axis=0) for k in 'tns'}
            p = PAPER_AVG[ds]
            out.append(f"| **{ds}** | **Avg** | {m['t'][0]:.3f} / {m['t'][1]:.3f} | {p[1][0]:.3f} / {p[1][1]:.3f} | "
                       f"{m['n'][0]:.3f} / {m['n'][1]:.3f} (paper MLP {p[2][0]:.3f} / {p[2][1]:.3f}) | "
                       f"{m['s'][0]:.3f} / {m['s'][1]:.3f} (paper {p[0][0]:.3f} / {p[0][1]:.3f}) |")
    return out


def paired(a, b):
    """mean diff (a-b) and 95% t-CI over seeds present in both."""
    seeds = sorted(set(a) & set(b))
    if len(seeds) < 2:
        return None
    d = np.array([a[s] - b[s] for s in seeds])
    h = T975.get(len(d) - 1, 1.96) * d.std(ddof=1) / math.sqrt(len(d))
    return d.mean(), d.mean() - h, d.mean() + h, len(d)


def main_table(rows, model='DMLP', methods=('nokd', 'orig', 'fixed', 'shuffle', 'gate'), title='## 2. Gate + data scarcity (MSE, mean ± sd over seeds)'):
    cells = sorted({(k[0], k[1], k[4]) for k in rows if k[2] == model and k[3] in methods},
                   key=lambda c: (c[0], c[1], -c[2]))
    out = [title, '', '| Data | H | Data % | n | Teacher | ' + ' | '.join(methods) + ' | gate−fixed [95% CI] | gate−orig [95% CI] |',
           '|' + '---|' * (6 + len(methods)) + '---|']
    for ds, pl, fr in cells:
        by = {m: {k[5]: r['mse'] for k, r in rows.items() if k[:5] == (ds, pl, model, m, fr)} for m in methods}
        by['teacher'] = {k[5]: r['mse'] for k, r in rows.items() if k[:5] == (ds, pl, 'iTransformer', 'teacher', fr)}
        ms = lambda d: f"{np.mean(list(d.values())):.4f} ± {np.std(list(d.values()), ddof=1) if len(d) > 1 else 0:.4f}" if d else '–'
        n = max(len(v) for v in by.values())
        ci = lambda p: f"{p[0]:+.4f} [{p[1]:+.4f}, {p[2]:+.4f}]" if p else '–'
        out.append(f"| {ds} | {pl} | {fr * 100:g} | {n} | {ms(by['teacher'])} | " + ' | '.join(ms(by[m]) for m in methods) +
                   f" | {ci(paired(by.get('gate', {}), by.get('fixed', {})))} | {ci(paired(by.get('gate', {}), by.get('orig', {})))} |")
    return out


def kan_table(rows):
    out = ['## 3. KAN vs MLP student (100% data, MSE mean ± sd)', '', '| Data | H | Student | without KD | TimeDistill | gate | KD gain (nokd−orig) |', '|---|---|---|---|---|---|---|']
    for ds in ['ETTh1', 'ETTm1']:
        for pl in [96, 336]:
            for model in ['DMLP', 'KANDMLP']:
                by = {m: {k[5]: r['mse'] for k, r in rows.items() if k[:5] == (ds, pl, model, m, 1.0) and k[5] in (2021, 1, 2)}
                      for m in ['nokd', 'orig', 'gate']}
                if not any(by.values()):
                    continue
                ms = lambda d: f"{np.mean(list(d.values())):.4f} ± {np.std(list(d.values()), ddof=1) if len(d) > 1 else 0:.4f}" if d else '–'
                p = paired(by['nokd'], by['orig'])
                g = f"{p[0]:+.4f} [{p[1]:+.4f}, {p[2]:+.4f}]" if p else '–'
                out.append(f"| {ds} | {pl} | {model} | {ms(by['nokd'])} | {ms(by['orig'])} | {ms(by['gate'])} | {g} |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    rows = load(a.root)
    md = [f'# kdd26 TimeDistill results ({len(rows)} runs)', ''] + repro(rows) + [''] + main_table(rows) + [''] + kan_table(rows)
    text = '\n'.join(md)
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
    print(text)
    out = a.out or os.path.join(a.root, 'results', 'summary.md')
    open(out, 'w', encoding='utf-8').write(text)
    print('\nwritten', out)


if __name__ == '__main__':
    main()
