"""Tables for the extension phases (7 Dec 2026 plan): attr, kanfair, kanscarce, budget, ladder.

  python kdd26/analyze_ext.py --root /content/drive/MyDrive/kdd26_timedistill [--phase attr]

All comparisons are paired by seed (same split, same teacher checkpoint per seed). CI = paired t 95%.
Primary metric MSE; MAE is shown alongside. Writes <root>/results/summary_ext.md.
"""
import argparse
import glob
import json
import math
import os
import re
import statistics as st
import sys

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
UP = {'ETTh1': (2.0, 2.0), 'ETTm1': (1.0, 1.0)}
S3, S5 = [2021, 1, 2], [2021, 1, 2, 3, 4]


def load(root):
    rows = {}
    for fp in sorted(glob.glob(os.path.join(root, 'results', 'results*.jsonl'))):
        for line in open(fp):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue   # truncated line after a disconnect
            s = r['setting']
            if r.get('kd_mode') == 'label_only':
                kd = 'label_only'
            elif not r['distillation']:
                kd = 'teacher' if r['model'] == 'iTransformer' else 'nokd'
            else:
                kd = r['kd_mode']
            m = re.search(r'_f([\d.]+)_s\d+_tf([\d.]+)', s)
            tf = float(m.group(2)) if m else float(r['train_frac'])
            fb = int(r.get('fixed_budget_epochs') or (re.search(r'_fb(\d+)', s).group(1) if '_fb' in s else 0))
            ab = (float(r['alpha']), float(r['beta'])) if r['distillation'] else None
            explicit_ab = bool(re.search(r'_s\d+_a[\d.]+b', s))
            r.update(kd=kd, tf=tf, fb=fb, ab=ab, explicit_ab=explicit_ab)
            rows[s] = r                     # last write wins for an identical setting
    return list(rows.values())


def pick(rows, ds, model, kd, frac, ab=None, tf=None, fb=0, explicit=None, pl=96):
    """-> {seed: (mse, mae, row)} for one configuration."""
    out = {}
    for r in rows:
        if (r['data'], r['pred_len'], r['model'], r['kd']) != (ds, pl, model, kd):
            continue
        if abs(r['train_frac'] - frac) > 1e-9 or r['fb'] != fb:
            continue
        if abs(r['tf'] - (frac if tf is None else tf)) > 1e-9:
            continue
        if ab is not None and (r['ab'] is None or any(abs(x - y) > 1e-9 for x, y in zip(r['ab'], ab))):
            continue
        if explicit is not None and r['explicit_ab'] != explicit:
            continue
        out[r['seed']] = (r['mse'], r['mae'], r)
    return out


def ms(d, k=0):
    v = [x[k] for x in d.values()]
    if not v:
        return '–'
    return f"{st.mean(v):.4f} ± {st.stdev(v):.4f}" if len(v) > 1 else f"{v[0]:.4f}"


def paired(a, b, k=0):
    """mean(a - b) over common seeds with 95% CI. Positive = a has the higher error."""
    s = sorted(set(a) & set(b))
    if not s:
        return None
    d = [a[q][k] - b[q][k] for q in s]
    m = st.mean(d)
    if len(d) < 2:
        return (m, None, None, len(d))
    h = T975.get(len(d) - 1, 2.0) * st.stdev(d) / math.sqrt(len(d))
    return (m, m - h, m + h, len(d))


def fmt(p):
    if p is None:
        return '–'
    if p[1] is None:
        return f"{p[0]:+.4f} (n={p[3]})"
    return f"{p[0]:+.4f} [{p[1]:+.4f}, {p[2]:+.4f}] (n={p[3]})"


def rel(p, base):
    if p is None or not base:
        return ''
    b = st.mean(x[0] for x in base.values())
    return f" ({100 * p[0] / b:+.1f}%)"


# ---------------------------------------------------------------- notebook 1
def attr(rows):
    out = ['## N1. Teacher attribution (DMLP, H96)', '',
           'label_only = TimeDistill output losses with the label as target (no teacher). '
           'perm_teacher = full TimeDistill, but the teacher sees a non-overlapping donor window. '
           'Differences are control − orig: **positive means orig (real teacher) is better.**', '',
           '| Data | Data % | nokd | orig | label_only | perm_teacher | label_only − orig | perm_teacher − orig | share of KD gain reproduced by label_only |',
           '|---|---|---|---|---|---|---|---|---|']
    verdict, per_seed = [], []
    for frac in (0.25, 1.0):
        for ds in ('ETTh1', 'ETTm1'):
            n, o = pick(rows, ds, 'DMLP', 'nokd', frac), pick(rows, ds, 'DMLP', 'orig', frac)
            lo, pt = pick(rows, ds, 'DMLP', 'label_only', frac), pick(rows, ds, 'DMLP', 'perm_teacher', frac)
            if not (lo or pt):
                continue
            d1, d2 = paired(lo, o), paired(pt, o)
            common = set(n) & set(o) & set(lo)
            sub = lambda d: {q: d[q] for q in common}
            g, gl = paired(sub(n), sub(o)), paired(sub(n), sub(lo))
            share = f"{100 * gl[0] / g[0]:.0f}% (n={g[3]})" if g and gl and g[0] else '–'
            out.append(f"| {ds} | {int(frac * 100)} | {ms(n)} | {ms(o)} | {ms(lo)} | {ms(pt)} | "
                       f"{fmt(d1)}{rel(d1, lo)} | {fmt(d2)}{rel(d2, pt)} | {share} |")
            per_seed.append(f"{ds} {int(frac * 100)}%: " + ', '.join(
                f"s{q}: lo−o {lo[q][0] - o[q][0]:+.4f} / pt−o {pt[q][0] - o[q][0]:+.4f}"
                for q in sorted(set(lo) & set(pt) & set(o))))
            if frac == 0.25 and d1 and d2:
                ok = all(p[3] == 5 and p[1] is not None and p[1] > 0 and
                         p[0] / st.mean(x[0] for x in c.values()) >= 0.01 for p, c in ((d1, lo), (d2, pt)))
                verdict.append((ds, ok, min(d1[3], d2[3])))
    out += ['', 'MAE (same layout):', '', '| Data | Data % | label_only − orig | perm_teacher − orig |', '|---|---|---|---|']
    for frac in (0.25, 1.0):
        for ds in ('ETTh1', 'ETTm1'):
            o = pick(rows, ds, 'DMLP', 'orig', frac)
            lo, pt = pick(rows, ds, 'DMLP', 'label_only', frac), pick(rows, ds, 'DMLP', 'perm_teacher', frac)
            if lo or pt:
                out.append(f"| {ds} | {int(frac * 100)} | {fmt(paired(lo, o, 1))} | {fmt(paired(pt, o, 1))} |")
    out += ['', 'Per seed (MSE, control − orig):', ''] + [f'- {x}' for x in per_seed]
    if len(verdict) == 2 and any(n < 5 for *_, n in verdict):
        out += ['', '**Decision pending:** not all 5 paired seeds at 25% are finished yet.']
    elif len(verdict) == 2:
        if all(v for _, v, _ in verdict):
            out += ['', '**Decision:** at 25% data the real, aligned teacher beats both controls by ≥1% with CIs above 0 '
                        'on both datasets → the KD gain is not only regularization; keep the "teacher alignment matters" claim.']
        else:
            out += ['', '**Decision:** the ≥1% / CI>0 rule fails on ' + ', '.join(d for d, v, _ in verdict if not v) +
                    ' → attribution unresolved there; report how much of the gain label_only / perm_teacher reproduce.']
    return out


# ---------------------------------------------------------------- notebook 2
def kanfair(rows):
    out = ['## N2. KAN fairness: KD loss weights for the KAN student (H96, 100%)', '',
           'Tuning on seeds 2021/1/2, selection by mean best-validation MSE (test MSE shown only for information).', '',
           '| Data | alpha, beta | mean val MSE | test MSE | n |', '|---|---|---|---|---|']
    sel, held = {}, []
    for ds, (a, b) in UP.items():
        best, complete = None, 0
        for ab in [(a, b), (a / 4, b / 4), (a, 0.0), (0.0, b)]:
            d = {s: v for s, v in pick(rows, ds, 'KANDMLP', 'orig', 1.0, ab=ab, explicit=True).items() if s in S3}
            if not d:
                continue
            d = {s: v for s, v in d.items() if v[2]['fb'] == 0 and abs(v[2]['tf'] - 1.0) < 1e-9}
            vv = [v[2].get('best_vali') for v in d.values()
                  if v[2].get('best_vali') is not None and math.isfinite(v[2]['best_vali'])]
            mv = st.mean(vv) if vv else float('nan')
            out.append(f"| {ds} | {ab[0]:g}, {ab[1]:g} | {mv:.5f} | {ms(d)} | {len(d)} |")
            complete += len(vv) == 3
            if len(vv) == 3 and (best is None or mv < best[1]):
                best = (ab, mv)
        if best and complete == 4:
            sel[ds] = best[0]
        else:
            out.append(f"| {ds} | (selection pending: {complete}/4 settings complete) | | | |")
    out += ['', 'Selected: ' + ', '.join(f"{ds} → alpha {ab[0]:g}, beta {ab[1]:g}" for ds, ab in sel.items()), '',
            'Held-out seeds 3/4 plus all seeds where available (positive = first arm worse):', '',
            '| Data | seeds | KAN nokd | KAN orig (upstream) | KAN orig (selected) | upstream − nokd | selected − nokd |',
            '|---|---|---|---|---|---|---|']
    for ds in UP:
        for seeds in ([3, 4], S5):
            n = {s: v for s, v in pick(rows, ds, 'KANDMLP', 'nokd', 1.0).items() if s in seeds}
            u = {s: v for s, v in pick(rows, ds, 'KANDMLP', 'orig', 1.0, explicit=False).items() if s in seeds}
            if ds in sel and tuple(sel[ds]) != UP[ds]:
                se = {s: v for s, v in pick(rows, ds, 'KANDMLP', 'orig', 1.0, ab=sel[ds], explicit=True).items() if s in seeds}
            else:
                se = u
            out.append(f"| {ds} | {'3,4' if seeds == [3, 4] else 'all'} | {ms(n)} | {ms(u)} | {ms(se)} | "
                       f"{fmt(paired(u, n))} | {fmt(paired(se, n))} |")
            if seeds == [3, 4]:
                held.append(f"{ds}: " + ', '.join(f"s{q}: upstream−nokd {u[q][0] - n[q][0]:+.4f}, selected−nokd "
                                                  f"{se[q][0] - n[q][0]:+.4f}" for q in sorted(set(n) & set(u) & set(se))))
    out += ['', 'Held-out seeds individually:', ''] + [f'- {x}' for x in held]
    return out, sel


# ---------------------------------------------------------------- notebook 3
def kanscarce(rows, sel):
    out = ['## N3. KAN under data scarcity (H96, 25%) vs DMLP', '',
           'KD gain = nokd − orig (positive = KD helps). Interaction = DMLP gain − KAN gain on common seeds.', '',
           '| Data | Data % | DMLP gain | KAN gain (upstream) | KAN gain (selected) | interaction (upstream) |',
           '|---|---|---|---|---|---|']
    for frac in (0.25, 1.0):
        for ds in UP:
            dn, do = pick(rows, ds, 'DMLP', 'nokd', frac), pick(rows, ds, 'DMLP', 'orig', frac)
            kn, ko = pick(rows, ds, 'KANDMLP', 'nokd', frac), pick(rows, ds, 'KANDMLP', 'orig', frac, explicit=False)
            ks = pick(rows, ds, 'KANDMLP', 'orig', frac, ab=sel.get(ds), explicit=True) if ds in sel and tuple(sel[ds]) != UP[ds] else ko
            if not kn:
                continue
            s = sorted(set(dn) & set(do) & set(kn) & set(ko))
            inter = None
            if len(s) >= 2:
                d = [(dn[q][0] - do[q][0]) - (kn[q][0] - ko[q][0]) for q in s]
                h = T975[len(d) - 1] * st.stdev(d) / math.sqrt(len(d))
                inter = (st.mean(d), st.mean(d) - h, st.mean(d) + h, len(d))
            out.append(f"| {ds} | {int(frac * 100)} | {fmt(paired(dn, do))} | {fmt(paired(kn, ko))} | "
                       f"{fmt(paired(kn, ks))} | {fmt(inter)} |")
    out += ['', 'Means:', '', '| Data | Data % | teacher | DMLP nokd | DMLP orig | KAN nokd | KAN orig |', '|---|---|---|---|---|---|---|']
    for frac in (0.25, 1.0):
        for ds in UP:
            if not pick(rows, ds, 'KANDMLP', 'nokd', frac):
                continue
            t = pick(rows, ds, 'iTransformer', 'teacher', frac)
            out.append(f"| {ds} | {int(frac * 100)} | {ms(t)} | {ms(pick(rows, ds, 'DMLP', 'nokd', frac))} | "
                       f"{ms(pick(rows, ds, 'DMLP', 'orig', frac))} | {ms(pick(rows, ds, 'KANDMLP', 'nokd', frac))} | "
                       f"{ms(pick(rows, ds, 'KANDMLP', 'orig', frac, explicit=False))} |")
    return out


# ---------------------------------------------------------------- notebook 4
def budget(rows):
    out = ['## N4. Matched updates (ETTh1, DMLP, H96, 25%, 20 epochs, no early-stop break)', '',
           '| arm | nokd | orig | nokd − orig | epochs: best (fixed budget) or run (early stopping), nokd · orig |', '|---|---|---|---|---|']
    for fb, name in ((0, 'early stopping (main phase)'), (20, 'fixed 20 epochs')):
        n = pick(rows, 'ETTh1', 'DMLP', 'nokd', 0.25, fb=fb)
        o = pick(rows, 'ETTh1', 'DMLP', 'orig', 0.25, fb=fb)
        if fb:
            n = {s: v for s, v in n.items() if s in S3}
        else:
            n = {s: v for s, v in n.items() if s in S3}
            o = {s: v for s, v in o.items() if s in S3}
        be = lambda d: '/'.join(str(v[2].get('best_epoch') if fb else v[2].get('epochs_run')) for _, v in sorted(d.items()))
        out.append(f"| {name} | {ms(n)} | {ms(o)} | {fmt(paired(n, o))} | {be(n)} · {be(o)} |")
    return out


# ---------------------------------------------------------------- notebook 5
def ladder(rows):
    out = ['## N5. Teacher-quality ladder (students on 100% data, teacher trained on x% data, H96, seeds 2021/1/2)', '',
           'gain = student nokd − student orig (positive = KD helps).', '',
           '| Data | Student | teacher data % | teacher MSE | student orig | gain vs nokd |', '|---|---|---|---|---|---|']
    for ds in UP:
        for model in ('DMLP', 'KANDMLP'):
            n = {s: v for s, v in pick(rows, ds, model, 'nokd', 1.0).items() if s in S3}
            for tf in (0.1, 0.25, 0.5, 1.0):
                t = {s: v for s, v in pick(rows, ds, 'iTransformer', 'teacher', tf).items() if s in S3}
                o = {s: v for s, v in pick(rows, ds, model, 'orig', 1.0, tf=tf, explicit=False).items() if s in S3}
                if not o:
                    continue
                out.append(f"| {ds} | {model} | {int(tf * 100)} | {ms(t)} | {ms(o)} | {fmt(paired(n, o))} |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--phase', default='all', choices=['all', 'attr', 'kanfair', 'kanscarce', 'budget', 'ladder'])
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
    rows = load(a.root)
    md = [f'# kdd26 extension results ({len(rows)} runs in total)', '']
    kf, sel = kanfair(rows)
    parts = {'attr': attr(rows), 'kanfair': kf, 'kanscarce': kanscarce(rows, sel), 'budget': budget(rows),
             'ladder': ladder(rows)}
    for k, v in parts.items():
        if a.phase in ('all', k):
            md += v + ['']
    text = '\n'.join(md)
    print(text)
    out = os.path.join(a.root, 'results', 'summary_ext.md' if a.phase == 'all' else f'summary_{a.phase}.md')
    open(out, 'w', encoding='utf-8').write(text)
    print('\nwritten', out)


if __name__ == '__main__':
    main()
