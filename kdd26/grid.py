"""Experiment driver for the kdd26 TimeDistill project (Colab or local).

Every run is a subprocess of candidates/TimeDistill/run.py.
- Results are appended to <root>/results/results.jsonl, together with per-window MSE/MAE files.
- A finished run's tag goes into <root>/results/done.txt. If Colab drops, run the same cell again
  and it continues where it stopped.
- Teacher checkpoints are kept under <root>/checkpoints. Student checkpoints are deleted after
  testing, which saves Drive space.

Phases:
  repro : ETTh1/h2/m1/m2 x 96/192/336/720 x {iTransformer teacher, DMLP without KD, TimeDistill}, seed 2021
  main  : ETTh1, ETTm1 x {96: 10/25/50/100%, 336: 25/100%} x 5 seeds
          x {teacher, nokd, orig, fixed, shuffle, gate}
  kan   : ETTh1, ETTm1 x 96/336 x 3 seeds x KAN student {nokd, orig, gate}
          (the DMLP counterparts come from the main phase)

Example:
  python kdd26/grid.py --root /content/drive/MyDrive/kdd26 --phase repro --datasets ETTh1
  python kdd26/grid.py --root ... --phase main --dry_run     # list the runs only
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TD = os.path.join(REPO, 'candidates', 'TimeDistill')

DATA = {  # file, enc_in, teacher d_model/d_ff (= config.json), student alpha/beta (upstream iTransformer-student script)
    'ETTh1': dict(path='ETTh1.csv', enc=7, t_dm=256, alpha=2.0, beta=2.0),
    'ETTh2': dict(path='ETTh2.csv', enc=7, t_dm=128, alpha=1.0, beta=0.5),
    'ETTm1': dict(path='ETTm1.csv', enc=7, t_dm=128, alpha=1.0, beta=1.0),
    'ETTm2': dict(path='ETTm2.csv', enc=7, t_dm=128, alpha=1.0, beta=0.1),
}
SEEDS5 = [2021, 1, 2, 3, 4]
SFX = ''          # set per shard in main()
KAN_DMODEL = 56   # ~817k params vs DMLP(512) ~837k


def tag(ds, pl, model, kd, frac, seed):
    return f"_{ds}_{pl}_{model}_{kd}_f{frac:g}_s{seed}"


def spec(ds, pl, model, kd, frac, seed):
    return dict(ds=ds, pl=pl, model=model, kd=kd, frac=frac, seed=seed, tag=tag(ds, pl, model, kd, frac, seed))


def build(phase, datasets):
    runs = []
    if phase == 'repro':
        for ds in datasets or ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2']:
            for pl in [96, 192, 336, 720]:
                for model, kd in [('iTransformer', 'teacher'), ('DMLP', 'nokd'), ('DMLP', 'orig')]:
                    runs.append(spec(ds, pl, model, kd, 1.0, 2021))
    elif phase == 'main':
        cells = [(96, [1.0, 0.5, 0.25, 0.1]), (336, [1.0, 0.25])]
        for seed in SEEDS5:                       # seed-major order: a full first seed exists early
            for ds in datasets or ['ETTh1', 'ETTm1']:
                for pl, fracs in cells:
                    for frac in fracs:
                        runs.append(spec(ds, pl, 'iTransformer', 'teacher', frac, seed))
                        for kd in ['nokd', 'orig', 'gate', 'fixed', 'shuffle']:
                            runs.append(spec(ds, pl, 'DMLP', kd, frac, seed))
    elif phase == 'kan':
        for seed in SEEDS5[:3]:
            for ds in datasets or ['ETTh1', 'ETTm1']:
                for pl in [96, 336]:
                    runs.append(spec(ds, pl, 'iTransformer', 'teacher', 1.0, seed))
                    for kd in ['nokd', 'orig', 'gate']:
                        runs.append(spec(ds, pl, 'KANDMLP', kd, 1.0, seed))
    else:
        raise ValueError(phase)
    return runs


def teacher_ckpt(root, r):
    t = tag(r['ds'], r['pl'], 'iTransformer', 'teacher', r['frac'], r['seed'])
    hits = glob.glob(os.path.join(root, 'checkpoints', f'*{t}', 'checkpoint.pth'))
    return hits[0] if hits else None


def cmd(root, data_dir, r, epochs_student, epochs_teacher):
    d = DATA[r['ds']]
    a = [sys.executable, '-u', 'run.py',
         '--task_name', 'long_term_forecast', '--is_training', '1',
         '--root_path', data_dir, '--data_path', d['path'], '--data', r['ds'],
         '--model_id', f"{r['ds']}_720_{r['pl']}", '--features', 'M',
         '--seq_len', '720', '--label_len', '48', '--pred_len', str(r['pl']),
         '--enc_in', str(d['enc']), '--dec_in', str(d['enc']), '--c_out', str(d['enc']),
         '--e_layers', '2', '--des', 'Exp', '--itr', '1', '--num_workers', '2',
         '--seed', str(r['seed']), '--train_frac', str(r['frac']), '--ckpt_tag', r['tag'],
         '--checkpoints', os.path.join(root, 'checkpoints') + '/',
         '--results_file', os.path.join(root, 'results', f'results{SFX}.jsonl')]
    if r['kd'] == 'teacher':
        a += ['--model', 'iTransformer', '--d_model', str(d['t_dm']), '--d_ff', str(d['t_dm']),
              '--train_epochs', str(epochs_teacher)]
    else:
        dm = KAN_DMODEL if r['model'] == 'KANDMLP' else 512
        a += ['--model', r['model'], '--d_model', str(dm), '--factor', '3',
              '--learning_rate', '0.01', '--lradj', 'type1', '--norm', 'non-stationary',
              '--train_epochs', str(epochs_student)]
        if r['kd'] != 'nokd':
            tc = teacher_ckpt(root, r)
            if tc is None:
                raise RuntimeError('teacher missing for ' + r['tag'])
            a += ['--distillation', '--model_t', 'iTransformer', '--teacher_ckpt', tc,
                  '--alpha', str(d['alpha']), '--beta', str(d['beta']),
                  '--kd_mode', r['kd']]
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='output root, e.g. a Drive folder')
    ap.add_argument('--data_dir', default=None, help='folder with ETT csv files (default <root>/dataset/)')
    ap.add_argument('--phase', required=True, choices=['repro', 'main', 'kan'])
    ap.add_argument('--datasets', nargs='*', default=None)
    ap.add_argument('--max_hours', type=float, default=1e9, help='stop launching new runs after this')
    ap.add_argument('--epochs_student', type=int, default=100)
    ap.add_argument('--epochs_teacher', type=int, default=10)
    ap.add_argument('--keep_student_ckpt', action='store_true')
    ap.add_argument('--limit', type=int, default=0, help='run at most N runs (smoke tests)')
    ap.add_argument('--shard', default='0/1', help='k/n: run only cells with index %% n == k (parallel processes on one GPU)')
    ap.add_argument('--dry_run', action='store_true')
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    data_dir = os.path.abspath(args.data_dir or os.path.join(root, 'dataset')) + '/'
    for sub in ['results', 'checkpoints', 'logs']:
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    global SFX
    k, n = map(int, args.shard.split('/'))
    sfx = SFX = '' if n == 1 else f'_shard{k}'
    done_path = os.path.join(root, 'results', f'done{sfx}.txt')
    done = set()
    for fp in glob.glob(os.path.join(root, 'results', 'done*.txt')):   # union over shards
        done |= set(open(fp).read().split())

    runs = build(args.phase, args.datasets)
    if n > 1:
        # shard by cell (data, horizon, fraction, seed) so a teacher and its students stay together
        cells = []
        for r in runs:
            c = (r['ds'], r['pl'], r['frac'], r['seed'])
            if c not in cells:
                cells.append(c)
        runs = [r for r in runs if cells.index((r['ds'], r['pl'], r['frac'], r['seed'])) % n == k]
    todo = [r for r in runs if r['tag'] not in done]
    print(f"phase={args.phase}: {len(runs)} runs, {len(runs) - len(todo)} done, {len(todo)} to go")
    if args.limit:
        todo = todo[:args.limit]
    if args.dry_run:
        for r in todo:
            print(r['tag'])
        return

    t0 = time.time()
    for i, r in enumerate(todo, 1):
        if (time.time() - t0) / 3600 > args.max_hours:
            print('max_hours reached, stopping'); break
        if r['tag'] in done:
            continue
        if r['kd'] not in ('teacher', 'nokd') and teacher_ckpt(root, r) is None:
            # teacher of this cell not trained yet (e.g. kan phase) -> train it first
            tr = spec(r['ds'], r['pl'], 'iTransformer', 'teacher', r['frac'], r['seed'])
            todo.insert(i - 1, tr)
            r = tr
        log = os.path.join(root, 'logs', r['tag'].lstrip('_') + '.log')
        t1 = time.time()
        print(f"[{i}/{len(todo)}] {r['tag']} ...", end=' ', flush=True)
        with open(log, 'w') as f:
            p = subprocess.run(cmd(root, data_dir, r, args.epochs_student, args.epochs_teacher),
                               cwd=TD, stdout=f, stderr=subprocess.STDOUT)
        mins = (time.time() - t1) / 60
        if p.returncode != 0:
            print(f"FAILED ({mins:.1f} min) -> {log}")
            continue
        mse = [l for l in open(log) if l.startswith('mse:')]
        print(f"{mse[-1].strip() if mse else ''} ({mins:.1f} min)")
        with open(done_path, 'a') as f:
            f.write(r['tag'] + '\n')
        done.add(r['tag'])
        if r['kd'] != 'teacher' and not args.keep_student_ckpt:
            for d in glob.glob(os.path.join(root, 'checkpoints', f"*{r['tag']}")):
                shutil.rmtree(d, ignore_errors=True)


if __name__ == '__main__':
    main()
