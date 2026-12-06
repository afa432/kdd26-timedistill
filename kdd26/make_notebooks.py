"""Generate the Run-all Colab notebooks of the 7 Dec 2026 plan into kdd26/notebooks/.

    python kdd26/make_notebooks.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'notebooks')
REPO_URL = 'https://github.com/afa432/kdd26-timedistill'


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n').splitlines(True)}


def code(text):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
            'source': text.strip('\n').splitlines(True)}


SETUP = [
    code('''
# 0) GPU check: Runtime → Change runtime type → T4 or L4 GPU
import subprocess
gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                     capture_output=True, text=True).stdout.strip()
print(gpu or 'NO GPU')
assert gpu, 'No GPU: Runtime → Change runtime type → GPU (T4 or L4), then Run all again.'
'''),
    code('''
# 1) Drive (asks for permission once)
from google.colab import drive
drive.mount('/content/drive')
ROOT = '/content/drive/MyDrive/kdd26_timedistill'
import os
assert os.path.isdir(f'{ROOT}/checkpoints'), 'Drive folder kdd26_timedistill/checkpoints not found: wrong Google account?'
print(ROOT)
'''),
    code(f'''
# 2) Code: clone the first time, pull afterwards
%cd /content
!test -d kdd26-timedistill || git clone -q {REPO_URL}.git
%cd /content/kdd26-timedistill
!git pull -q && git log --oneline -1
!pip -q install sktime reformer_pytorch einops
'''),
    code('''
# 3) Datasets (already on Drive from the earlier runs; downloaded only if missing)
D = f'{ROOT}/dataset'; os.makedirs(D, exist_ok=True)
for n in ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2']:
    p = f'{D}/{n}.csv'
    if not os.path.exists(p):
        subprocess.run(['wget', '-q', '-O', p, f'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{n}.csv'], check=True)
print(sorted(os.listdir(D)))
'''),
    code('''
# 4) Helper: run one phase as 3 parallel processes on the GPU and wait until all finish.
#    Resumable: if Colab drops, just Run all again; finished runs are skipped (results/done*.txt).
import time, glob
def run_phase(phase, n=3):
    os.makedirs(f'{ROOT}/logs', exist_ok=True)
    logs = [f'{ROOT}/logs/_{phase}_shard{k}.out' for k in range(n)]
    procs = [subprocess.Popen(f'python -u kdd26/grid.py --root {ROOT} --phase {phase} --shard {k}/{n} > {logs[k]} 2>&1',
                              shell=True) for k in range(n)]
    t0 = time.time()
    while any(p.poll() is None for p in procs):
        time.sleep(180)
        print(f'--- {phase}: {(time.time() - t0) / 60:.0f} min')
        for lg in logs:
            lines = open(lg).read().strip().splitlines() if os.path.exists(lg) else []
            print('  ', os.path.basename(lg), '|', lines[-1] if lines else '(starting)')
    bad = sum(p.returncode != 0 for p in procs)
    for lg in logs:
        txt = open(lg).read()
        print(f'===== {os.path.basename(lg)}\\n{txt}')
        bad += txt.count('FAILED') + txt.count('NO RESULT') + txt.count('SKIPPED') + txt.count('Traceback')
    print(f'{phase} finished in {(time.time() - t0) / 60:.0f} min; problems: {bad}')
    if bad:
        print('Some runs failed: Run all again once (it retries only the missing runs). '
              'If they fail again, send Claude the log lines above.')
    return bad
'''),
]


def show(phase):
    return code(f'''
# Results table (also saved on Drive: results/summary_{phase}.md)
from IPython.display import Markdown, display
r = subprocess.run(['python', 'kdd26/analyze_ext.py', '--root', ROOT, '--phase', '{phase}'], capture_output=True, text=True)
if r.returncode == 0:
    display(Markdown(open(f'{{ROOT}}/results/summary_{phase}.md', encoding='utf-8').read()))
else:
    print(r.stdout[-3000:], r.stderr[-3000:])
''')


NOTEBOOKS = {
    'N1_teacher_attribution': dict(
        title='N1 · Teacher attribution: is the KD gain teacher knowledge or just an extra loss?',
        body='''
**What it runs:** 32 DMLP runs, H96, ETTh1 + ETTm1.
- 25% data × 5 seeds and 100% data × 3 seeds.
- Two controls:
  - `label_only`: TimeDistill's spectral and multiscale losses, with the true label as the target and **no teacher**.
  - `perm_teacher`: full TimeDistill, but the teacher's forecast and features come from a different, non-overlapping window.
- The existing `nokd` and `orig` runs are reused. All teachers already exist, so none are trained.

**Time:** about 2–4 h on a T4 with 3 parallel processes.

**Decision:**
- If at 25% data the real teacher (`orig`) beats both controls by ≥1% with a CI above 0 on both datasets, the gain is not only regularization.
- Otherwise we report how much of the gain the controls reproduce.

Runtime → Change runtime type → **GPU (T4 or L4)**, then **Runtime → Run all**. If Colab drops, Run all again; it continues where it stopped.
''',
        run="run_phase('attr')", phase='attr'),
    'N2_kan_fairness': dict(
        title='N2 · KAN fairness: does KD still hurt KAN after tuning its loss weights?',
        body='''
**What it runs:** KAN student, H96, 100% data, ETTh1 + ETTm1.
1. Tuning: 4 KD weight settings × 3 seeds = 24 runs.
   - The settings are (α,β) = upstream, upstream/4, (α,0) and (0,β).
   - The winner is picked by **validation** MSE, not test.
2. Held-out check on seeds 3 and 4: `nokd`, upstream KD and the selected KD (8–12 runs).

**Time:** about 1.5–3 h.

**Decision:**
- If the selected weights remove the ETTh1 penalty, the "KD hurts KAN" claim becomes "KD needs retuning for KAN".
- Otherwise the claim stands.

Run **before N3**, because N3 uses the selected weights.
''',
        run="if run_phase('kanfair_tune') == 0:\n    run_phase('kanfair_test')", phase='kanfair'),
    'N3_kan_scarcity': dict(
        title='N3 · KAN under data scarcity: does KD help KAN when data is scarce?',
        body='''
**What it runs:** KAN student, H96, **25% data**, ETTh1 + ETTm1, 5 seeds.
- Modes: `nokd`, upstream KD, and N2's selected KD (20–30 runs).
- The DMLP counterparts already exist.

**Time:** about 1–2 h.

**Needs N2 to be finished.**

**Decision:** whether the DMLP-vs-KAN difference in KD gain (the interaction) changes when data is scarce.
''',
        run="run_phase('kanscarce')", phase='kanscarce'),
    'N4_matched_budget': dict(
        title='N4 · Matched training budget: is the KD gain just longer training?',
        body='''
**What it runs:** ETTh1, DMLP, H96, 25% data, 3 seeds × {`nokd`, `orig`}, 6 runs.
- Each run trains **exactly 20 epochs** with no early-stopping break.
- The best validation checkpoint is kept.

**Time:** about 0.5–1.5 h.

**Why:** in the main phase, KD runs trained for more epochs than the no-KD runs. This checks whether the gain survives equal budgets.

N4 does not depend on N1–N3. You can run it in a separate tab at the same time.
''',
        run="run_phase('budget')", phase='budget'),
    'N5_teacher_ladder': dict(
        title='N5 · Teacher-quality ladder: weaker teacher, same student',
        body='''
**What it runs:** DMLP and KAN students trained on 100% data, distilled from teachers trained on **10/25/50%** of the data.
- H96, ETTh1 + ETTm1, 3 seeds, 36 runs.
- The teachers already exist from the main phase.

**Time:** about 2–3 h.

**Why:** this changes teacher quality while the student stays fixed. It tests whether the KD gain tracks the teacher-student gap; with KAN, the teacher is often worse than the student.

N5 does not depend on N1–N4. You can run it in parallel.
''',
        run="run_phase('ladder')", phase='ladder'),
}


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, nb in NOTEBOOKS.items():
        cells = [md(f"# {nb['title']}\n\n{nb['body']}")] + SETUP + [
            md('## Run (blocks until finished; progress is printed every 3 minutes)'),
            code(f"# 5) Experiments\n{nb['run']}"),
            md('## Results'),
            show(nb['phase'])]
        doc = {'cells': cells, 'metadata': {
            'accelerator': 'GPU', 'colab': {'provenance': [], 'gpuType': 'T4'},
            'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
            'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 0}
        p = os.path.join(OUT, name + '.ipynb')
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(doc, f, indent=1, ensure_ascii=False)
        print('wrote', p, f'colab: https://colab.research.google.com/github/afa432/kdd26-timedistill/blob/main/kdd26/notebooks/{name}.ipynb')


if __name__ == '__main__':
    main()
