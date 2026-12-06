"""Write J1_kaggle.ipynb: resumable J1 runner for Kaggle (GPU T4 x2, Internet on, 'Save & Run All').
Inputs: dataset j1-beam-data (data + original code) and, if attached, the small code dataset j1-code
(j1_code_vN/code, newest N wins), plus the output of the previous version (j1_out) to resume.
Usage: python3 kaggle/make_nb.py ~/Desktop/J1_kaggle.ipynb"""
import json
import sys
BUDGET = sys.argv[2] if len(sys.argv) > 2 else '11.0'   # hours; lower it when the weekly GPU quota is short

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md("""# J1 experiments on Kaggle (private)
Settings: **Accelerator = GPU T4 x2**, **Internet = On**. Inputs: the private datasets `j1-beam-data` and `j1-code`,
and (to resume) the **output of the previous version of this notebook**. Run with **Save Version -> Save & Run All
(Commit)**; you can close the browser. Each run stops cleanly before the 12-hour limit; the next run continues where
this one stopped (finished steps are skipped). Do not edit the code below.""")

code(r'''import os, glob, shutil, subprocess, sys, time, json
T0 = time.time()
BUDGET_H = ''' + BUDGET + r'''                                   # stop launching work after this (Kaggle limit is 12 h)
WORK = '/kaggle/working'
OUT = f'{WORK}/j1_out'                            # everything saved as the version output
os.makedirs(OUT, exist_ok=True)

# data (read-only) from j1-beam-data
roots = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/processed_multi', recursive=True)]
assert roots, 'dataset with processed_multi/ not found: add the private dataset j1-beam-data as input'
DATA_ROOT = roots[0]
# code: the newest j1-code version if attached, otherwise the copy inside j1-beam-data
def _ver(p):
    v = os.path.basename(os.path.dirname(p)).replace('j1_code_v', '')
    return int(v) if v.isdigit() else 0
newer = sorted(glob.glob('/kaggle/input/**/j1_code_v*/code', recursive=True), key=_ver)
CODE_SRC = newer[-1] if newer else glob.glob('/kaggle/input/**/j1/code', recursive=True)[0]
print('data root:', DATA_ROOT, '| code:', CODE_SRC)

# writable copy of the code
CODE = f'{WORK}/code'
if os.path.exists(CODE): shutil.rmtree(CODE)
shutil.copytree(CODE_SRC, CODE, ignore=shutil.ignore_patterns('checkpoints'))

# resume: copy the output (checkpoints, results, logs) of previous runs attached as input, oldest first
for src in sorted(glob.glob('/kaggle/input/**/j1_out/checkpoints', recursive=True), key=os.path.getmtime):
    src = os.path.dirname(src)
    shutil.copytree(src, OUT, dirs_exist_ok=True)
    print('resumed from', src)
# the six checkpoints shipped in j1-beam-data go into the saved output once
DS_CODE = glob.glob('/kaggle/input/**/j1/code', recursive=True)
for f in (glob.glob(f'{DS_CODE[0]}/checkpoints/**/*.pt', recursive=True) if DS_CODE else []):
    dst = f.replace(DS_CODE[0], OUT)
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copy(f, dst)
# every writable folder of the code points into the saved output
for d in ('results', 'checkpoints', 'logs', 'figures', 'supp'):
    os.makedirs(f'{OUT}/{d}', exist_ok=True)
    tgt = f'{CODE}/{d}'
    if os.path.islink(tgt): os.remove(tgt)
    elif os.path.exists(tgt): shutil.rmtree(tgt)
    os.symlink(f'{OUT}/{d}', tgt)
os.environ['J1_DATA_ROOT'] = DATA_ROOT
os.environ['J1_OUT_ROOT'] = CODE
n_ck = len(glob.glob(f'{OUT}/checkpoints/**/*.pt', recursive=True))
print(f'ready in {round(time.time() - T0)} s; {n_ck} trained models available')''')

code(r'''%cd /kaggle/working/code
# pymoo from the wheels shipped in j1-code (no internet needed); online install only as a fallback
WH = f'{CODE}/wheels'
if os.path.isdir(WH):
    !pip install -q --no-index --no-deps --find-links {WH} {WH}/*.whl 2>&1 | tail -3
try:
    import pymoo
except ImportError:
    !pip install -q "pymoo>=0.6.2" 2>&1 | tail -2
try:
    import pymoo; print('pymoo', pymoo.__version__)
    from pymoo.algorithms.moo.nsga2 import NSGA2; from pymoo.optimize import minimize   # import check
except ImportError as e:
    raise SystemExit(f'STOP: pymoo could not be installed ({e}). Attach the newest j1-code dataset (with wheels/).')
import torch
print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')
assert torch.cuda.is_available(), 'STOP: no GPU. Set Accelerator = GPU in the notebook settings.'
!python tests/test_core.py && python tests/test_j1.py && python tests/test_reporting.py''')

code(r'''# work queue (same order as scripts/run_parallel.sh); 2 jobs at a time, one GPU each
SEEDS = [0, 1, 2]
def units(seed):
    u = [f'--stages within --sites {s} --seeds {seed}' for s in (31, 32, 33, 34)]
    u += [f'--stages restricted --seeds {seed}'] + [f'--stages loso --sites {s} --seeds {seed}' for s in (31, 32, 33, 34)]
    if seed == 0:
        u = ['--stages within --sites 31 --folds 0 --seeds 0'] + u     # pilot first
        u += [f'--stages algos fidelity robustness ablations --sites {s} --seeds 0' for s in (31, 32, 33, 34)]
        u += ['--stages theory literature --seeds 0']
    return u
QUEUE = [u for s in SEEDS for u in units(s)] + [f'--stages switch --seeds {s}' for s in SEEDS]   # switchF extension (2026-12-02)
done_path = f'{OUT}/DONE_STEPS_v2.json'          # v2: run 1 marked failed steps as done (pymoo was missing)
DONE = json.load(open(done_path)) if os.path.exists(done_path) else {}
todo = [u for u in QUEUE if DONE.get(u) != 'ok']
print(f'{len(QUEUE) - len(todo)} of {len(QUEUE)} steps already done; {len(todo)} to go')''')

code(r'''import threading, queue as Q
lock = threading.Lock()
import torch
NGPU = max(1, torch.cuda.device_count())
print('GPUs:', NGPU, '-> each parallel job uses its own GPU' if NGPU > 1 else '-> both jobs share one GPU')
q = Q.Queue()
for u in todo: q.put(u)
def left_s(): return BUDGET_H * 3600 - (time.time() - T0)
def worker(k):
    while not q.empty():
        if left_s() < 900: return                     # keep a safety margin; resume next run
        u = q.get()
        name = u.replace('--', '').replace(' ', '_')
        log = f'{OUT}/logs/kaggle_{name}.log'
        t = time.time()
        try:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(k % NGPU))    # worker k -> its own GPU (T4 x2)
            r = subprocess.run(f'{sys.executable} scripts/run_all.py {u}', shell=True, cwd=CODE, env=env,
                               stdout=open(log, 'a'), stderr=subprocess.STDOUT, timeout=max(60, left_s() - 300))
            status = 'ok' if r.returncode == 0 else f'error {r.returncode}'
        except subprocess.TimeoutExpired:
            status = 'stopped (time budget); continues next run'
        with lock:
            if status == 'ok': DONE[u] = 'ok'
            json.dump(DONE, open(done_path, 'w'), indent=1)
            print(f'[{(time.time() - T0) / 3600:5.2f} h] {status:12s} {u}  ({(time.time() - t) / 60:.0f} min)', flush=True)
            if status.startswith('error'):            # show the reason right in the main log
                print('      ' + ''.join(open(log).readlines()[-30:]).replace('\n', '\n      '), flush=True)
json.dump(DONE, open(done_path, 'w'), indent=1)
th = [threading.Thread(target=worker, args=(k,)) for k in range(2)]
[t.start() for t in th]; [t.join() for t in th]
print(f'finished this run after {(time.time() - T0) / 3600:.2f} h; {sum(v == "ok" for v in DONE.values())}/{len(QUEUE)} steps done')''')

code(r'''# report (tables/figures from CSVs) whenever the matrix is complete; otherwise just a progress summary
if all(DONE.get(u) == 'ok' for u in QUEUE):
    !cd /kaggle/working/code && python scripts/run_all.py --stages report --seeds 0 1 2 > /kaggle/working/j1_out/logs/report.log 2>&1; tail -5 /kaggle/working/j1_out/logs/report.log
    print('ALL DONE: download the output (j1_out) and send it to the PI')
else:
    print('NOT FINISHED YET: next run -> add THIS version output as input, then Save & Run All again')
!du -sh /kaggle/working/j1_out; ls /kaggle/working/j1_out/results
shutil.rmtree(CODE)   # keep the saved output small: only j1_out/ is kept''')

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(sys.argv[1], 'w'), indent=1)
print('wrote', sys.argv[1])
