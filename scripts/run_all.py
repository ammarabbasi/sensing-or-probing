"""
run_all.py
----------
Run the whole J1 experiment matrix on one machine, skipping finished steps (results are files).

    theory     : scripts/run_theory.py (all sites)
    within     : sites 31-34 x folds 0-4 x seeds   -> train, search (nsga2), baselines
    loso       : targets 31-34 x seeds              -> train, search (nsga2), baselines
    algos      : fold 0 / seed 0 of every within site -> all algorithms x 30 independent runs (T9, F7)
    fidelity   : fold 0 / seed 0 of every within site (F9, B9)
    robustness : fold 0 / seed 0 -> search at sigma = 1 dB (F12)
    ablations  : fold 0 / seed 0 of every within site -> model ablations (T8)
    literature : literature-comparable no-cue runs (random / pass / challenge protocols; T11)
    restricted : Scenarios 9 and 35 (fewer sensors; Sce35 scored on all frames) x folds x seeds (appendix)
    report     : export_csv.py (results -> results/csv/*.csv), then make_paper.py (Tables II-IV, Figs. 2-5)
                 and make_supp.py (supporting items -> supp/), both reading ONLY the CSVs

Usage
    python scripts/run_all.py --stages theory within loso algos fidelity robustness --seeds 0
    python scripts/run_all.py --stages within --sites 31 --folds 0 1 --seeds 0 1 2 3 4
"""

import os
import sys
import argparse
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from j1.config import CKPT_DIR, RESULTS_DIR, LOGS_DIR  # noqa: E402

PY = sys.executable


FAILED = []


def sh(args, log):
    print('>>', ' '.join(args), flush=True)
    r = subprocess.run([PY] + args, cwd=os.path.join(HERE, '..'), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, errors='replace')
    with open(log, 'a') as f:                    # one block per call (parallel callers do not interleave lines)
        f.write(r.stdout)
    if r.returncode:
        tail = r.stdout.strip().splitlines()[-15:]
        print(f'   FAILED (exit {r.returncode}); last lines:', *tail, sep='\n      | ', flush=True)
        FAILED.append(' '.join(args))
    return r.returncode == 0


def exists(*p):
    return os.path.exists(os.path.join(*p))


def run_name(protocol, site, fold, seed):
    return f'{protocol}_s{site}' + (f'_f{fold}' if protocol == 'within' else '') + f'_seed{seed}'


def one_run(protocol, site, fold, seed, log, epochs):
    name = run_name(protocol, site, fold, seed)
    if not exists(CKPT_DIR, 'anyconfig', f'{name}.pt'):
        a = ['scripts/train_anyconfig.py', '--protocol', protocol, '--site', str(site), '--seed', str(seed),
             '--epochs', str(epochs)] + (['--fold', str(fold)] if protocol == 'within' else [])
        if not sh(a, log):
            return name
    if not exists(RESULTS_DIR, 'search', f'{name}.json'):
        sh(['scripts/run_search.py', '--run', name, '--algos', 'nsga2'], log)
    if not exists(RESULTS_DIR, 'baselines', f'{name}.json'):
        sh(['scripts/run_baselines.py', '--run', name], log)
    if not exists(RESULTS_DIR, 'baselines', f'{name}_kang.json'):     # B12/B13, arXiv 2610.20196
        sh(['scripts/run_kang.py', '--run', name], log)
    return name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stages', nargs='+', default=['theory', 'within', 'loso', 'algos', 'fidelity', 'robustness',
                                                    'ablations', 'literature', 'restricted', 'switch', 'report'])
    ap.add_argument('--sites', type=int, nargs='+', default=[31, 32, 33, 34])
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--epochs', type=int, default=30)
    args = ap.parse_args()
    os.makedirs(LOGS_DIR, exist_ok=True)
    log = os.path.join(LOGS_DIR, 'run_all.log')
    if 'theory' in args.stages:
        sh(['scripts/run_theory.py'], log)
    if 'within' in args.stages:
        for seed in args.seeds:
            for site in args.sites:
                for fold in args.folds:
                    one_run('within', site, fold, seed, log, args.epochs)
    if 'loso' in args.stages:
        for seed in args.seeds:
            for site in args.sites:
                one_run('loso', site, 0, seed, log, args.epochs)
    for site in args.sites:
        name = run_name('within', site, 0, 0)
        if not exists(CKPT_DIR, 'anyconfig', f'{name}.pt'):
            continue
        if 'algos' in args.stages and not exists(RESULTS_DIR, 'search', f'{name}_algos.json'):
            sh(['scripts/run_search.py', '--run', name, '--algos', 'nsga2', 'nsga3', 'moead', 'smsemoa', 'random',
                'wsum', '--U', '1', '20', '--runs', '30', '--tag', '_algos'], log)
        if 'fidelity' in args.stages and not exists(RESULTS_DIR, 'fidelity', f'{name}.json'):
            sh(['scripts/run_fidelity.py', '--run', name], log)
        if 'robustness' in args.stages and not exists(RESULTS_DIR, 'search', f'{name}_sigma1.json'):
            sh(['scripts/run_search.py', '--run', name, '--algos', 'nsga2', '--sigma', '1.0', '--U', '1', '20',
                '--tag', '_sigma1'], log)
        if 'ablations' in args.stages and not exists(RESULTS_DIR, 'ablations', f'{name}.json'):
            sh(['scripts/run_ablations.py', '--site', str(site)], log)
    if 'literature' in args.stages:
        for seed in args.seeds:
            sh(['scripts/run_literature.py', '--seed', str(seed)], log)
    if 'switch' in args.stages:                  # switchF extension family on every trained main run
        for seed in args.seeds:
            for site in args.sites:
                names = [run_name('within', site, f, seed) for f in args.folds] + [run_name('loso', site, 0, seed)]
                for name in names:
                    if exists(CKPT_DIR, 'anyconfig', f'{name}.pt') and not exists(RESULTS_DIR, 'switch', f'{name}.json'):
                        sh(['scripts/run_switch.py', '--run', name], log)
    if 'restricted' in args.stages:
        for seed in args.seeds:
            for site in (9, 35):
                for fold in args.folds:
                    one_run('within', site, fold, seed, log, args.epochs)
    if 'report' in args.stages:
        for script in ('scripts/export_csv.py', 'scripts/merge_front.py', 'scripts/make_paper.py', 'scripts/make_compact_tables.py', 'scripts/make_supp.py', 'scripts/sensitivity_merged.py', 'scripts/make_supp_doc.py', 'scripts/make_overleaf.py'):
            if os.path.exists(os.path.join(HERE, '..', script)):     # make_overleaf.py exists only in the working copy
                sh([script], log)
    if FAILED:                                   # a failed sub-step must fail the whole call (caller retries)
        print(f'done with {len(FAILED)} FAILED step(s):', *FAILED, sep='\n   ', flush=True)
        sys.exit(1)
    print('done', flush=True)


if __name__ == '__main__':
    main()
