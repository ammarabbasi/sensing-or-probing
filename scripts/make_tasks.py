"""
make_tasks.py
-------------
Write the task lists of the HPC job arrays (one line = one independent task).

    slurm/tasks_runs.txt    train + search + baselines: within 31-34 and 9/35 x folds x seeds, loso 31-34 x seeds
    slurm/tasks_extra.txt   seed-0 studies: per site algos (30 runs) + fidelity + noise + ablations; literature; theory

Usage: python scripts/make_tasks.py --seeds 0 1 2 3 4 5
"""

import os
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4, 5])
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    runs = []
    for seed in args.seeds:
        for site in (31, 32, 33, 34):
            for fold in args.folds:
                runs.append(f'--stages within --sites {site} --folds {fold} --seeds {seed}')
        for site in (31, 32, 33, 34):
            runs.append(f'--stages loso --sites {site} --seeds {seed}')
        for fold in args.folds:
            runs.append(f'--stages restricted --folds {fold} --seeds {seed}')
    extra = [f'--stages algos fidelity robustness ablations --sites {s} --seeds 0' for s in (31, 32, 33, 34)]
    extra += ['--stages theory literature --seeds 0']
    for name, lines in (('tasks_runs.txt', runs), ('tasks_extra.txt', extra)):
        with open(os.path.join(HERE, '..', 'slurm', name), 'w') as f:
            f.write('\n'.join(lines) + '\n')
        print(f'slurm/{name}: {len(lines)} tasks')


if __name__ == '__main__':
    main()
