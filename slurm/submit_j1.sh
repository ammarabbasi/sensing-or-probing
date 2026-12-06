#!/bin/bash
# Submit the whole J1 matrix on the UAEU HPC from the code folder:   bash slurm/submit_j1.sh
# Max 4 GPU tasks at a time (gpuq limit). Each job starts only after the previous one succeeded.
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
python tests/test_core.py && python tests/test_j1.py && python tests/test_reporting.py
python scripts/make_tasks.py --seeds ${SEEDS:-0 1 2 3 4 5}
N1=$(wc -l < slurm/tasks_runs.txt); N2=$(wc -l < slurm/tasks_extra.txt)
J1=$(sbatch --parsable --array=0-$((N1 - 1))%4 --export=ALL,TASKS=slurm/tasks_runs.txt slurm/j1_array.slurm)
J2=$(sbatch --parsable --dependency=afterok:$J1 --array=0-$((N2 - 1))%4 --export=ALL,TASKS=slurm/tasks_extra.txt slurm/j1_array.slurm)
J3=$(sbatch --parsable --dependency=afterok:$J2 slurm/j1_report.slurm)
echo "submitted: runs $J1 ($N1 tasks) -> extra $J2 ($N2 tasks) -> report $J3"
echo "watch: squeue -u \$USER ; logs in logs/"
