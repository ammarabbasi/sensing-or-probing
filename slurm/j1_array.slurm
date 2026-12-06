#!/bin/bash
# One line of a task list per array element (see scripts/make_tasks.py). Submitted by slurm/submit_j1.sh.
#SBATCH --job-name=j1
#SBATCH --partition=gpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=0-12:00:00
#SBATCH --output=logs/%x_%A_%a.out

module load python3
source "$HOME/venvs/j1/bin/activate"
export J1_DATA_ROOT="${J1_DATA_ROOT:-$HOME/research/6G}"
export J1_OUT_ROOT="$SLURM_SUBMIT_DIR"
cd "$SLURM_SUBMIT_DIR"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKS")
echo "task $SLURM_ARRAY_TASK_ID: $LINE ($(date))"
python scripts/run_all.py $LINE
echo "done ($(date))"
