#!/bin/bash
# CSV export + the paper's tables/figures + supporting outputs (CPU only, after the arrays).
#SBATCH --job-name=j1_report
#SBATCH --partition=gpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=0-02:00:00
#SBATCH --output=logs/%x_%j.out

module load python3
source "$HOME/venvs/j1/bin/activate"
export J1_DATA_ROOT="${J1_DATA_ROOT:-$HOME/research/6G}"
export J1_OUT_ROOT="$SLURM_SUBMIT_DIR"
cd "$SLURM_SUBMIT_DIR"
python scripts/export_csv.py      # step 1: all results -> results/csv/*.csv
python scripts/make_paper.py      # step 2: paper tables/figures from the CSVs only
python scripts/make_supp.py       #         supporting tables/figures from the CSVs only
