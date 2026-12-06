#!/bin/bash
# One-time environment setup on the UAEU HPC (run on the login node or in an
# interactive job):   bash slurm/setup_env.sh
module load python3
python3 -m venv "$HOME/venvs/j1"
source "$HOME/venvs/j1/bin/activate"
pip install --upgrade pip
pip install -r requirements.txt
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
