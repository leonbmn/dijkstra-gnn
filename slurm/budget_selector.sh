#!/bin/bash
#SBATCH --job-name=budget_sel
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=1G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=log_gpu_24gb

source .venv/bin/activate
export PYTHONWARNINGS='ignore:`torch.jit.script` is deprecated:FutureWarning'

python run.py -m model=selector train.epochs=1000000 train.lam=1e-3,1 seed=0,1,2,3,4 \
    hydra.launcher.n_jobs=$SLURM_CPUS_PER_TASK