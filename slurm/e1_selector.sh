#!/bin/bash
#SBATCH --job-name=e1_selector
#SBATCH --mem-per-cpu=1G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=log_gpu_24gb

# E1 (Q1/Q2): selector only, certificate and grid/selection checks.
# Sweep over the size of the training star and the strength of R_1.

source .venv/bin/activate
export PYTHONWARNINGS='ignore:`torch.jit.script` is deprecated:FutureWarning'
export OMP_NUM_THREADS=1

python run.py -m model=selector \
    train.lam2=0 \
    data.n=4,8,16,32,64 \
    train.lam1=0,1e-4,1e-3,1e-2,1e-1,1 \
    train.margin=0.01,1 \
    seed=0,1,2,3,4,5,6,7,8,9 \
    hydra.launcher.n_jobs=$SLURM_CPUS_PER_TASK
