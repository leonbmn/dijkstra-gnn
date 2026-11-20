#!/bin/bash
#SBATCH --job-name=e1c_selector
#SBATCH --mem-per-cpu=1G
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=40
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=log_gpu_24gb

# E1c: supplement to E1 with intermediate star sizes (n = 24, 48), margin 0.01 only.
# Same lam1 grid and seeds as E1, so results can be merged.

source .venv/bin/activate
export PYTHONWARNINGS='ignore:`torch.jit.script` is deprecated:FutureWarning'
export OMP_NUM_THREADS=1

python run.py -m model=selector \
    train.lam2=0 \
    data.n=24,48 \
    train.lam1=0,1e-4,1e-3,1e-2,1e-1,1 \
    train.margin=0.01 \
    seed=0,1,2,3,4,5,6,7,8,9 \
    hydra.launcher.n_jobs=${SLURM_CPUS_PER_TASK:-1}
