#!/bin/bash
#SBATCH --job-name=e5_no_r1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=20
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=log_gpu_24gb

# E5: complete model without the regularizer R_1 of the selector
# (lam1 = 0) on S_8. Otherwise identical to E2 with eta = 1e-3 and margin
# 0.01, so results can be compared run by run (same seeds). For lam2 = 0,
# the selectors coincide with those of E1 with lam1 = 0 on S_8 (training
# decouples).

source .venv/bin/activate
export PYTHONWARNINGS='ignore:`torch.jit.script` is deprecated:FutureWarning'
export OMP_NUM_THREADS=1

python run.py -m model=dijkstra_mpnn \
    data.n=8 \
    train.lam1=0 \
    train.lam2=0,1 \
    train.eta=1e-3 \
    train.margin=0.01 \
    seed=0,1,2,3,4,5,6,7,8,9 \
    hydra.launcher.n_jobs=${SLURM_CPUS_PER_TASK:-1}
