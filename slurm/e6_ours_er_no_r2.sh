#!/bin/bash
#SBATCH --job-name=e6_ours_er_no_r2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=80
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=log_gpu_24gb

# E6: complete model trained on the ER training set (as in E4), but without
# R_2 (lam2 = 0), matching the main configuration of the complete-model
# section (R_1 and P on, margin 0.01). 10 seeds; one run per CPU, so at most
# 10 CPUs are busy.

source .venv/bin/activate
export PYTHONWARNINGS='ignore:`torch.jit.script` is deprecated:FutureWarning'
export OMP_NUM_THREADS=1

python run.py -m model=dijkstra_mpnn data=er \
    train.lam1=1 \
    train.lam2=0 \
    train.eta=1e-3 \
    train.margin=0.01 \
    seed=0,1,2,3,4,5,6,7,8,9 \
    hydra.launcher.n_jobs=${SLURM_CPUS_PER_TASK:-1}
