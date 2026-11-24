#!/bin/bash
#SBATCH --job-name=e7_er_grid
#SBATCH --mem-per-cpu=1G
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=30
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=log_gpu_24gb

# E7: complete model on the ER training set, remaining cells of the
# R_1 x P grid (E6 has R_1 and P): without R_1, without P, without both.
# lam2 = 0, margin 0.01, 10 seeds each; 30 runs, one per CPU.

source .venv/bin/activate
export PYTHONWARNINGS='ignore:`torch.jit.script` is deprecated:FutureWarning'
export OMP_NUM_THREADS=1

common="model=dijkstra_mpnn data=er train.lam2=0 train.margin=0.01 seed=0,1,2,3,4,5,6,7,8,9"

# separate sweep dirs, since both calls start in the same second
dir="multirun/$(date +%Y-%m-%d_%H-%M-%S)_e7"
id=${SLURM_JOB_ID:-0}

# without R_1 (with and without P)
python run.py -m $common train.lam1=0 train.eta=0,1e-3 \
    hydra.sweep.dir=${dir}_er_no_r1_${id} hydra.launcher.n_jobs=20 &
# with R_1, without P
python run.py -m $common train.lam1=1 train.eta=0 \
    hydra.sweep.dir=${dir}_er_no_p_${id} hydra.launcher.n_jobs=10 &
wait
