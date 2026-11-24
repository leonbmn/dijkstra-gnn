#!/bin/bash
#SBATCH --job-name=e5c_no_r1_s16
#SBATCH --mem-per-cpu=1G
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=40
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=log_gpu_24gb

# E5c: complete model on S_16 without R_1 (lam1 = 0), with and without R_2
# (lam2 in {0, 1}) and P (eta in {1e-3, 0}). Together with E2 and E3
# (lam1 = 1) on S_16, this completes the grid R_1 x R_2 x P on S_16 with
# margin 0.01 and the same seeds (40 runs).

source .venv/bin/activate
export PYTHONWARNINGS='ignore:`torch.jit.script` is deprecated:FutureWarning'
export OMP_NUM_THREADS=1

python run.py -m model=dijkstra_mpnn \
    data.n=16 \
    train.lam1=0 \
    train.lam2=0,1 \
    train.eta=0,1e-3 \
    train.margin=0.01 \
    seed=0,1,2,3,4,5,6,7,8,9 \
    hydra.launcher.n_jobs=${SLURM_CPUS_PER_TASK:-1}
