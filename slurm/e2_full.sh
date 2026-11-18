#!/bin/bash
#SBATCH --job-name=e2_full
#SBATCH --mem-per-cpu=1G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=log_gpu_24gb

# E2 (Q3): full model, free execution on the benchmark graphs.
# Sweep over the size of the training star, the L1 strength of the
# relaxation, and R_2 (on/off).

source .venv/bin/activate
export PYTHONWARNINGS='ignore:`torch.jit.script` is deprecated:FutureWarning'
export OMP_NUM_THREADS=1

python run.py -m model=dijkstra_mpnn \
    data.n=8,12,16 \
    train.eta=1e-3,1e-2 \
    train.lam2=0,1 \
    train.margin=0.01,1 \
    seed=0,1,2,3,4,5,6,7,8,9 \
    hydra.launcher.n_jobs=$SLURM_CPUS_PER_TASK
