#!/bin/bash
#SBATCH --job-name=e5b_no_r1_no_l1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=20
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=log_gpu_24gb

# E5b: complete model on S_8 without R_1 (lam1 = 0) and without the l1
# regularizer of Wittig et al. (eta = 0). Together with E2 (lam1 = 1,
# eta = 1e-3), E3 (lam1 = 1, eta = 0) and E5 (lam1 = 0, eta = 1e-3), this
# completes the grid lam1, lam2 in {0, 1} x eta in {0, 1e-3} on S_8 with
# margin 0.01 and the same seeds.

source .venv/bin/activate
export PYTHONWARNINGS='ignore:`torch.jit.script` is deprecated:FutureWarning'
export OMP_NUM_THREADS=1

python run.py -m model=dijkstra_mpnn \
    data.n=8 \
    train.lam1=0 \
    train.lam2=0,1 \
    train.eta=0 \
    train.margin=0.01 \
    seed=0,1,2,3,4,5,6,7,8,9 \
    hydra.launcher.n_jobs=${SLURM_CPUS_PER_TASK:-1}
