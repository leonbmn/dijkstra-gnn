#!/bin/bash
#SBATCH --job-name=e3_no_l1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=40
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=log_gpu_24gb

# E3: complete model without the weighted l1 regularizer of Wittig et al.
# on the message-passing component (eta = 0). Otherwise identical to E2
# with margin 0.01, so results can be compared run by run (same seeds).
# The selectors coincide with those of E2 (training decouples).

source .venv/bin/activate
export PYTHONWARNINGS='ignore:`torch.jit.script` is deprecated:FutureWarning'
export OMP_NUM_THREADS=1

python run.py -m model=dijkstra_mpnn \
    data.n=8,12,16 \
    train.eta=0 \
    train.lam2=0,1 \
    train.margin=0.01 \
    seed=0,1,2,3,4,5,6,7,8,9 \
    hydra.launcher.n_jobs=${SLURM_CPUS_PER_TASK:-1}
