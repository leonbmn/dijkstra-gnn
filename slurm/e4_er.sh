#!/bin/bash
#SBATCH --job-name=e4_er
#SBATCH --mem-per-cpu=1G
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=30
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=log_gpu_24gb

# E4: training on Erdős–Rényi graphs and the plain MPNN baseline.
#   plain_star: plain MPNN (no selector, all vertices active) on S_8
#   plain_er:   plain MPNN on 1000 ER graphs, sizes 4, 7, 11, 13, 16
#   ours_er:    complete model on the same ER graphs
# Same budget as E2 (1M optimizer steps, one graph with all its states per
# step), eta = 1e-3, lam2 = 1, margin 0.01, 10 seeds each. Our model on S_8
# with the same configuration is part of E2. The three sweeps run in
# parallel, each in its own directory.

source .venv/bin/activate
export PYTHONWARNINGS='ignore:`torch.jit.script` is deprecated:FutureWarning'
export OMP_NUM_THREADS=1

STAMP=$(date +%Y-%m-%d_%H-%M-%S)
DIR=multirun/${STAMP}_e4
COMMON="train.eta=1e-3 train.lam2=1 train.margin=0.01 seed=0,1,2,3,4,5,6,7,8,9 hydra.launcher.n_jobs=10"

python run.py -m model=plain_mpnn data=star data.n=8 $COMMON \
    hydra.sweep.dir=${DIR}_plain_star_${SLURM_JOB_ID} &
python run.py -m model=plain_mpnn data=er $COMMON \
    hydra.sweep.dir=${DIR}_plain_er_${SLURM_JOB_ID} &
python run.py -m model=dijkstra_mpnn data=er $COMMON \
    hydra.sweep.dir=${DIR}_ours_er_${SLURM_JOB_ID} &
wait
