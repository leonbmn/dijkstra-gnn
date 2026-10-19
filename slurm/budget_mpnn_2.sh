#!/bin/bash
#SBATCH --job-name=budget_mpnn
#SBATCH --cpus-per-task=20
#SBATCH --mem-per-cpu=1G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=log_gpu_24gb

source .venv/bin/activate
export PYTHONWARNINGS='ignore:`torch.jit.script` is deprecated:FutureWarning'

python run.py -m model=dijkstra_mpnn model.init=positive \
    train.epochs=100000,200000 seed=0,1,2,3,4 \
    hydra.sweep.dir=multirun/${SLURM_JOB_NAME}_${SLURM_JOB_ID} \
    hydra.launcher.n_jobs=$SLURM_CPUS_PER_TASK