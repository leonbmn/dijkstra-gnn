#!/bin/bash
#SBATCH --job-name=check_sel_decay
#SBATCH --cpus-per-task=9
#SBATCH --mem-per-cpu=1G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=log_gpu_24gb

source .venv/bin/activate
export PYTHONWARNINGS='ignore:`torch.jit.script` is deprecated:FutureWarning'

python run.py -m model=selector train.lam=1e-4,1e-3,1 seed=0,1,2 \
    hydra.sweep.dir=multirun/${SLURM_JOB_NAME}_${SLURM_JOB_ID} \
    hydra.launcher.n_jobs=$SLURM_CPUS_PER_TASK