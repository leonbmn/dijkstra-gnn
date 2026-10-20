#!/bin/bash
#SBATCH --mem-per-cpu=1G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=log_gpu_24gb

source .venv/bin/activate
export PYTHONWARNINGS='ignore:`torch.jit.script` is deprecated:FutureWarning'
export OMP_NUM_THREADS=1

python run.py -m "$@" hydra.launcher.n_jobs=$SLURM_CPUS_PER_TASK