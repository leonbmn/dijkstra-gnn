#!/bin/bash
#SBATCH --mem-per-cpu=1G
#SBATCH --time=15:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=log_gpu_24gb

WIDTH=$1

source .venv/bin/activate
export PYTHONWARNINGS='ignore:`torch.jit.script` is deprecated:FutureWarning'

python run.py -m model.width=$WIDTH \
    train.eta=0,1e-3,1e-2,1e-1 \
    data.n=8,16,32,64 \
    model.init_scale=null,0.25,0.5,0.75 \
    seed=0,1,2,3,4 \
    hydra.launcher.n_jobs=$SLURM_CPUS_PER_TASK