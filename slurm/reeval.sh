#!/bin/bash
#SBATCH --job-name=reeval
#SBATCH --mem-per-cpu=1G
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=40
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=log_gpu_24gb

# Re-evaluate E2 (margin 0.01) and E3 with the current step metrics
# (writes eval.json into every run directory; no training).

source .venv/bin/activate
export PYTHONWARNINGS='ignore:`torch.jit.script` is deprecated:FutureWarning'
export OMP_NUM_THREADS=1

python reevaluate.py \
    multirun/2026-11-18_15-55-22_e2_full_5380368 \
    multirun/2026-11-22_00-39-11_e3_no_l1_5470717 \
    --margin 0.01 --jobs ${SLURM_CPUS_PER_TASK:-1}
