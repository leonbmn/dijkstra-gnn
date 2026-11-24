#!/bin/bash
#SBATCH --job-name=diag
#SBATCH --mem-per-cpu=1G
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=40
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=log_gpu_24gb

# Diagnosis of the errors in free execution: the complete models on S_8
# (margin 0.01) of E2, E3, E5 and E5b, executed with exact flags or exact
# distances as input (writes diag.json into every run directory).

source .venv/bin/activate
export PYTHONWARNINGS='ignore:`torch.jit.script` is deprecated:FutureWarning'
export OMP_NUM_THREADS=1

python diag_flags.py multirun/*_e2_full_* multirun/*_e3_no_l1_* multirun/*_e5*_no_r1* \
    --n 8 --margin 0.01 --jobs ${SLURM_CPUS_PER_TASK:-1}
