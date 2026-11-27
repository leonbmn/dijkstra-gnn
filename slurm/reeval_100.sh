#!/bin/bash
#SBATCH --job-name=reeval_100
#SBATCH --mem-per-cpu=2G
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=80
#SBATCH --output=logs/%x-%j.out
#SBATCH --partition=log_gpu_24gb

# Re-evaluate the runs behind the thesis tables and figures on the enlarged
# test benchmark (100 instead of 10 graphs per family and size; see
# src/benchmark.py). No training. The runs are selected by
# analysis/used_runs.py with the same filters as the analysis scripts; the
# complete models (expensive free execution) are scheduled first, the
# selector-only runs of E1 (selection accuracy only) afterwards.

source .venv/bin/activate
export PYTHONWARNINGS='ignore:`torch.jit.script` is deprecated:FutureWarning'
export OMP_NUM_THREADS=1

RUNS=logs/reeval_100_runs-${SLURM_JOB_ID:-local}.txt
python analysis/used_runs.py > "$RUNS.all"
{ grep -v "_e1_selector_" "$RUNS.all"; grep "_e1_selector_" "$RUNS.all"; } > "$RUNS"
wc -l "$RUNS"

# --skip-done: after an abort (e.g. disk quota), simply resubmit this script;
# runs that are already re-evaluated are skipped.
python reevaluate.py --runs-file "$RUNS" --skip-done --jobs ${SLURM_CPUS_PER_TASK:-1}
