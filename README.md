# Learning to Execute Dijkstra's Algorithm with Graph Neural Networks

Code for the experiments of the bachelor's thesis *Learning to Execute Dijkstra's
Algorithm with Graph Neural Networks* (Leon Brinkmann, RWTH Aachen University, 2026).
This README describes how to reproduce the results in the experiments chapter.

## Setup

The experiments were run with Python 3.13 (the analysis scripts need Python >= 3.12).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The SLURM scripts in `slurm/` activate `.venv` themselves.

## Repository structure

| Path | Content |
|---|---|
| `src/` | models (`models/`), training data and graphs, losses, training loop, evaluation, test benchmark |
| `conf/` | Hydra configuration (defaults in `conf/config.yaml`, models in `conf/model/`, training data in `conf/data/`) |
| `run.py` | trains one configuration and evaluates it; with `-m`, runs a Hydra sweep |
| `reevaluate.py` | re-evaluates trained models on the test benchmark without retraining |
| `slurm/` | one script per experiment (E1 to E6) and the re-evaluation |
| `analysis/` | scripts that generate the tables and figures of the thesis |

Each run writes `result.json` (configuration, training history, evaluation) and
`model.pt` into `multirun/<sweep>/<run>/`.

## Reproducing the results

### 1. Training

Submit the experiment scripts, for example `sbatch slurm/e1_selector.sh`.
The `#SBATCH` lines (partition, CPUs, time) are specific to the cluster we used
and may need to be adapted. The analysis scripts find the sweeps by their
directory names, which are derived from the SLURM job name. To run a script
without SLURM, set the job name and the number of CPUs yourself, e.g.

```bash
SLURM_JOB_NAME=e1_selector SLURM_CPUS_PER_TASK=8 bash slurm/e1_selector.sh
```

| Script | Content | Used in the thesis |
|---|---|---|
| `e1_selector.sh` | selector only, on stars of different sizes | Section "Training the selector" |
| `e2_full.sh` | complete model with all regularizers | Sections "Free execution" and "Comparison" |
| `e3_no_l1.sh` | complete model without the penalty on the message-passing component | Section "Free execution" |
| `e5_no_r1.sh`, `e5b_no_r1_no_l1.sh` | complete model without the curvature regularizer (with and without the penalty) | Section "Free execution" |
| `e4_er.sh` | standard MPNN on the star and on Erdős–Rényi graphs | Section "Comparison" |
| `e6_ours_er_no_r2.sh` | our model trained on Erdős–Rényi graphs | Section "Comparison" |

The scripts sweep over more configurations than the thesis reports; the analysis
scripts select the relevant runs.

### 2. Evaluation on the test benchmark

After all training runs have finished, re-evaluate the runs used in the thesis on
the full test benchmark (100 Erdős–Rényi and 100 Watts–Strogatz graphs per size,
see `src/benchmark.py`):

```bash
sbatch slurm/reeval_100.sh
```

This selects the runs with `analysis/used_runs.py` and writes `eval.json.gz`
into each run directory.

### 3. Tables and figures

Run the analysis scripts from the repository root; each writes a LaTeX file
(or prints it if no output path is given):

| Script | Output in the thesis |
|---|---|
| `analysis/fig_ratio.py` | figure on the ratio of the curvature regularizer to its threshold (Section "Training the selector") |
| `analysis/fig_scores.py` | figure with learned score functions (Section "Training the selector"; needs PyTorch) |
| `analysis/table_accuracy.py` | selection accuracy without regularization, reported in the text of Section "Training the selector" |
| `analysis/table_complete.py` | table on free execution of the complete model (Section "Free execution") |
| `analysis/fig_steps.py` | figure on the errors in free execution (Section "Free execution") |
| `analysis/table_compare.py` | comparison with the standard MPNN (Section "Comparison") |

For example:

```bash
python analysis/table_complete.py complete.tex
```

The hyperparameters (table in Section "Setup") are the defaults in
`conf/config.yaml` together with the overrides in the SLURM scripts.

Training runs on the CPU with fixed seeds. Results may still differ slightly
with other hardware or library versions.

---

*This README was created by Claude (Anthropic).*
