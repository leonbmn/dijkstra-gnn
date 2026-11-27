"""Re-evaluate saved models with the current step metrics.

For every run directory of the given sweeps (optionally only those with a
given margin), or for the run directories listed in --runs-file, loads config
and model.pt and writes to eval.json.gz (gzip-compressed JSON) next to
result.json:
  selection  selection accuracy on the ground-truth states (models with selector)
  rollout    free execution (models that predict the next state)
  onestep    one-step evaluation (only with --onestep)
on the full test benchmark. An existing uncompressed eval.json is kept as
eval_old.json. Training is not repeated. Each run is written atomically (via
a temporary file), a failing run is reported and skipped, and --skip-done
skips runs whose eval.json.gz already covers the current benchmark, so an
aborted job (e.g. disk quota) can simply be restarted.

    python reevaluate.py multirun/<sweep> [multirun/<sweep> ...] --margin 0.01 --jobs 40
    python reevaluate.py --runs-file runs.txt --jobs 80
"""
import warnings

warnings.filterwarnings(
    "ignore", message=r".*torch\.jit\.script.*", category=FutureWarning
)

import argparse
import gzip
import json
import os
import traceback
from pathlib import Path

import torch
from hydra.utils import instantiate
from joblib import Parallel, delayed

from run import commit
from src.benchmark import SEEDS, benchmark
from src.evaluation import onestep, rollout, selection_accuracy


def reevaluate(run, sha, with_onestep=False):
    torch.set_num_threads(1)
    cfg = json.loads((run / "result.json").read_text())["config"]
    model = instantiate(cfg["model"])
    model.load_state_dict(torch.load(run / "model.pt"))
    model.eval()
    beta = cfg["data"]["beta"]
    bench = benchmark(beta, "test")
    result = {"commit": sha, "num_test_graphs": len(SEEDS["test"])}
    if hasattr(model, "selector"):  # as in src.evaluation.evaluate
        result["selection"] = {
            k: selection_accuracy(model.selector, gs, beta) for k, gs in bench.items()
        }
    if hasattr(model, "mpnn") or not hasattr(model, "selector"):
        result["rollout"] = {
            k: [rollout(model, g, beta) for g in gs] for k, gs in bench.items()
        }
        if with_onestep:
            result["onestep"] = {
                k: [onestep(model, g, beta) for g in gs] for k, gs in bench.items()
            }
    out, tmp = run / "eval.json.gz", run / "eval.json.gz.tmp"
    with gzip.open(tmp, "wt") as fh:  # complete before anything is replaced
        json.dump(result, fh)
    prev, old = run / "eval.json", run / "eval_old.json"
    if prev.exists() and not old.exists():
        prev.rename(old)  # keep the previous evaluation, but out of the way
    os.replace(tmp, out)


def done(run):
    """eval.json.gz exists and was computed on the current test benchmark."""
    try:
        with gzip.open(run / "eval.json.gz", "rt") as fh:
            ev = json.load(fh)
    except (OSError, ValueError, EOFError):
        return False
    return ev.get("num_test_graphs") == len(SEEDS["test"])


def safe_reevaluate(run, sha, with_onestep=False):
    try:
        reevaluate(run, sha, with_onestep)
        return None
    except Exception:
        return f"{run}: {traceback.format_exc()}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sweeps", nargs="*", type=Path)
    p.add_argument("--margin", type=float, default=None)
    p.add_argument("--runs-file", type=Path, default=None)
    p.add_argument("--onestep", action="store_true")
    p.add_argument("--skip-done", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()

    runs = []
    if args.runs_file is not None:
        runs += [Path(l) for l in args.runs_file.read_text().split() if l]
    for sweep in args.sweeps:
        for f in sorted(sweep.glob("*/result.json")):
            cfg = json.loads(f.read_text())["config"]
            if args.margin is None or cfg["train"]["margin"] == args.margin:
                runs.append(f.parent)
    if args.skip_done:
        runs = [r for r in runs if not done(r)]
    print(f"{len(runs)} runs", flush=True)
    sha = commit()
    errors = Parallel(n_jobs=args.jobs, verbose=10)(
        delayed(safe_reevaluate)(r, sha, args.onestep) for r in runs
    )
    errors = [e for e in errors if e]
    print(f"{len(runs) - len(errors)} runs done, {len(errors)} failed", flush=True)
    for e in errors:
        print(e, flush=True)


if __name__ == "__main__":
    main()
