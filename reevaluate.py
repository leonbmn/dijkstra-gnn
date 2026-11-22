"""Re-evaluate saved models with the current step metrics.

For every run directory of the given sweeps (optionally only those with a
given margin), loads config and model.pt and writes the free execution
(rollout) and the one-step evaluation (onestep) on the full benchmark to
eval.json next to result.json. Training is not repeated.

    python reevaluate.py multirun/<sweep> [multirun/<sweep> ...] --margin 0.01 --jobs 40
"""
import warnings

warnings.filterwarnings(
    "ignore", message=r".*torch\.jit\.script.*", category=FutureWarning
)

import argparse
import json
from pathlib import Path

import torch
from hydra.utils import instantiate
from joblib import Parallel, delayed

from run import commit
from src.benchmark import benchmark
from src.evaluation import onestep, rollout


def reevaluate(run, sha):
    torch.set_num_threads(1)
    cfg = json.loads((run / "result.json").read_text())["config"]
    model = instantiate(cfg["model"])
    model.load_state_dict(torch.load(run / "model.pt"))
    model.eval()
    beta = cfg["data"]["beta"]
    bench = benchmark(beta, "test")
    result = {
        "commit": sha,
        "rollout": {k: [rollout(model, g, beta) for g in gs] for k, gs in bench.items()},
        "onestep": {k: [onestep(model, g, beta) for g in gs] for k, gs in bench.items()},
    }
    (run / "eval.json").write_text(json.dumps(result))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sweeps", nargs="+", type=Path)
    p.add_argument("--margin", type=float, default=None)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()

    runs = []
    for sweep in args.sweeps:
        for f in sorted(sweep.glob("*/result.json")):
            cfg = json.loads(f.read_text())["config"]
            if args.margin is None or cfg["train"]["margin"] == args.margin:
                runs.append(f.parent)
    print(f"{len(runs)} runs", flush=True)
    sha = commit()
    Parallel(n_jobs=args.jobs, verbose=10)(delayed(reevaluate)(r, sha) for r in runs)


if __name__ == "__main__":
    main()
