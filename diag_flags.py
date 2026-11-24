"""Diagnosis: free execution with exact flags or exact distances as input.

For every run of the given sweeps (complete models on S_n, optionally only
those with a given n and margin), repeats the free execution of
src/evaluation.py, but replaces, in every step, either the flags
("flags") or the tentative distances ("dists") of the model's input by
those of the reference. If errors in free execution vanish with exact flags
but not with exact distances, they arise from the flags. Writes diag.json
(summaries as in rollout, without per-step curves) next to result.json.

    python diag_flags.py multirun/<sweep> [...] --n 8 --margin 0.01 --jobs 40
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
from torch_geometric.data import Data

from run import commit
from src.benchmark import benchmark
from src.data import dijkstra
from src.evaluation import judge, summarize

MODES = ("flags", "dists")


@torch.no_grad()
def rollout_exact(model, g, beta, mode):
    """Free execution, but with exact flags or distances in every input."""
    X = dijkstra(g, beta)
    h, d = X[0].clone(), X[0, :, 0].clone()
    settled = torch.zeros(g.num_nodes, dtype=torch.bool)
    steps = []
    for _ in range(g.num_nodes):
        x = h.clone()
        if mode == "flags":
            x[:, 1] = settled.double()
        else:
            x[:, 0] = d
        pred = model(Data(x=x, edge_index=g.edge_index, edge_attr=g.edge_attr))["pred"]
        steps.append(judge(g, x, pred, d, settled, beta))
        h = pred
    result = summarize(steps, g.num_nodes)
    del result["per_step"]
    return result


def diagnose(run, sha):
    torch.set_num_threads(1)
    cfg = json.loads((run / "result.json").read_text())["config"]
    model = instantiate(cfg["model"])
    model.load_state_dict(torch.load(run / "model.pt"))
    model.eval()
    beta = cfg["data"]["beta"]
    bench = benchmark(beta, "test")
    result = {"commit": sha}
    for mode in MODES:
        result[mode] = {
            k: [rollout_exact(model, g, beta, mode) for g in gs] for k, gs in bench.items()
        }
    (run / "diag.json").write_text(json.dumps(result))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sweeps", nargs="+", type=Path)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--margin", type=float, default=None)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()

    runs = []
    for sweep in args.sweeps:
        for f in sorted(sweep.glob("*/result.json")):
            cfg = json.loads(f.read_text())["config"]
            if not cfg["model"]["_target_"].endswith("DijkstraMPNN"):
                continue
            if args.n is not None and cfg["data"].get("n") != args.n:
                continue
            if args.margin is not None and cfg["train"]["margin"] != args.margin:
                continue
            runs.append(f.parent)
    print(f"{len(runs)} runs", flush=True)
    sha = commit()
    Parallel(n_jobs=args.jobs, verbose=10)(delayed(diagnose)(r, sha) for r in runs)


if __name__ == "__main__":
    main()
