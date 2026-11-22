import torch
from torch_geometric.data import Data

from src.benchmark import benchmark
from src.data import dijkstra
from src.losses import hinge


def relax(g, d, settled, u):
    src, dst = g.edge_index
    w = g.edge_attr[:, 0]
    settled[u] = True
    out = src == u
    d[dst[out]] = torch.minimum(d[dst[out]], d[u] + w[out])


def maxabs(x):
    return x.abs().max().item() if x.numel() else 0.0


def judge(g, h, pred, d, settled, beta):
    """Judge one step h -> pred of any model.

    The selection is decoded from the predicted settled flags (threshold 1/2).
    A reference Dijkstra follows the decoded selection (newly settled vertices
    in order of reference distance); d and settled are updated in place. A step
    is correct if exactly one vertex is newly settled and it has minimum
    tentative distance among the unsettled vertices of the reference state.
    """
    src, dst = g.edge_index
    chosen = (pred[:, 1] > 0.5) & ~settled
    k = int(chosen.sum())
    gap = (d[chosen] - d[~settled].min()).item() if k == 1 else float("inf")

    before = settled.clone()
    local = chosen.clone()
    for u in chosen.nonzero().flatten()[d[chosen].argsort()]:
        local[dst[src == u]] = True
        relax(g, d, settled, int(u))

    delta = pred - h
    return {
        "ok": gap == 0,
        "gap": gap,
        "num_new": k,
        "err_max": maxabs(pred[:, 0] - d) / beta,
        "err_mean": (pred[:, 0] - d).abs().mean().item() / beta,
        "s_err": maxabs(pred[:, 1] - settled.double()),
        "nonlocal_d": maxabs(delta[~local, 0]) / beta,
        "nonlocal_s": maxabs(delta[~local, 1]),
        "increase": delta[:, 0].clamp(min=0).max().item() / beta,
        "settled_drift": maxabs(delta[before, 0]) / beta,
        "unsettled": int(((h[:, 1] > 0.5) & (pred[:, 1] <= 0.5)).sum()),
    }


PER_STEP = ("err_max", "err_mean", "s_err", "nonlocal_d")  # curves over the steps


def summarize(steps, n):
    """Per-execution summary of the judged steps."""
    ok = [s["ok"] for s in steps]
    wrong = [s for s in steps if not s["ok"]]
    return {
        "correct_steps": sum(ok) / n,
        "prefix": (ok.index(False) if False in ok else n) / n,
        "full": all(ok),
        "max_gap": max(s["gap"] for s in steps),  # tolerant: max_gap <= tau
        "errors": {  # failed steps by number of newly settled vertices
            "none": sum(s["num_new"] == 0 for s in wrong),
            "wrong": sum(s["num_new"] == 1 for s in wrong),
            "several": sum(s["num_new"] > 1 for s in wrong),
        },
        **{k: max(s[k] for s in steps) for k in (
            "err_max", "s_err", "nonlocal_d", "nonlocal_s",
            "increase", "settled_drift")},
        "unsettled": sum(s["unsettled"] for s in steps),
        "per_step": {k: [float(f"{s[k]:.4g}") for s in steps] for k in PER_STEP},
    }


@torch.no_grad()
def rollout(model, g, beta):
    """Free execution from the initial state on the model's raw states."""
    X = dijkstra(g, beta)
    h, d = X[0].clone(), X[0, :, 0].clone()
    settled = torch.zeros(g.num_nodes, dtype=torch.bool)
    steps = []
    for _ in range(g.num_nodes):
        pred = model(Data(x=h, edge_index=g.edge_index, edge_attr=g.edge_attr))["pred"]
        steps.append(judge(g, h, pred, d, settled, beta))
        h = pred
    result = summarize(steps, g.num_nodes)
    result["final_err"] = maxabs(h[:, 0] - X[-1, :, 0]) / beta
    return result


@torch.no_grad()
def onestep(model, g, beta):
    """The same metrics on the ground-truth states G^(t) (teacher forcing)."""
    X = dijkstra(g, beta)
    steps = []
    for t in range(g.num_nodes):
        h = X[t]
        d, settled = h[:, 0].clone(), h[:, 1] > 0.5
        pred = model(Data(x=h, edge_index=g.edge_index, edge_attr=g.edge_attr))["pred"]
        steps.append(judge(g, h, pred, d, settled, beta))
    return summarize(steps, g.num_nodes)


@torch.no_grad()
def certificate(selector, data, margin, beta, n):
    """Assumptions of thm:main on the training star S_n.

    eps is the hinge loss after training. The theorem applies if
    eps < margin and R_1 <= (margin - eps) / h^2 with h = beta / (n - 3).
    """
    eps = hinge(selector(data.x), data, margin).item()
    r1 = selector.r1().item()
    h = beta / (n - 3)
    threshold = (margin - eps) / h**2
    return {
        "eps": eps,
        "r1": r1,
        "threshold": threshold,
        "certified": eps < margin and r1 <= threshold,
    }


@torch.no_grad()
def grid_check(selector, beta, num=200001):
    """Conditions of lem:cond on a fine grid over [0, beta]."""
    t = torch.linspace(0, beta, num, dtype=torch.float64)
    f0 = selector(torch.stack([t, torch.zeros_like(t)], dim=1))
    f1 = selector(torch.stack([t, torch.ones_like(t)], dim=1))
    return {
        "min_slope": (f0.diff().min() / (t[1] - t[0])).item(),
        "monotone": bool((f0.diff() > 0).all()),
        "sep_gap": (f1.min() - f0[-1]).item(),
        "separated": bool(f1.min() > f0[-1]),
    }


@torch.no_grad()
def selection_accuracy(selector, graphs, beta):
    """Fraction of ground-truth (non-terminal) states with u_hat = u_G."""
    correct = total = 0
    for g in graphs:
        X = dijkstra(g, beta)
        n = g.num_nodes
        scores = selector(X[:-1].reshape(-1, 2)).view(n, n)
        u_hat = scores.argmin(dim=1)  # first minimum, as in the model
        u = ((X[1:, :, 1] == 1) & (X[:-1, :, 1] == 0)).double().argmax(dim=1)
        correct += (u_hat == u).sum().item()
        total += n
    return correct / total


def evaluate(model, data, cfg, split="test"):
    """All evaluations of a trained model; data is the training batch."""
    beta = cfg.data.beta
    result = {}
    if hasattr(model, "selector"):
        sel = model.selector
        if cfg.data._target_ == "src.graphs.star":
            result["certificate"] = certificate(
                sel, data, cfg.train.margin, beta, cfg.data.n
            )
        result["grid"] = grid_check(sel, beta)
        result["selection"] = {
            name: selection_accuracy(sel, gs, beta)
            for name, gs in benchmark(beta, split).items()
        }
    if hasattr(model, "mpnn") or not hasattr(model, "selector"):
        bench = benchmark(beta, split)  # models that predict the next state
        result["rollout"] = {
            name: [rollout(model, g, beta) for g in gs] for name, gs in bench.items()
        }
        result["onestep"] = {
            name: [onestep(model, g, beta) for g in gs] for name, gs in bench.items()
        }
    return result
