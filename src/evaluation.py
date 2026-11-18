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


@torch.no_grad()
def rollout(model, g, beta):
    """Free execution of the model from the initial state.

    A reference Dijkstra follows the model's choices, so that every step is
    judged on its own: a step is correct if the chosen vertex is unsettled and
    has minimum tentative distance in the reference state.
    """
    X = dijkstra(g, beta)
    h = X[0].clone()
    d = X[0, :, 0].clone()
    settled = torch.zeros(g.num_nodes, dtype=torch.bool)

    correct = 0
    max_gap = max_err = 0.0
    for _ in range(g.num_nodes):
        out = model(Data(x=h, edge_index=g.edge_index, edge_attr=g.edge_attr))
        u = int(out["u"].nonzero())
        gap = float("inf") if settled[u] else (d[u] - d[~settled].min()).item()
        correct += gap == 0
        max_gap = max(max_gap, gap)
        relax(g, d, settled, u)
        h = out["pred"]
        max_err = max(max_err, (h[:, 0] - d).abs().max().item())

    return {
        "correct_steps": correct / g.num_nodes,
        "max_gap": max_gap,  # tolerant metric: max_gap <= tau
        "max_err": max_err / beta,  # distance error relative to beta
        "final_err": (h[:, 0] - X[-1, :, 0]).abs().max().item() / beta,
    }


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
    if hasattr(model, "mpnn"):  # full model: free execution
        result["rollout"] = {
            name: [rollout(model, g, beta) for g in gs]
            for name, gs in benchmark(beta, split).items()
        }
    return result
