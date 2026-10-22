import torch
from torch_geometric.data import Data

from src.data import dijkstra


def relax(g, d, settled, u):
    src, dst = g.edge_index
    w = g.edge_attr[:, 0]
    settled[u] = True
    out = src == u
    d[dst[out]] = torch.minimum(d[dst[out]], d[u] + w[out])


@torch.no_grad()
def rollout(model, g, beta):
    X = dijkstra(g, beta)
    h = X[0].clone()

    d = X[0, :, 0].clone()
    settled = torch.zeros(g.num_nodes, dtype=torch.bool)

    first_deviation = first_invalid = None
    max_abs_err = 0.0
    max_gap = 0.0
    for t in range(g.num_nodes):
        out = model(Data(x=h, edge_index=g.edge_index, edge_attr=g.edge_attr))
        u = int(out["u"].nonzero())
        u_ref = int(((X[t + 1, :, 1] == 1) & (X[t, :, 1] == 0)).nonzero())

        gap = float("inf") if settled[u] else (d[u] - d[~settled].min()).item()
        max_gap = max(max_gap, gap)

        if first_deviation is None and u != u_ref:
            first_deviation = t

        valid = d[u] == d[~settled].min() and not settled[u]
        if first_invalid is None and not valid:
            first_invalid = t

        relax(g, d, settled, u)

        h = out["pred"]
        # max_abs_err = max(max_abs_err, (h - X[t + 1]).abs().max().item())
        max_abs_err = max(max_abs_err, (h[:, 0] - d).abs().max().item())

    return {
        "no_deviation": first_deviation is None,
        "first_deviation": first_deviation,
        "no_invalid": first_invalid is None,
        "first_invalid": first_invalid,
        "max_abs_err": max_abs_err,  # während der Ausführung
        "final_err": (h[:, 0] - X[-1, :, 0]).abs().max().item(),
        "max_gap": max_gap,
    }
