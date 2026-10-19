import torch
from torch_geometric.data import Data


def dijkstra(g, beta):
    n = g.num_nodes
    src, dst = g.edge_index
    w = g.edge_attr[:, 0]
    d = torch.full((n,), float(beta), dtype=torch.float64)
    d[g.source] = 0.0
    settled = torch.zeros(n, dtype=torch.bool)
    X = [torch.stack([d, settled.double()], dim=1)]
    for _ in range(n):
        u = int(torch.argmin(torch.where(settled, torch.inf, d)))
        settled[u] = True
        incident = src == u
        d[dst[incident]] = torch.minimum(d[dst[incident]], d[u] + w[incident])
        X.append(torch.stack([d, settled.double()], dim=1))
    return torch.stack(X)


def tf_data(graphs, beta):
    data = []
    for g in graphs:
        X = dijkstra(g, beta)
        for t in range(g.num_nodes):
            u = (X[t + 1, :, 1] == 1) & (X[t, :, 1] == 0)
            data.append(
                Data(
                    x=X[t],
                    y=X[t + 1],
                    u=u,
                    edge_index=g.edge_index,
                    edge_attr=g.edge_attr,
                )
            )
    return data
