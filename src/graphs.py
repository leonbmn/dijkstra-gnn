import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected


def star(beta, n):
    h = beta / n
    leaves = torch.arange(1, n + 2)
    edge_index = torch.stack([torch.zeros_like(leaves), leaves])
    w = torch.arange(n + 1, dtype=torch.float64)[:, None] * h
    edge_index, w = to_undirected(edge_index, w)
    return Data(edge_index=edge_index, edge_attr=w, num_nodes=n + 2, source=0)
