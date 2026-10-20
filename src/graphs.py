import random

import networkx as nx
import torch
from torch_geometric.data import Data
from torch_geometric.utils import from_networkx, to_undirected


def star(beta, n):
    h = beta / n
    leaves = torch.arange(1, n + 2)
    edge_index = torch.stack([torch.zeros_like(leaves), leaves])
    w = torch.arange(n + 1, dtype=torch.float64)[:, None] * h
    edge_index, w = to_undirected(edge_index, w)
    return Data(edge_index=edge_index, edge_attr=w, num_nodes=n + 2, source=0)


def to_data(g, rng):
    nx.set_edge_attributes(g, {e: rng.uniform(0.01, 1) for e in g.edges()}, "w")
    g = from_networkx(g, group_edge_attrs=["w"])
    return Data(
        edge_index=g.edge_index,
        edge_attr=g.edge_attr.double(),
        num_nodes=g.num_nodes,
        source=0,
    )


def erdos_renyi(n, degree, seed, connected=False):
    rng = random.Random(seed)
    g = nx.fast_gnp_random_graph(n, degree / (n - 1), seed=rng)
    if connected:
        while not nx.is_connected(g):
            g = nx.fast_gnp_random_graph(n, degree / (n - 1), seed=rng)
    return to_data(g, rng)


def watts_strogatz(n, k, p, seed):
    rng = random.Random(seed)
    g = nx.connected_watts_strogatz_graph(n, k, p, seed=rng)
    return to_data(g, rng)
