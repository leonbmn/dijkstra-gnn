import random

import networkx as nx
import torch
from torch_geometric.data import Data
from torch_geometric.utils import from_networkx, to_undirected


def star(beta, n):
    """Star graph S_n (def:star) with n vertices.

    The center v_0 is the source. The leaves v_1, ..., v_{n-2} have edge
    weights 0, h, ..., beta with h = beta / (n - 3), and the second leaf
    v_{n-1} has weight beta.
    """
    assert n >= 4
    leaves = torch.arange(1, n)
    edge_index = torch.stack([torch.zeros_like(leaves), leaves])
    w = torch.cat([
        torch.linspace(0, beta, n - 2, dtype=torch.float64),
        torch.tensor([beta], dtype=torch.float64),
    ])
    edge_index, w = to_undirected(edge_index, w[:, None])
    return Data(edge_index=edge_index, edge_attr=w, num_nodes=n, source=0)


def to_data(g, rng):
    nx.set_edge_attributes(g, {e: rng.uniform(0.01, 1) for e in g.edges()}, "w")
    g = from_networkx(g, group_edge_attrs=["w"])
    return Data(
        edge_index=g.edge_index,
        edge_attr=g.edge_attr.double(),
        num_nodes=g.num_nodes,
        source=0,
    )


def erdos_renyi(n, degree, seed):
    """Erdős–Rényi graph with p = degree / n (as in Wittig et al.),
    restricted to its largest connected component.

    The vertices of the component are relabeled 0, 1, ... in their original
    order, so the source 0 is its vertex of smallest original index.
    """
    rng = random.Random(seed)
    g = nx.fast_gnp_random_graph(n, degree / n, seed=rng)
    component = max(nx.connected_components(g), key=len)
    g = nx.convert_node_labels_to_integers(g.subgraph(sorted(component)), ordering="sorted")
    return to_data(g, rng)


def watts_strogatz(n, k, p, seed):
    rng = random.Random(seed)
    g = nx.connected_watts_strogatz_graph(n, k, p, seed=rng)
    return to_data(g, rng)


def er_train(beta, sizes, num, degree, seed):
    """Training set of num Erdős–Rényi graphs whose sizes cycle through
    sizes (as in Ibarz et al.), with seeds seed, seed + 1, ... disjoint from
    the evaluation graphs. beta is unused (the targets are computed later)."""
    return [erdos_renyi(sizes[i % len(sizes)], degree, seed + i) for i in range(num)]
