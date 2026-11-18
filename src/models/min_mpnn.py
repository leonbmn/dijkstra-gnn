import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops


def two_layer_mlp(d_in, d_hidden, d_out):
    return nn.Sequential(
        nn.Linear(d_in, d_hidden), nn.ReLU(), nn.Linear(d_hidden, d_out)
    ).double()


class MinMPNNLayer(MessagePassing):

    def __init__(self, hidden, init_scale=None):
        super().__init__(aggr="min")
        self.msg = two_layer_mlp(3, hidden, 1)
        self.upd = two_layer_mlp(4, hidden, 2)

        if init_scale is not None:
            for layer in (*self.msg, *self.upd):
                if isinstance(layer, nn.Linear):
                    # "fan_in": U(0, 2 / fan_in), so that each pre-activation
                    # equals the mean of its inputs in expectation.
                    a = 2 / layer.in_features if init_scale == "fan_in" else init_scale
                    nn.init.uniform_(layer.weight, 0.0, a)

    def forward(self, x, edge_index, edge_attr, active):
        src, dst = edge_index
        active_edges = active[src] | active[dst]
        edge_index, edge_attr = add_self_loops(
            edge_index[:, active_edges],
            edge_attr[active_edges],
            fill_value=0.0,
            num_nodes=x.size(0),
        )
        m = self.propagate(edge_index, x=x, w=edge_attr)
        return self.upd(torch.cat([x, m, active[:, None].double()], dim=1))

    def message(self, x_j, w):
        return self.msg(torch.cat([x_j, w], dim=1))

    def l1(self):
        """(Wittig et al.)"""
        m1, m2, u1, u2 = self.msg[0], self.msg[2], self.upd[0], self.upd[2]
        r = m1.weight.abs().sum() + m2.weight.abs().sum()
        r = r + 2 * (u1.weight.abs().sum() + u2.weight.abs().sum())
        return r + sum(l.bias.abs().sum() for l in (m1, m2, u1, u2))
