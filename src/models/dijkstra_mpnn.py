import torch
import torch.nn as nn
from torch_geometric.utils import scatter

from src.models.min_mpnn import MinMPNNLayer
from src.models.selector import Selector


def argmin_mask(scores, batch):
    n = scores.size(0)
    min_per_graph = scatter(scores, batch, reduce="min")
    candidates = torch.where(scores == min_per_graph[batch], torch.arange(n), n)
    first = scatter(candidates, batch, reduce="min")
    mask = torch.zeros(n, dtype=torch.bool)
    mask[first] = True
    return mask


class DijkstraMPNN(nn.Module):

    def __init__(self, width, init_scale=None):
        super().__init__()
        self.selector = Selector(width)
        self.mpnn = MinMPNNLayer(width, init_scale)

    def forward(self, data, u=None):
        scores = self.selector(data.x)
        if u is None:
            batch = (
                data.batch
                if data.batch is not None
                else torch.zeros_like(scores, dtype=torch.long)
            )
            u = argmin_mask(scores.detach(), batch)
        pred = self.mpnn(data.x, data.edge_index, data.edge_attr, active=u)
        return {"pred": pred, "scores": scores, "u": u}

    def reg(self):
        return {
            "r1": self.selector.r1(),
            "r2": self.selector.r2(),
            "l1": self.mpnn.l1(),
        }
