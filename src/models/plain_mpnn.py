import torch
import torch.nn as nn

from src.models.min_mpnn import MinMPNNLayer


class PlainMPNN(nn.Module):
    """Baseline: the message-passing layer of DijkstraMPNN without selector.

    Every vertex is active, so the layer acts on the entire graph as a
    standard MPNN layer (sec:mpnn); the constant flag only shifts the first
    bias of the update function. The selection is decoded from the predicted
    settled flags in the evaluation.
    """

    def __init__(self, width, init_scale=None):
        super().__init__()
        self.mpnn = MinMPNNLayer(width, init_scale)

    def forward(self, data, u=None):
        active = torch.ones(data.num_nodes, dtype=torch.bool)
        return {"pred": self.mpnn(data.x, data.edge_index, data.edge_attr, active)}

    def reg(self):
        return {"l1": self.mpnn.l1()}
