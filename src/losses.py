import torch


def hinge(scores, data, margin):
    """Hinge loss (def:hinge), summed over all states in the batch.

    Vertices whose attribute equals that of the selected vertex u_t are
    excluded; this includes u_t itself.
    """
    score_u = scores[data.u][data.batch]
    x_u = data.x[data.u][data.batch]
    mask = (data.x != x_u).any(dim=-1)
    return (torch.relu(margin - (scores - score_u)) * mask).sum()


def mae(pred, y):
    """Mean absolute error over all vertices and both attribute components."""
    return (pred - y).abs().mean()
