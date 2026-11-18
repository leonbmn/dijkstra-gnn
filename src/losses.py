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


def mae(pred, y, weight=1.0):
    w = torch.tensor([1.0, weight], dtype=pred.dtype)
    return ((pred - y).abs() * w).mean()


# Balanced MAE
def mae_bal(pred, data):
    err = (pred - data.y).abs()
    decreased = (data.y[:, 0] != data.x[:, 0]) & ~data.u
    classes = [decreased, data.u, ~decreased & ~data.u]
    return torch.stack([err[c].mean() for c in classes if c.any()]).mean()
