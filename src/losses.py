import torch


def hinge(scores, data, margin):
    score_u = scores[data.u]
    gaps = scores - score_u[data.batch]
    return (torch.relu(margin - gaps) * ~data.u).sum()


def mae(pred, y, weight=1.0):
    w = torch.tensor([1.0, weight], dtype=pred.dtype)
    return ((pred - y).abs() * w).mean()


# Balanced MAE
def mae_bal(pred, data):
    err = (pred - data.y).abs()
    decreased = (data.y[:, 0] != data.x[:, 0]) & ~data.u
    classes = [decreased, data.u, ~decreased & ~data.u]
    return torch.stack([err[c].mean() for c in classes if c.any()]).mean()
