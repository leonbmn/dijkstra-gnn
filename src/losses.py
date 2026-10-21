import torch


def hinge(scores, data, margin):
    score_u = scores[data.u]
    gaps = scores - score_u[data.batch]
    return (torch.relu(margin - gaps) * ~data.u).sum()


def mae(pred, y, weight=1.0):
    w = torch.tensor([1.0, weight], dtype=pred.dtype)
    return ((pred - y).abs() * w).mean()
