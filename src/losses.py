import torch


def hinge(scores, data, margin):
    score_u = scores[data.u]
    gaps = scores - score_u[data.batch]
    return (torch.relu(margin - gaps) * ~data.u).sum()


def mae(pred, y):
    return (pred - y).abs().mean()
