import torch.nn as nn


class Selector(nn.Module):
    def __init__(self, width, softplus_beta=1.0):
        super().__init__()
        self.fc1 = nn.Linear(2, width)
        self.fc2 = nn.Linear(width, 1, bias=False)
        self.act = nn.Softplus(beta=softplus_beta)
        self.softplus_beta = softplus_beta
        self.double()

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x))).squeeze(-1)

    def r1(self):
        sup = self.softplus_beta / 4
        v = self.fc2.weight.view(-1)
        w = self.fc1.weight[:, 0]
        return sup * (v.abs() * w.pow(2)).sum()

    def r2(self):
        sup = self.softplus_beta / 4
        v = self.fc2.weight.view(-1)
        w = self.fc1.weight[:, 1]
        return sup * (v.abs() * w.pow(2)).sum()


class SelectorModel(nn.Module):

    def __init__(self, width):
        super().__init__()
        self.selector = Selector(width)

    def forward(self, data, u=None):
        return {"scores": self.selector(data.x)}

    def reg(self):
        return {"r1": self.selector.r1(), "r2": self.selector.r2()}
