"""A gated reverse-evidence candidate graph with an optional prior-logit residual."""
import torch
from torch import nn
from train_neural_variants import AttentiveSetMatcher


class ReverseSetNetwork(nn.Module):
    def __init__(self, width=128, residual=True):
        super().__init__()
        self.network=AttentiveSetMatcher(features=272,width=width)
        self.residual=residual
        if residual:
            nn.init.zeros_(self.network.decode[-1].weight)
            nn.init.zeros_(self.network.decode[-1].bias)

    def forward(self, x, valid, prior):
        logits=self.network(x,valid)
        if self.residual:
            p=prior.clamp(1e-6,1-1e-6)
            logits=logits+torch.logit(p)
        return logits
