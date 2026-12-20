"""Trainable bounded refinement policy. Physical residuals remain authoritative."""
from collections import deque
import math
import torch
from torch import nn


class LearnedRefinement(nn.Module):
    """Rank refinement priority learned from observed residual reduction.

    The replay buffer stores scalar features and utility, never wavefunctions.
    Training and discrete scheduling happen outside the physical force graph.
    """
    def __init__(self,hidden=16,replay_capacity=256):
        super().__init__()
        if min(hidden,replay_capacity)<1:
            raise ValueError("positive controller controls required")
        self.network=nn.Sequential(nn.Linear(4,hidden),nn.Tanh(),nn.Linear(hidden,1)).double()
        self.replay=deque(maxlen=replay_capacity)
        self.register_buffer("updates",torch.zeros((),dtype=torch.long))

    def features(self,cell,fit,channels):
        p=next(self.parameters())
        return p.new_tensor([math.log1p(fit.residual),fit.rank/channels,
                             math.log1p(cell.stop-cell.start),float(cell.depth)])

    def forward(self,x):
        return self.network(x).squeeze(-1)

    @torch.no_grad()
    def score(self,cell,fit,channels):
        # Until trained, prioritize the measured residual.
        if not int(self.updates):
            return fit.residual
        return float(self(self.features(cell,fit,channels)))

    @torch.no_grad()
    def observe(self,cell,before,after,channels,cost):
        if not math.isfinite(cost) or cost<=0:
            raise ValueError("positive finite work proxy required")
        utility=max(0.,before.residual-after.residual)/cost
        self.replay.append((self.features(cell,before,channels).detach().cpu(),utility))

    def train_step(self,optimizer):
        """Supervise the policy with observed improvement per added parameter."""
        if not self.replay:
            raise ValueError("no refinement observations")
        p=next(self.parameters())
        x=torch.stack([v[0] for v in self.replay]).to(p)
        y=p.new_tensor([v[1] for v in self.replay])
        optimizer.zero_grad(set_to_none=True)
        loss=(self(x)-y).square().mean()
        loss.backward()
        optimizer.step()
        self.updates.add_(1)
        return float(loss.detach())
