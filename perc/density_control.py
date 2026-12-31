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

    def train_rank_step(self,optimizer):
        """Learn relative refinement utilities with pairwise ranking loss.

        Compare measured utility, expressed in residual reduction per
        retained parameter. Ignore exact ties and retain a small regression
        term on normalized log utility to constrain the score magnitude.
        """
        if len(self.replay)<2:
            raise ValueError("at least two observations required")
        p=next(self.parameters())
        x=torch.stack([v[0] for v in self.replay]).to(p)
        utility=p.new_tensor([v[1] for v in self.replay])
        target=torch.log1p(utility/utility.max().clamp_min(1e-15)*100)
        diff=target[:,None]-target[None,:]
        mask=diff.abs()>1e-8
        optimizer.zero_grad(set_to_none=True)
        prediction=self(x)
        error=(prediction-target).square().mean()
        if mask.any():
            margin=prediction[:,None]-prediction[None,:]
            loss=torch.nn.functional.softplus(-diff[mask].sign()*margin[mask]).mean()+.02*error
        else:
            loss=error
        loss.backward()
        optimizer.step()
        self.updates.add_(1)
        return float(loss.detach())


class BoundAwareRefinement(LearnedRefinement):
    """Predict admissible residual reduction per channel and weight it globally.

    The target is a fraction in [0,1], with zero for rejected proposals.
    The derivative of the recursive reconstruction bound is supplied by
    the current hierarchy. Learning adjusts a robust physics-based score.
    """
    @torch.no_grad()
    def score_bound(self,cell,fit,channels,sensitivity):
        if int(self.updates):
            effectiveness=float(torch.sigmoid(self(self.features(cell,fit,channels))))
        else:
            effectiveness=1.
        return fit.residual*sensitivity*(.5+.5*effectiveness)

    @torch.no_grad()
    def observe(self,cell,before,after,channels,cost):
        added=max(1,after.rank-before.rank)
        utility=max(0.,min(1.,(before.residual-after.residual)/
                          max(before.residual,1e-30)/added))
        self.replay.append((self.features(cell,before,channels).detach().cpu(),utility))

    def train_rank_step(self,optimizer):
        if not self.replay:
            raise ValueError("no refinement observations")
        p=next(self.parameters())
        x=torch.stack([v[0] for v in self.replay]).to(p)
        y=p.new_tensor([v[1] for v in self.replay])
        optimizer.zero_grad(set_to_none=True)
        loss=torch.nn.functional.binary_cross_entropy_with_logits(self(x),y)
        loss.backward()
        optimizer.step()
        self.updates.add_(1)
        return float(loss.detach())
