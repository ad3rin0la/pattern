"""Smooth order and tensor-rank promotion in fixed geometry charts."""
import torch
from torch import nn
from .multimodal_encoder import smoothstep

class ModalResolution(nn.Module):
    def __init__(self,width,base_order=2):
        super().__init__()
        self.base_order=base_order
        self.score=nn.Sequential(nn.Linear(5*width,width),nn.SiLU(),nn.Linear(width,1))
    def forward(self,x,cells,*,adaptive=True):
        if not len(cells):return x.new_zeros(0)
        size=x.new_tensor([len(c.sites if hasattr(c,"sites") else c) for c in cells])
        if not adaptive:return torch.ones_like(size)
        gate=smoothstep((self.score(x.flatten(1)).squeeze(-1)+1)/2)
        return torch.where(size<=self.base_order,torch.ones_like(gate),gate**(size-self.base_order))

def activity_proxy(order_weights,rank_gates,cutoff):
    """Differentiable effective activity, not observed operation count."""
    if not len(order_weights):return cutoff.sum()*0
    return (cutoff*order_weights*(1+rank_gates.sum((-1,-2)))).sum()
