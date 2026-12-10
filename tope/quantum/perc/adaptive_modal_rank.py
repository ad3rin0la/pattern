"""Smooth bond-wise TT channel activation; fixed parameter dimensions."""
import torch
from torch import nn
from .multimodal_encoder import smoothstep

class ModalRankController(nn.Module):
    def __init__(self,width,rank,bonds=4):
        super().__init__()
        if rank<1 or bonds<1:raise ValueError("invalid rank")
        self.rank=rank;self.bonds=bonds
        self.head=nn.Sequential(nn.Linear(width*bonds*2,width),nn.SiLU(),nn.Linear(width,bonds*max(1,rank-1)))
    def forward(self,x,*,adaptive=True):
        # Bond k sees the two adjacent modalities, with global context.
        pairs=torch.cat((x[:,:-1],x[:,1:]),dim=-1).flatten(1)
        if x.shape[1]!=self.bonds+1:raise ValueError("modality count mismatch")
        if self.rank==1 or not adaptive:return x.new_ones((len(x),self.bonds,self.rank))
        raw=self.head(pairs).reshape(len(x),self.bonds,self.rank-1)
        promotion=smoothstep((raw+1)/2)
        return torch.cat((torch.ones_like(promotion[:,:,:1]),promotion.cumprod(-1)),dim=-1)

def active_rank(gates):
    return (gates.detach()!=0).sum(-1)
