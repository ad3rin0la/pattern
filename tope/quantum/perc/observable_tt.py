"""Permutation-symmetric tensor-train cells with independent smooth bond masks.

Unlike a symmetric CP product, general TT cores can mix internal ranks.
The explicit cell symmetrization is subset DP (k<=6), not k! permutations.
"""
import math
import torch
from torch import nn

def symmetric_tt_cell(cores,gate):
    """cores[j]: [batch, k sites, left rank, right rank].
    gate: [rank] or [batch,rank], shared prefix cap on each internal bond.
    Returns mean over distinct slot assignments. All gradients retained.
    """
    k=len(cores)
    if not 2<=k<=6:raise ValueError("TT cell order cap six")
    batch=cores[0].shape[0]
    if cores[0].shape[2]!=1 or cores[-1].shape[-1]!=1:raise ValueError("open TT boundaries required")
    if any(c.ndim!=4 or c.shape[:2]!=(batch,k) for c in cores):raise ValueError("invalid TT cores")
    state={0:cores[0].new_ones(batch,1)}
    for j,c in enumerate(cores):
        nxt={}
        for mask,v in state.items():
            for i in range(k):
                if mask&(1<<i):continue
                q=torch.einsum("bl,blr->br",v,c[:,i])
                if j<k-1:q=q*gate
                dest=mask|(1<<i);nxt[dest]=nxt.get(dest,0)+q
        state=nxt
    return state[(1<<k)-1].squeeze(-1)/math.factorial(k)

class TensorTrainCellHead(nn.Module):
    def __init__(self,width,order,rank):
        super().__init__();self.rank=rank;self.order=order
        self.cores=nn.ModuleList(nn.Linear(width,(1 if j==0 else rank)*(1 if j==order-1 else rank)) for j in range(order))
        self.geometry=nn.Sequential(nn.Linear(2*width+4,width),nn.SiLU(),nn.Linear(width,1))
    def forward(self,h,geo,gate):
        batch,k,width=h.shape
        if k!=self.order:raise ValueError("invalid TT cell order")
        cores=[]
        for j,layer in enumerate(self.cores):
            l=1 if j==0 else self.rank;r=1 if j==k-1 else self.rank
            # Normalize internal maps to prevent order-dependent norm growth.
            cores.append(torch.tanh(layer(h)).reshape(batch,k,l,r)/math.sqrt(l))
        return symmetric_tt_cell(cores,gate)*self.geometry(geo).squeeze(-1)
