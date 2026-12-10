"""Tensor-train scalar fusion on five physical modality axes."""
import torch
from torch import nn
from .adaptive_modal_rank import ModalRankController

class TensorModalFusion(nn.Module):
    def __init__(self,width=24,rank=8):
        super().__init__()
        self.width=width;self.rank=rank
        rs=[1]+[rank]*4+[1]
        self.cores=nn.ParameterList([nn.Parameter(torch.randn(rs[i],width,rs[i+1])/(width*rs[i])**.5) for i in range(5)])
        self.rank_controller=ModalRankController(width,rank)
        self.bias=nn.Linear(width,1)
    def forward(self,x,*,adaptive=True,enabled=True):
        if x.ndim!=3 or x.shape[1:]!=(5,self.width):raise ValueError("invalid modal features")
        if not enabled:
            return self.bias(x[:,0]).squeeze(-1),x.new_ones((len(x),4,1))
        # 1+ latent channels prevent unavailable modalities annihilating
        # all geometry energy; disabled modality is a neutral constant vector.
        v=1+x
        gates=self.rank_controller(x,adaptive=adaptive)
        a=x.new_ones((len(x),1))
        for i,G in enumerate(self.cores):
            a=torch.einsum("ba,adi,bd->bi",a,G,v[:,i])
            if i<4:a=a*gates[:,i]
        return a[:,0]+self.bias(x[:,0]).squeeze(-1),gates
