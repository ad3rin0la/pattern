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
    def forward(self,x,*,adaptive=True,enabled=True,compact=False):
        if x.ndim!=3 or x.shape[1:]!=(5,self.width):raise ValueError("invalid modal features")
        if not enabled:
            return self.bias(x[:,0]).squeeze(-1),x.new_ones((len(x),4,1))
        # 1+ latent channels prevent unavailable modalities annihilating
        # all geometry energy; disabled modality is a neutral constant vector.
        v=1+x
        gates=self.rank_controller(x,adaptive=adaptive)
        if compact and len(x):
            # Group cells by exact nonzero prefix ranks. C2 promotion gates
            # have zero first/second derivative at their inactive boundary.
            ranks=(gates.detach()!=0).sum(-1)
            out=x.new_zeros(len(x))
            for row in torch.unique(ranks,dim=0):
                mask=(ranks==row).all(-1);ids=torch.where(mask)[0]
                sizes=[1]+row.tolist()+[1];a=x.new_ones((len(ids),1))
                for i,G in enumerate(self.cores):
                    a=torch.einsum("ba,adi,bd->bi",a,G[:sizes[i],:,:sizes[i+1]],v[ids,i])
                    if i<4:a=a*gates[ids,i,:sizes[i+1]]
                out=out.index_copy(0,ids,a[:,0])
            return out+self.bias(x[:,0]).squeeze(-1),gates
        a=x.new_ones((len(x),1))
        for i,G in enumerate(self.cores):
            a=torch.einsum("ba,adi,bd->bi",a,G,v[:,i])
            if i<4:a=a*gates[:,i]
        return a[:,0]+self.bias(x[:,0]).squeeze(-1),gates
