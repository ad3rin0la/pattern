"""Tensor-train scalar fusion on five physical modality axes."""
import torch
from torch import nn
from .adaptive_modal_rank import ModalRankController


class CrossModalCCANN(nn.Module):
    """Rank-controlled typed incidence messages across physical modalities.

    Each pair has a fixed low-rank map U diag(g) V and reverse transpose.
    Gates see both modal features. All projections are computed densely
    here; compact contraction applies to the subsequent TT only.
    """
    edges=((0,1),(1,2),(0,2),(1,3),(0,4),(3,4))
    def __init__(self,width,rank):
        super().__init__()
        self.rank=rank
        self.left=nn.Parameter(torch.randn(len(self.edges),width,rank)/width**.5)
        self.right=nn.Parameter(torch.randn(len(self.edges),width,rank)/width**.5)
        self.gate=nn.Sequential(nn.Linear(2*width,width),nn.SiLU(),nn.Linear(width,max(1,rank-1)))
        self.edge_scale=nn.Parameter(torch.full((len(self.edges),),.1))
    def forward(self,x,*,adaptive=True):
        from .multimodal_encoder import smoothstep
        msgs=[torch.zeros_like(x[:,0]) for _ in range(5)];gates=[]
        for k,(i,j) in enumerate(self.edges):
            if adaptive and self.rank>1:
                raw=self.gate(torch.cat((x[:,i],x[:,j]),-1))
                a=smoothstep((raw+1)/2).cumprod(-1)
                g=torch.cat((torch.ones_like(a[:,:1]),a),-1)
            else:g=x.new_ones((len(x),self.rank))
            L,R=self.left[k],self.right[k]
            # incidence push-forward in both directions on scalar fibers.
            msgs[j]=msgs[j]+self.edge_scale[k]*((x[:,i]@L)*g)@R.T
            msgs[i]=msgs[i]+self.edge_scale[k]*((x[:,j]@R)*g)@L.T
            gates.append(g)
        return x+torch.stack(msgs,dim=1),torch.stack(gates,dim=1)

class TensorModalFusion(nn.Module):
    def __init__(self,width=24,rank=8):
        super().__init__()
        self.width=width;self.rank=rank
        rs=[1]+[rank]*4+[1]
        self.cores=nn.ParameterList([nn.Parameter(torch.randn(rs[i],width,rs[i+1])/(width*rs[i])**.5) for i in range(5)])
        self.rank_controller=ModalRankController(width,rank)
        self.cross_modal=CrossModalCCANN(width,rank)
        self.bias=nn.Linear(width,1)
    def forward(self,x,*,adaptive=True,enabled=True,compact=False):
        if x.ndim!=3 or x.shape[1:]!=(5,self.width):raise ValueError("invalid modal features")
        if not enabled:
            return self.bias(x[:,0]).squeeze(-1),x.new_ones((len(x),4,1))
        # 1+ latent channels prevent unavailable modalities annihilating
        # all geometry energy; disabled modality is a neutral constant vector.
        x,pair_gates=self.cross_modal(x,adaptive=adaptive)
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
            return out+self.bias(x[:,0]).squeeze(-1),torch.cat((gates,pair_gates),dim=1)
        a=x.new_ones((len(x),1))
        for i,G in enumerate(self.cores):
            a=torch.einsum("ba,adi,bd->bi",a,G,v[:,i])
            if i<4:a=a*gates[:,i]
        return a[:,0]+self.bias(x[:,0]).squeeze(-1),torch.cat((gates,pair_gates),dim=1)
