"""General differentiable atom/cell geometry and modality encoders."""
from itertools import combinations
import torch
from torch import nn
from .electronic_cochains import MODALITIES,FEATURE_DIM
from .sparse_cells import neighbor_pairs,displacement

def smoothstep(x):
    u=x.clamp(0,1);return u**3*(10-15*u+6*u*u)

def candidate_cells(n,order=3):
    if not 2<=order<=6 or n<1:raise ValueError("invalid candidate dimensions")
    return tuple(c for k in range(2,min(n,order)+1) for c in combinations(range(n),k))

class MultimodalEncoder(nn.Module):
    """Geometry-predicted modalities are differentiable at inference.

    Optional provider(R) returns actual differentiable atom observables.
    Precomputed electronic labels belong in auxiliary supervision only.
    """
    def __init__(self,width=24,r_on=4.,r_off=5.):
        super().__init__()
        if not 0<=r_on<r_off:raise ValueError("invalid cutoff")
        self.width=width;self.r_on=r_on;self.r_off=r_off
        self.atom=nn.Embedding(119,width)
        self.state=nn.Linear(2,width)
        self.radial=nn.Sequential(nn.Linear(4,width),nn.SiLU(),nn.Linear(width,width))
        self.predict=nn.ModuleDict({m:nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,FEATURE_DIM)) for m in MODALITIES})
        self.rich_predict=nn.ModuleDict({m:nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,4)) for m in ("pair_rdm","entanglement")})
        self.rich_encode=nn.ModuleDict({m:nn.Linear(4,width,bias=False) for m in ("pair_rdm","entanglement")})
        self.encode=nn.ModuleDict({m:nn.Sequential(nn.Linear(FEATURE_DIM,width),nn.SiLU(),nn.Linear(width,width)) for m in MODALITIES})
    def forward(self,z,R,cells,*,charge=0,spin=0,provider=None,enabled=MODALITIES,cell=None,return_atom_features=False):
        if z.dtype!=torch.long or z.ndim!=1 or not len(z) or R.shape!=(len(z),3) or ((z<1)|(z>118)).any():raise ValueError("invalid atoms")
        h=self.atom(z)+self.state(R.new_tensor([charge,spin]))
        edges=neighbor_pairs(R,self.r_off,cell=cell)
        i,j=edges.T
        d=displacement(R[i]-R[j],cell).square().sum(-1)
        cut=1-smoothstep((d-self.r_on**2)/(self.r_off**2-self.r_on**2))
        rbf=torch.exp(-d[...,None]/R.new_tensor([.5,2.,8.,32.]))
        msg=self.radial(rbf)*cut[...,None]
        h=h+torch.zeros_like(h).index_add(0,i,msg).index_add(0,j,msg)
        predicted={m:self.predict[m](h) for m in MODALITIES}
        predicted.update({m:head(h) for m,head in self.rich_predict.items()})
        supplied={} if provider is None else provider(R)
        if set(supplied)-set(predicted):raise ValueError("unknown modality")
        modalities={}
        for m in MODALITIES:
            if m not in enabled:continue
            v=supplied.get(m,predicted[m])
            if v.shape!=(len(z),FEATURE_DIM) or not torch.isfinite(v).all():raise ValueError("invalid modality shape")
            if m in supplied and R.requires_grad and not v.requires_grad:
                raise ValueError("external modalities must be differentiable; use static metadata or auxiliary labels separately")
            modalities[m]=self.encode[m](v)
        if "correlation" in modalities:
            for m,head in self.rich_encode.items():
                v=supplied.get(m,predicted[m])
                if v.shape!=(len(z),4) or not torch.isfinite(v).all():raise ValueError("invalid rich modality")
                if m in supplied and R.requires_grad and not v.requires_grad:raise ValueError("rich modalities require response derivatives")
                modalities["correlation"]=modalities["correlation"]+head(v)
        rows=[];weights=[]
        seen=set()
        for c in cells:
            c=tuple(sorted(c.sites if hasattr(c,"sites") else c))
            if len(c)<2 or len(set(c))!=len(c) or c in seen or min(c)<0 or max(c)>=len(z):raise ValueError("invalid cell")
            seen.add(c)
            i,j=torch.triu_indices(len(c),len(c),1,device=R.device)
            idx=torch.tensor(c,device=R.device)
            d2=displacement(R[idx[i]]-R[idx[j]],cell).square().sum(-1)
            w=(1-smoothstep((d2-self.r_on**2)/(self.r_off**2-self.r_on**2))).prod()
            geo=h[idx].mean(0)+self.radial(torch.exp(-d2[...,None]/R.new_tensor([.5,2.,8.,32.])).mean(0))
            rows.append(torch.stack([geo]+[modalities[m][idx].mean(0) if m in modalities else torch.zeros_like(geo) for m in MODALITIES]))
            weights.append(w)
        result=(h,torch.stack(rows) if rows else h.new_zeros((0,5,self.width)),torch.stack(weights) if weights else h.new_zeros(0),predicted)
        if return_atom_features:
            return (*result,torch.stack([h]+[modalities.get(m,torch.zeros_like(h)) for m in MODALITIES],dim=1))
        return result
