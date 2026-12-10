"""Finite-system scalar-fiber CCANN energy model; no fitted parameters supplied."""
from dataclasses import dataclass
import torch
from torch import nn
from .layers import QCCANN


@dataclass(frozen=True)
class PhysicalCell:
    sites: tuple
    kind: int = 0

    def __post_init__(self):
        s=tuple(sorted(self.sites))
        if len(s)<2 or len(set(s))!=len(s) or s[0]<0 or self.kind<0:
            raise ValueError("invalid cell")
        object.__setattr__(self,"sites",s)


class PhysicalCCANN(nn.Module):
    """Permutation and rigid-motion invariant energy, with smooth expert routing.

    Candidate cells must be complete for the chosen cutoff. Nonperiodic
    positions in angstrom; energies in eV after training. No implicit long
    range electrostatics. Fidelity IDs refer to separately defined references.
    """
    def __init__(self,width=32,kinds=8,fidelities=4,experts=4,r_on=4.,r_off=5.):
        super().__init__()
        if min(width,kinds,fidelities,experts)<1 or not 0<=r_on<r_off:
            raise ValueError("invalid dimensions or cutoff")
        self.r_on,self.r_off=r_on,r_off
        self.atoms=nn.Embedding(119,width)
        self.kinds=nn.Embedding(kinds,width)
        self.fidelity=nn.Embedding(fidelities,width)
        self.context=nn.Linear(2,width)
        self.geometry=nn.Sequential(nn.Linear(2,width),nn.SiLU(),nn.Linear(width,width))
        self.up=QCCANN(width,width,attention=True,dtype=torch.float32)
        self.down=QCCANN(width,width,attention=True,dtype=torch.float32)
        self.router=nn.Linear(width,experts)
        self.experts=nn.ModuleList(nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1)) for _ in range(experts))
        self.atomic=nn.Linear(width,1)

    def forward(self,z,positions,cells,*,fidelity=0,charge=0.,spin=0.,baseline=None,cell=None):
        from .sparse_cells import displacement
        if z.ndim!=1 or not len(z) or positions.shape!=(len(z),3) or z.dtype!=torch.long or torch.any((z<1)|(z>118)):
            raise ValueError("expected atomic numbers and (N,3) positions")
        if not 0<=fidelity<self.fidelity.num_embeddings:
            raise ValueError("invalid fidelity")
        h=self.atoms(z)+self.fidelity.weight[fidelity]
        h=h+self.context(h.new_tensor([charge,spin]))
        src,dst,seeds,weights=[],[],[],[]
        seen=set()
        for k,c in enumerate(cells):
            if c.sites[-1]>=len(z) or c.kind>=self.kinds.num_embeddings or (c.sites,c.kind) in seen:
                raise ValueError("invalid or duplicate cell")
            seen.add((c.sites,c.kind))
            idx=list(c.sites); xyz=positions[idx]
            ij=torch.triu_indices(len(idx),len(idx),1,device=z.device)
            r2=displacement(xyz[ij[0]]-xyz[ij[1]],cell).square().sum(-1)
            x=((r2-self.r_on**2)/(self.r_off**2-self.r_on**2)).clamp(0,1)
            weights.append((1-x**3*(10-15*x+6*x*x)).prod().to(h.dtype))
            geo=torch.stack((r2.mean(),r2.square().mean())).to(h.dtype)
            seeds.append(h[idx].mean(0)+self.kinds.weight[c.kind]+self.geometry(geo))
            src.extend(idx);dst.extend([k]*len(idx))
        energy=positions.sum()*0
        if seeds:
            s=torch.tensor(src,device=z.device); t=torch.tensor(dst,device=z.device)
            v=torch.stack(seeds); w=torch.stack(weights)
            maps=h.new_ones((len(s),1,1))
            v=v+self.up(h[:,None],s,t,maps,v[:,None])[:,0]
            h=h+self.down(v[:,None],t,s,maps,h[:,None],weights=w[t])[:,0]
            energy=energy+(w*(self.router(v).softmax(-1)*torch.cat([f(v) for f in self.experts],-1)).sum(-1)).sum()
        energy=energy+self.atomic(h).sum()
        return energy if baseline is None else energy+baseline(positions)

    def energy_forces(self,z,positions,cells,*,create_graph=False,**kwargs):
        if not positions.requires_grad: positions=positions.detach().requires_grad_(True)
        e=self(z,positions,cells,**kwargs)
        f=-torch.autograd.grad(e,positions,create_graph=create_graph)[0]
        return e,f


def pair_candidates(n):
    return tuple(PhysicalCell((i,j)) for i in range(n) for j in range(i+1,n))
