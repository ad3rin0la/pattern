"""Sparse Hasse incidence for explicit cells on atoms or coarse groups."""
import torch
from torch import nn

def hasse_edges(cells,*,require_closed=True):
    """Immediate subset relations in a graded explicit complex."""
    c=tuple(tuple(sorted(x)) for x in cells);idx={s:i for i,s in enumerate(c)}
    if len(idx)!=len(c) or any(not s or len(set(s))!=len(s) for s in c):raise ValueError("invalid cells")
    lo=[];hi=[]
    for j,s in enumerate(c):
        if len(s)<2:continue
        for i in range(len(s)):
            f=s[:i]+s[i+1:]
            if f not in idx:
                if require_closed:raise ValueError("missing face")
                continue
            lo.append(idx[f]);hi.append(j)
    return lo,hi

def tree_incidence(complex):
    nodes=complex.nodes();idx={c.sites:i for i,c in enumerate(nodes)}
    return nodes,[(idx[d.sites],idx[c.sites]) for c in nodes for d in c.children]

class HierarchicalIncidence(nn.Module):
    """Bottom-up then top-down tree propagation with optional Hasse edges.

    A fixed hierarchy gives global receptive field in two sweeps.
    """
    def __init__(self,width):
        super().__init__()
        self.up=nn.Sequential(nn.Linear(width,width),nn.SiLU())
        self.down=nn.Sequential(nn.Linear(width,width),nn.SiLU())
        self.face=nn.Linear(width,width,bias=False)
    def forward(self,h,complex):
        if h.ndim!=2 or len(h)!=complex.natoms:raise ValueError("invalid site features")
        state={}
        def up(c):
            if c.children:
                x=sum(len(d.sites)*up(d) for d in c.children)/len(c.sites)
            else:x=h[list(c.sites)].mean(0)
            state[c.sites]=x+self.up(x)
            return state[c.sites]
        up(complex.root);out=torch.zeros_like(h)
        def down(c,parent):
            nonlocal out
            x=state[c.sites]+self.down(parent)
            if c.children:
                for d in c.children:down(d,x)
            else:
                ids=torch.tensor(c.sites,device=h.device)
                out=out.index_add(0,ids,x.expand(len(ids),-1))
            state[c.sites]=x
        down(complex.root,torch.zeros_like(state[complex.root.sites]))
        return h+out,state
    def propagate_faces(self,features,cells):
        lo,hi=hasse_edges(cells)
        a=torch.tensor(lo,device=features.device,dtype=torch.long);b=torch.tensor(hi,device=features.device,dtype=torch.long)
        if len(features)!=len(cells):raise ValueError("cell features mismatch")
        u=features+torch.zeros_like(features).index_add(0,b,self.face(features[a]))
        return u+torch.zeros_like(u).index_add(0,a,self.face(u[b]))
