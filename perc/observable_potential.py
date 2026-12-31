"""Observable-specific adaptive conservative fragment/atom potential.

Finite explicit cells (orders 2..6), factorized channel ranks; rank is a
CP channel budget, not the TT rank measured in prior snapshot audits.
All energy and force-driven channels enter ONE scalar potential.
Directional electric responses are derivatives of that potential.
Equal-time spin cumulants are separately supervised observables, not
identified with magnetic-field energy derivatives.
"""
import math
from itertools import combinations
import torch
from torch import nn
from .multimodal_encoder import smoothstep
from .sparse_cells import displacement

CHANNELS=("energy","force","spin","response1","response2","response3","response4")
DEFAULT_CAPS=dict(energy=(6,8),force=(6,8),spin=(6,16),
                  response1=(4,8),response2=(6,8),response3=(4,8),response4=(6,8))

class ObservableResolution(nn.Module):
    """Independent per-order CP rank gates. Fixed maximum shapes.

    Smooth prefix gates, no discrete runtime rank switches. Costs are
    active-channel proxies, not demonstrated savings in allocated FLOPs.
    """
    def __init__(self,width,order,rank):
        super().__init__();self.order=order;self.rank=rank
        self.score=nn.Linear(width,(order-1)*(rank+1))
        nn.init.zeros_(self.score.weight);nn.init.constant_(self.score.bias,.65)
    def forward(self,h,adaptive=True,cap=None):
        a=self.score(h).reshape(self.order-1,self.rank+1)
        if adaptive:
            o=smoothstep((a[:,0]+1)/2)
            g=smoothstep((a[:,1:]+1)/2)
            g=torch.cat((torch.ones_like(g[:,:1]),g[:,1:].cumprod(-1)),dim=-1)
        else:o=torch.ones_like(a[:,0]);g=torch.ones_like(a[:,1:])
        if cap is not None:
            k,r=cap
            if not 1<=k<=self.order or not 1<=r<=self.rank:raise ValueError("cap outside chart")
            o=o*(torch.arange(2,self.order+1,device=h.device)<=k)
            g=g*(torch.arange(self.rank,device=h.device)<r)
        return o,g

class ObservableHead(nn.Module):
    def __init__(self,width,order,rank,representation='cp'):
        super().__init__();self.order=order;self.rank=rank;self.representation=representation
        self.resolution=ObservableResolution(width,order,rank)
        if representation=='tt':
            from .observable_tt import TensorTrainCellHead
            self.tt=nn.ModuleList(TensorTrainCellHead(width,k,rank) for k in range(2,order+1))
        elif representation=='cp':
            self.factor=nn.ModuleList(nn.Linear(width,rank) for _ in range(order-1))
            self.read=nn.ModuleList(nn.Sequential(nn.Linear(2*width+4,width),nn.SiLU(),nn.Linear(width,rank)) for _ in range(order-1))
        else:raise ValueError('unknown tensor representation')
    def coefficient(self,h,idx,geo,k,g):
        if self.representation=='tt':return self.tt[k-2](h[idx],geo,g)
        v=torch.tanh(self.factor[k-2](h[idx])).prod(1)
        return (v*self.read[k-2](geo)*g).sum(-1)/math.sqrt(self.rank)

class ObservablePERC(nn.Module):
    """One scalar E(R,t), t = electric field / declared field scale.

    Context is an explicit reference convention (method/basis/baseline);
    group charges are fragment metadata, never inferred from labels.
    Direction is a unit Cartesian vector. External field polynomial is
    a local expansion around zero, not a strong-field electronic solver.
    """
    def __init__(self,width=24,caps=None,contexts=("fci",),max_terms=20000,adaptive=True,representations=None):
        super().__init__();self.width=width;self.caps=dict(DEFAULT_CAPS if caps is None else caps)
        if set(self.caps)!=set(CHANNELS) or any(not 2<=k<=6 or r<1 for k,r in self.caps.values()):raise ValueError("invalid observable caps")
        self.contexts=tuple(contexts);self.max_terms=max_terms;self.adaptive=adaptive
        if not self.contexts or len(set(self.contexts))!=len(self.contexts):raise ValueError("invalid contexts")
        self.atom=nn.Embedding(119,width);self.ctx=nn.Embedding(len(contexts),width)
        self.internal=nn.Sequential(nn.Linear(4,width),nn.SiLU(),nn.Linear(width,width))
        self.pair=nn.Sequential(nn.Linear(4,width),nn.SiLU(),nn.Linear(width,width))
        self.representations={m:'cp' for m in CHANNELS}
        self.representations.update(representations or {})
        if set(self.representations)!=set(CHANNELS):raise ValueError('unknown observable representation')
        self.heads=nn.ModuleDict({m:ObservableHead(width,*self.caps[m],self.representations[m]) for m in CHANNELS})
        self.directional=nn.Linear(width,1,bias=False)
        self.atom_reference=nn.Linear(width,1)
        self.register_buffer('absolute_offsets',torch.zeros(len(contexts),119))
        self.spin_energy=nn.Parameter(torch.zeros(len(contexts),5))
        self.selected_caps=None
    def forward(self,z,R,groups,*,context,charges=None,direction=None,field=0.,caps=None,diagnostics=False,cell=None,absolute=False):
        if caps is None:caps=self.selected_caps
        n=len(groups)
        if R.shape!=(len(z),3) or sorted(i for g in groups for i in g)!=list(range(len(z))) or any(not g for g in groups):raise ValueError("invalid atom/fragment partition")
        if not n or not torch.isfinite(R).all():raise ValueError("invalid geometry")
        if cell is not None and (any(len(g)!=1 for g in groups) or direction is not None or torch.as_tensor(field).detach().abs()>0):raise ValueError("periodic model supports singleton energy/force sites only; no electric-field labels")
        max_order=max(k for k,r in self.caps.values())
        if sum(math.comb(n,k) for k in range(2,min(n,max_order)+1))>self.max_terms:raise ValueError("explicit observable cell cap exceeded")
        charges=R.new_zeros(n) if charges is None else torch.as_tensor(charges,dtype=R.dtype,device=R.device)
        if charges.shape!=(n,):raise ValueError("fragment charges required")
        d=R.new_tensor([1.,0.,0.]) if direction is None else torch.as_tensor(direction,dtype=R.dtype,device=R.device)
        if d.shape!=(3,) or not torch.isfinite(d).all() or d.norm()<=0:raise ValueError("invalid field direction")
        d=d/d.norm()
        h=[];centers=[]
        ci=self.contexts.index(context)
        context_vec=self.ctx.weight[ci]
        for j,g in enumerate(groups):
            x=R[list(g)];c=x.mean(0);r2=(x-c).square().sum(-1)
            h.append(self.atom(z[list(g)]).mean(0)+context_vec+self.internal(torch.stack((R.new_tensor(len(g)).log(),charges[j],r2.mean(),r2.square().mean()))))
            centers.append(c)
        H=torch.stack(h);X=torch.stack(centers)
        # Global geometry dependence in gate scores (without absolute positions).
        delta=X[:,None]-X[None,:]
        if cell is not None:
            A=torch.as_tensor(cell,dtype=R.dtype,device=R.device)
            if A.shape==(3,):A=torch.diag(A)
            if A.shape!=(3,3) or torch.linalg.det(A).abs()<1e-12:raise ValueError("invalid lattice")
            # Smooth torus distance; not a triclinic nearest-image metric.
            frac=delta@torch.linalg.inv(A)
            D=(torch.sin(math.pi*frac).square()*(A.norm(dim=1)/math.pi).square()).sum(-1)
        else:D=delta.square().sum(-1)
        p_all=self.pair(torch.stack((torch.exp(-D/4),1/(1+D),torch.log1p(D),D/(1+D)),-1))
        mask=1-torch.eye(n,dtype=R.dtype,device=R.device)
        H=H+(p_all*mask[...,None]/(1+D[...,None])).sum(1)
        global_h=H.mean(0)
        gates={m:self.heads[m].resolution(global_h,self.adaptive,None if caps is None else caps.get(m)) for m in CHANNELS}
        tables={m:{} for m in CHANNELS};activity=R.sum()*0
        for k in range(2,min(n,max_order)+1):
            keys=list(combinations(range(n),k));idx=torch.tensor(keys,device=R.device)
            a,b=torch.triu_indices(k,k,1,device=R.device)
            ds=D[idx[:,a],idx[:,b]]
            p=self.pair(torch.stack((torch.exp(-ds/4),1/(1+ds),torch.log1p(ds),ds/(1+ds)),-1)).mean(1)
            # Internal relative orientations enter via atom-centred moments.
            centered=X[idx]-X[idx].mean(1,keepdim=True)
            proj=centered@d if cell is None else torch.zeros_like(centered[...,0])
            asym=(self.directional(H[idx]).squeeze(-1)*proj).mean(1)
            even=proj.square().mean(1)/(1+ds.mean(1))
            common=torch.cat((H[idx].mean(1),p,torch.log1p(ds.mean(1))[:,None],torch.log1p(ds.square().mean(1))[:,None]),-1)
            zero=torch.zeros_like(even)
            for m in CHANNELS:
                if cell is not None and m.startswith('response'):continue
                head=self.heads[m]
                if k>head.order:continue
                o,g=gates[m];weight=o[k-2]*g[k-2]
                response=m.startswith("response")
                ge=torch.cat((common,(even if response else zero)[:,None],(asym.square() if response else zero)[:,None]),-1)
                v=o[k-2]*head.coefficient(H,idx,ge,k,g[k-2])/(1+ds.mean(1))**((k-1)/2)
                if response and int(m[-1])%2:v=v*asym
                tables[m].update(zip(keys,v.unbind()));activity=activity+weight.sum()*len(keys)
        zero=R.sum()*0
        totals={m:sum(c.values(),zero) for m,c in tables.items()}
        # The force-driven correction is scalar; no free vector force head.
        t=torch.as_tensor(field,dtype=R.dtype,device=R.device)
        spin_energy={s:self.spin_energy[ci,len(s)-2]*v for s,v in tables['spin'].items()}
        E=totals["energy"]+totals["force"]+sum(spin_energy.values(),zero)+(self.absolute_offsets[ci,z].sum()+self.atom_reference(H).sum() if absolute else zero)+sum(t**j*totals[f"response{j}"] for j in range(1,5))
        if diagnostics:
            coefficients={s:tables["energy"].get(s,zero)+tables["force"].get(s,zero)+spin_energy.get(s,zero) for s in set(tables["energy"])|set(tables["force"])|set(spin_energy)}
            return E,dict(spin=tables["spin"],coefficients=coefficients,response=torch.stack([totals[f"response{j}"] for j in range(1,5)]),
                          response_cells={j:tables[f"response{j}"] for j in range(1,5)},gates=gates,cost_proxy=activity)
        return E
    def energy_forces(self,z,R,groups,*,create_graph=False,**kwargs):
        if not R.requires_grad:R=R.detach().requires_grad_(True)
        E,d=self(z,R,groups,diagnostics=True,**kwargs)
        F=-torch.autograd.grad(E,R,create_graph=create_graph,retain_graph=True)[0]
        return E,F,d
