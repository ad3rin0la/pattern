"""Offline observable-constrained MPS compression; no global dense tensor.

Fixed mode order (including fermionic conventions). Costs are proxies, not
spectral prices. Rank search is finite/exhaustive or bounded beam, not a
continuous MD gate. Error guarantees concern the supplied reference only.
"""
from dataclasses import dataclass
from itertools import product
import math
import torch


@dataclass(frozen=True)
class Observable:
    name: str
    mpo: object  # PERC MPO or tuple of (left,right,output,input) cores
    tolerance: float


@dataclass(frozen=True)
class ResourceCandidate:
    cores: tuple
    ranks: tuple
    errors: dict
    relative_error: float
    costs: dict
    objective: float


@dataclass(frozen=True)
class ResourcePlan:
    selected: ResourceCandidate
    frontier: tuple
    evaluated: int
    exhaustive: bool


def _inner(a,b):
    e=a[0].new_ones((1,1))
    for x,y in zip(a,b): e=torch.einsum('ab,api,bpj->ij',e,x.conj(),y)
    return e.squeeze()


def _expect(a, w):
    e=a[0].new_ones((1,1,1))
    for x,o in zip(a,w): e=torch.einsum('xab,api,xypq,bqj->yij',e,x.conj(),o,x)
    return e.squeeze()/_inner(a,a).real


def product_observable(name, operators, tolerance):
    """One product term; supply identities at unobserved modes."""
    return Observable(name,tuple(torch.as_tensor(x)[None,None] for x in operators),tolerance)


def _canonical(a):
    a=list(a)
    for i in range(len(a)-1):
        l,d,r=a[i].shape
        q,b=torch.linalg.qr(a[i].reshape(l*d,r),mode='reduced')
        a[i]=q.reshape(l,d,-1);a[i+1]=torch.einsum('ab,bpc->apc',b,a[i+1])
    return tuple(a)


def _truncate(a,caps):
    a=list(a);err2=0.
    for i in range(len(a)-1,0,-1):
        l,d,r=a[i].shape
        u,s,v=torch.linalg.svd(a[i].reshape(l,d*r),full_matrices=False)
        k=min(caps[i-1],len(s));err2+=float(s[k:].square().sum())
        a[i]=v[:k].reshape(k,d,r);a[i-1]=a[i-1]@(u[:,:k]*s[:k])
    return tuple(a),math.sqrt(err2)


def _width(x):
    if len(x)==2:return float((x[0]-x[1]).norm())
    if int(torch.linalg.matrix_rank(x-x.mean(0)))<=1:return float(torch.cdist(x,x).max())
    # Gaussian mean width estimate from the centered Gram matrix; finite sample.
    x=x-x.mean(0);v,u=torch.linalg.eigh(x@x.T)
    z=torch.randn(2048,len(x),dtype=x.dtype,generator=torch.Generator().manual_seed(0))@(u*v.clamp_min(0).sqrt()).T
    return float(math.sqrt(math.pi/2)*(z.max(1).values-z.min(1).values).mean())


def _frontier(feasible):
    # Pareto front over the resource coordinates, after accuracy filtering.
    def dominates(a,b):
        x=tuple(a.costs.values());y=tuple(b.costs.values())
        return all(i<=j+1e-12 for i,j in zip(x,y)) and any(i<j-1e-12 for i,j in zip(x,y))
    return tuple(a for a in feasible if not any(dominates(b,a) for b in feasible))


@torch.no_grad()
def optimize_observable_resources(state, positions, observables, *, cells=(), correlation_weights=None,
        rank_caps=(1,2,4,8,16,32), tensor_tol=None, weights=(1.,1.,1.,1.), max_candidates=256, beam_width=8):
    """Return least weighted resource candidate and resource Pareto front.

    State is PERC TensorTrain or MPS cores (left,physical,right). Expectations
    are normalized and audited individually, in supplied operator units.
    Optional tensor_tol bounds relative unnormalized wavefunction truncation
    error. Geometry uses mean nonzero consecutive distance as length unit;
    topology uses mean-width-weighted hyperedge cut counts; correlation uses
    caller-supplied nonnegative symmetric pair weights. Costs respectively
    measure distance-weighted log ranks, weighted separator log ranks,
    correlation-weighted separator log ranks and normalized core storage.
    No feasible plan raises ValueError; all candidates honor rank caps.
    """
    raw=tuple(getattr(state,'cores',state)); obs=tuple(observables);n=len(raw)
    if n<2 or not obs or len({o.name for o in obs})!=len(obs):raise ValueError('need >=2 modes and unique observables')
    if not all(isinstance(a,torch.Tensor) and a.ndim==3 and min(a.shape)>0 and torch.isfinite(a).all() for a in raw):raise ValueError('invalid state')
    if raw[0].shape[0]!=1 or raw[-1].shape[-1]!=1 or any(a.shape[-1]!=b.shape[0] for a,b in zip(raw,raw[1:])):raise ValueError('invalid bonds')
    if any(a.device!=raw[0].device for a in raw):raise ValueError('mixed devices')
    if not rank_caps or any(not isinstance(k,int) or k<1 for k in rank_caps) or len(weights)!=4 or any(not math.isfinite(w) or w<0 for w in weights) or max_candidates<1 or beam_width<1:raise ValueError('invalid resource controls')
    if tensor_tol is not None and (not math.isfinite(tensor_tol) or tensor_tol<0):raise ValueError('invalid tensor tolerance')
    if any(not math.isfinite(o.tolerance) or o.tolerance<0 for o in obs):raise ValueError('invalid observable tolerance')
    ws=[tuple(getattr(o.mpo,'cores',o.mpo)) for o in obs]
    for w in ws:
        if len(w)!=n or any(not isinstance(z,torch.Tensor) or z.ndim!=4 or z.shape[-2:]!=(a.shape[1],a.shape[1]) or not torch.isfinite(z).all() for z,a in zip(w,raw)) or w[0].shape[0]!=1 or w[-1].shape[1]!=1 or any(a.shape[1]!=b.shape[0] for a,b in zip(w,w[1:])):raise ValueError('invalid MPO')
    dtype=torch.complex128 if any(a.is_complex() for a in raw) or any(z.is_complex() for w in ws for z in w) else torch.float64
    a=_canonical(tuple(z.detach().to(dtype) for z in raw));ws=[tuple(z.to(device=a[0].device,dtype=dtype) for z in w) for w in ws]
    norm=float(_inner(a,a).real.sqrt())
    if not math.isfinite(norm) or norm<=0:raise ValueError('zero or nonfinite state')
    ref=[_expect(a,w) for w in ws]
    x=torch.as_tensor(positions,dtype=torch.float64,device='cpu')
    if x.ndim!=2 or x.shape[0]!=n or not x.shape[1] or not torch.isfinite(x).all():raise ValueError('invalid positions')
    d=(x[1:]-x[:-1]).norm(dim=1);scale=float(d[d>0].mean()) if (d>0).any() else 1.;d=d/scale
    cells=tuple(sorted(set(tuple(sorted(c)) for c in cells)))
    if any(len(c)<2 or len(set(c))!=len(c) or min(c)<0 or max(c)>=n for c in cells):raise ValueError('invalid hyperedges')
    cw=[_width(x[list(c)])/scale for c in cells];total=sum(cw)
    top=[sum(w for c,w in zip(cells,cw) if min(c)<j<=max(c))/max(total,1e-30) for j in range(1,n)]
    corr=torch.zeros((n,n),dtype=x.dtype) if correlation_weights is None else torch.as_tensor(correlation_weights,dtype=x.dtype,device='cpu')
    if corr.shape!=(n,n) or not torch.isfinite(corr).all() or (corr<0).any() or not torch.allclose(corr,corr.T):raise ValueError('invalid correlation weights')
    total=float(corr.triu(1).sum());cross=[float(corr[:j,j:].sum())/max(total,1e-30) for j in range(1,n)]
    storage=sum(z.numel() for z in a);choices=[tuple(sorted({min(k,z.shape[-1]) for k in rank_caps})) for z in a[:-1]]
    full=math.prod(map(len,choices))<=max_candidates;seen={};feasible={}
    def evaluate(caps):
        if caps in seen:return seen[caps]
        if len(seen)>=max_candidates:return None
        y,e=_truncate(a,caps);r=tuple(z.shape[-1] for z in y[:-1]);rel=e/norm
        er={o.name:float((_expect(y,w)-v).abs()) for o,w,v in zip(obs,ws,ref)}
        logs=[math.log2(k) for k in r]
        costs=dict(geometry=sum(float(v)*l for v,l in zip(d,logs)),topology=sum(v*l for v,l in zip(top,logs)),correlation=sum(v*l for v,l in zip(cross,logs)),storage=sum(z.numel() for z in y)/storage)
        obj=sum(w*v for w,v in zip(weights,costs.values()))
        c=ResourceCandidate(y,r,er,rel,costs,obj)
        violation=max([er[o.name]/max(o.tolerance,1e-12) for o in obs]+([] if tensor_tol is None else [rel/max(tensor_tol,1e-12)]))
        ok=all(math.isfinite(er[o.name]) and er[o.name]<=o.tolerance+1e-12 for o in obs) and (tensor_tol is None or rel<=tensor_tol+1e-12)
        seen[caps]=(c,violation,ok)
        if ok:feasible[r]=min(feasible.get(r,c),c,key=lambda q:(q.objective,q.relative_error))
        return seen[caps]
    if full:
        for caps in product(*choices):evaluate(caps)
    else:
        # Descending beam includes infeasible candidates: observable errors need not be monotone.
        start=tuple(v[-1] for v in choices);evaluate(start)
        low=tuple(v[0] for v in choices);evaluate(low)
        layer=[start]
        if low in seen and seen[low][2] and all(k==1 for k in low):layer=[]
        while layer and len(seen)<max_candidates:
            nxt=set()
            for caps in layer:
                for i,k in enumerate(caps):
                    j=choices[i].index(k)
                    if j:nxt.add(caps[:i]+(choices[i][j-1],)+caps[i+1:])
            scored=[]
            for caps in sorted(nxt):
                v=evaluate(caps)
                if v is not None:scored.append((caps,v))
            layer=[c for c,_ in sorted(scored,key=lambda z:(not z[1][2],z[1][1] if not z[1][2] else z[1][0].objective,z[0]))[:beam_width]]
    if not feasible:raise ValueError('no feasible candidate found within rank caps and search budget')
    out=sorted(feasible.values(),key=lambda c:(c.objective,c.relative_error,c.ranks))
    return ResourcePlan(out[0],_frontier(out),len(seen),full)


def optimize_independent_observables(state,positions,observables,**kwargs):
    """Independent plans; use a shared plan when outputs must share a state."""
    return {o.name:optimize_observable_resources(state,positions,[o],**kwargs) for o in observables}
