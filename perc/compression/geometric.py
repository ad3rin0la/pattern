"""Offline geometry/topology/correlation-aware TT compression of small dense tensors.

Wire length times log2(bond rank) is a network resource proxy, not a general
spectral functional. Pair RDMs interpret the normalized tensor as amplitudes;
physical observables of other tensor types must be provided as linear probes.
Discrete order/rank selection is not a differentiable molecular dynamics gate.
"""
from dataclasses import dataclass
from itertools import combinations, permutations
import math
import torch


def mean_width(x, samples=4096, seed=0):
    """Segment-normalized Gaussian mean width; exact for <=2 distinct sites."""
    x = torch.as_tensor(x, dtype=torch.float64, device='cpu')
    if x.ndim != 2 or not len(x) or not x.shape[1] or not torch.isfinite(x).all():
        raise ValueError('finite nonempty site matrix required')
    if len(x) == 1: return 0.
    if len(x) == 2: return float((x[0]-x[1]).norm())
    if samples < 1: raise ValueError('positive samples required')
    x = x-x.mean(0)
    g = torch.randn(samples, x.shape[1], dtype=x.dtype,
                    generator=torch.Generator().manual_seed(seed))
    z = g@x.T
    return float(math.sqrt(math.pi/2)*(z.max(1).values-z.min(1).values).mean())


def _rdm(t, modes):
    rest = tuple(i for i in range(t.ndim) if i not in modes)
    m = t.permute(*modes, *rest).reshape(math.prod(t.shape[i] for i in modes), -1)
    d = m@m.mH
    return d/d.trace().real.clamp_min(torch.finfo(t.real.dtype).tiny)


def _entropy(d):
    v = torch.linalg.eigvalsh(d).clamp_min(0)
    return float(-(v*v.clamp_min(torch.finfo(v.dtype).tiny).log2()).sum())


def _correlations(t):
    pairs = tuple(combinations(range(t.ndim), 2))
    singles = [_entropy(_rdm(t, (i,))) for i in range(t.ndim)]
    rdms = {p: _rdm(t, p) for p in pairs}
    mutual = {p: max(0., singles[p[0]]+singles[p[1]]-_entropy(d)) for p,d in rdms.items()}
    return rdms, mutual


def _tt(t, order, budgets, cap):
    a = t.permute(*order).contiguous(); cores = []; left = 1
    for j in range(t.ndim-1):
        d = t.shape[order[j]]
        u,s,v = torch.linalg.svd(a.reshape(left*d, -1), full_matrices=False)
        k = min(len(s), cap)
        while k > 1 and float(s[k-1:].square().sum()) <= budgets[j]: k -= 1
        cores.append(u[:,:k].reshape(left,d,k))
        a = s[:k,None]*v[:k]; left = k
    cores.append(a.reshape(left,t.shape[order[-1]],1))
    return tuple(cores)


def _dense(cores, order):
    a = cores[0]
    for c in cores[1:]: a = torch.tensordot(a,c,dims=([-1],[0]))
    return a.squeeze(0).squeeze(-1).permute(*sorted(range(len(order)),key=order.__getitem__))


@dataclass(frozen=True)
class GeometricCompression:
    order: tuple
    cores: tuple
    ranks: tuple
    relative_error: float
    pair_rdm_error: float
    observable_errors: dict
    costs: dict
    objective: float
    candidates: int
    def reconstruct(self): return _dense(self.cores,self.order)
    def as_tensor_train(self):
        """Existing PERC TT; its axes are in self.order, not original order."""
        from .tensor_train import TensorTrain
        return TensorTrain(self.cores)


@torch.no_grad()
def compress_geometric(tensor, positions, *, cells=(), correlation_weights=None,
                       probes=None, tensor_tol=1e-3, correlation_tol=1e-3,
                       rank_caps=(1,2,4,8,16,32), weights=(1.,1.,1.,1.),
                       exhaustive=False, candidate_orders=None, max_elements=65536, max_rdm_dimension=256):
    """Joint order and per-bond rank selection with independent error audits.

    cells: iterable of mode-index hyperedges. correlation_weights: optional
    nonnegative symmetric NxN matrix overriding MI routing weights only.
    probes: mapping name -> (same-shape tensor, absolute error tolerance) for
    linear contractions <probe,T>. Pair RDM error is maximum Frobenius error.
    Costs are dimensionless after normalizing geometry by mean site distance,
    topology/correlation by total weight times N-1, storage by dense size.
    The search is heuristic unless all permutations are requested; rank
    allocations remain heuristic. Raises if no candidate meets tolerances.
    """
    t = torch.as_tensor(tensor).detach().to(dtype=torch.complex128 if torch.as_tensor(tensor).is_complex() else torch.float64)
    n = t.ndim; x = torch.as_tensor(positions,dtype=torch.float64,device='cpu')
    if not 2 <= n <= 10 or t.numel()>max_elements or x.ndim!=2 or x.shape[0]!=n or not x.shape[1] or not torch.isfinite(x).all() or not torch.isfinite(t).all():
        raise ValueError('small finite tensor and matching positions required')
    if max(t.shape[i]*t.shape[j] for i,j in combinations(range(n),2))>max_rdm_dimension:
        raise ValueError('pair RDM dimension exceeds cap')
    norm = float(t.norm())
    if not math.isfinite(norm) or norm<=0 or not all(math.isfinite(v) and v>=0 for v in (tensor_tol,correlation_tol,*weights)) or len(weights)!=4:
        raise ValueError('nonzero tensor and finite nonnegative controls required')
    if not rank_caps or any(not isinstance(v,int) or v<1 for v in rank_caps): raise ValueError('positive integer rank caps required')
    cells = tuple(sorted(set(tuple(sorted(c)) for c in cells)))
    if any(len(c)<2 or len(set(c))!=len(c) or min(c)<0 or max(c)>=n for c in cells): raise ValueError('invalid cells')
    ref, mutual = _correlations(t)
    if correlation_weights is not None:
        w=torch.as_tensor(correlation_weights,dtype=torch.float64,device='cpu')
        if w.shape!=(n,n) or not torch.isfinite(w).all() or (w<0).any() or not torch.allclose(w,w.T): raise ValueError('invalid correlation weights')
        mutual={p:float(w[p]) for p in mutual}
    probes = {} if probes is None else {k:(torch.as_tensor(p,device=t.device).to(dtype=torch.complex128 if torch.as_tensor(p).is_complex() or t.is_complex() else torch.float64),float(e)) for k,(p,e) in probes.items()}
    if any(p.shape!=t.shape or not torch.isfinite(p).all() or not math.isfinite(e) or e<0 for p,e in probes.values()): raise ValueError('invalid probes')
    d=torch.cdist(x,x); scale=float(d[d>0].mean()) if (d>0).any() else 1.; d=d/scale
    top=torch.zeros_like(d); corr=torch.zeros_like(d)
    for c in cells:
        for i,j in combinations(c,2): top[i,j]+=1/(len(c)-1); top[j,i]=top[i,j]
    for (i,j),v in mutual.items(): corr[i,j]=corr[j,i]=v
    top=top/max(float(top.max()),1e-30); corr=corr/max(float(corr.max()),1e-30)
    orders={tuple(range(n))}
    if candidate_orders is not None:
        orders={tuple(o) for o in candidate_orders}
        if not orders or any(sorted(o)!=list(range(n)) for o in orders): raise ValueError('invalid candidate order')
    elif exhaustive:
        if n>6: raise ValueError('exhaustive ordering limited to six modes')
        orders.update(permutations(range(n)))
    else:
        for metric in (d,-top,-corr,weights[0]*d-weights[1]*top-weights[2]*corr):
            for start in range(n):
                order=[start]; remaining=set(range(n))-{start}
                while remaining:
                    j=min(remaining,key=lambda j:(float(metric[order[-1],j]),j)); order.append(j);remaining.remove(j)
                orders.add(tuple(order))
    best=None; count=0
    # Only caller-supplied caps are searched; failure never silently exceeds them.
    for order in sorted(orders):
        split=[]; cross=[]
        for j in range(1,n):
            a=set(order[:j]); split.append(sum(bool(a.intersection(c)) and not a.issuperset(c) for c in cells)/max(1,len(cells)))
            cross.append(sum(v for (i,k),v in mutual.items() if (i in a)!=(k in a))/max(sum(mutual.values()),1e-30))
        priority=[1/(1+weights[1]*s+weights[2]*c) for s,c in zip(split,cross)]
        for cap in sorted(set(rank_caps)):
            for factor in (1.,0.25,0.):
                budgets=[(tensor_tol*norm)**2*factor*p/sum(priority) for p in priority]
                cores=_tt(t,order,budgets,cap); ranks=tuple(c.shape[-1] for c in cores[:-1]); y=_dense(cores,order);count+=1
                err=float((y-t).norm())/norm
                if err>tensor_tol+1e-12: continue
                ce=max(float((_rdm(y,p)-v).norm()) for p,v in ref.items())
                pe={k:float(torch.vdot(p.flatten(),(y-t).flatten().to(p.dtype)).abs()) for k,(p,_) in probes.items()}
                if ce>correlation_tol+1e-12 or any(pe[k]>e+1e-12 for k,(_,e) in probes.items()):continue
                costs={'geometry':sum(float(d[i,j])*math.log2(r) for i,j,r in zip(order,order[1:],ranks)),
                       'topology':sum(split)/(n-1),'correlation':sum(cross)/(n-1),
                       'storage':sum(c.numel() for c in cores)/t.numel()}
                obj=sum(w*v for w,v in zip(weights,costs.values()))
                result=GeometricCompression(order,cores,ranks,err,ce,pe,costs,obj,count)
                if best is None or (obj,err,order,ranks)<(best.objective,best.relative_error,best.order,best.ranks):best=result
    if best is None: raise ValueError('no feasible compression within supplied rank caps and tolerances')
    return GeometricCompression(best.order,best.cores,best.ranks,best.relative_error,best.pair_rdm_error,best.observable_errors,best.costs,best.objective,count)
