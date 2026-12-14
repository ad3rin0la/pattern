"""Budgeted prospective refinement and joint representation selection.

Error bounds are supplied certificates or empirical estimates with explicit
scope; no universal bound is inferred from a small fragment increment.
"""
from dataclasses import dataclass
import math
import torch
from .adaptive_complex import AdaptiveComplex,canonical
from .complex_error_estimator import audit_omission
from .self_consistent_topology import self_consistent_topology

def refine_with_bounds(initial,candidates,evaluate,bound_provider,tolerances,*,batch=1,max_iterations=100,max_faces=100000):
    """bound_provider(complex,state) -> (omitted norm bounds, outside tail).
    Can use reduced electronic state or calibrated estimates. Missing bounds
    fail closed. This never calls a full-system reference itself."""
    if batch<1 or max_iterations<1:raise ValueError("invalid refinement budget")
    candidates=tuple(sorted({canonical(c) for c in candidates}|set(initial.active),key=lambda s:(len(s),s)))
    if any(c[-1]>=initial.nsites for c in candidates):raise ValueError("candidate site outside complex")
    def report(c,state):
        bounds,tail=bound_provider(c,state)
        return audit_omission(candidates,c.active,bounds,tolerances,tail_bounds=tail),bounds
    def audit(c,state):
        a,_=report(c,state)
        return 0.,a.passed
    def propose(c,state):
        a,bounds=report(c,state)
        if a.passed:return c
        def key(s):
            q=bounds.get(s,{})
            vals=[q.get(o,math.inf)/max(t,1e-30) for o,t in tolerances.items()]
            return (-max(vals),len(s),s)
        add=sorted(set(candidates)-c.active,key=key)[:batch]
        return c.refine(add=add,max_faces=max_faces)
    result=self_consistent_topology(initial,evaluate,propose,audit,max_iterations=max_iterations,stable_steps=1)
    a,_=report(result.complex,result.state)
    return result,a

@dataclass(frozen=True)
class Representation:
    complex: AdaptiveComplex
    order: int
    rank: int
    spatial_level: int
    precision: str
    fidelity: str
    tree: object=None
    def __post_init__(self):
        if self.order<max(map(len,self.complex.active)) or self.rank<1 or self.spatial_level<0 or self.precision not in ("float32","float64") or not self.fidelity:
            raise ValueError("invalid representation")

def select_representation(candidates,evaluate,tolerances,*,max_evaluations=100,topology_audit=None):
    """evaluate(rep) -> (state, cost, absolute error bounds).
    Search joint tuples, not independent greedy axes; no silent proxy for error.
    Costs must be in a common declared convention supplied by the evaluator."""
    if not tolerances or max_evaluations<1 or any(not math.isfinite(t) or t<0 for t in tolerances.values()):
        raise ValueError("invalid selection controls")
    best=None;records=[]
    for i,rep in enumerate(candidates):
        if i>=max_evaluations:break
        state,cost,errors=evaluate(rep)
        if not math.isfinite(cost) or cost<0:raise ValueError("invalid cost")
        errors=dict(errors)
        if topology_audit is not None:
            extra=dict(topology_audit(rep,state))
            if set(extra)&set(errors):raise ValueError('duplicate physical/topological error key')
            errors.update(extra)
        ok=all(o in errors and math.isfinite(errors[o]) and 0<=errors[o]<=t for o,t in tolerances.items())
        records.append(dict(representation=rep,cost=cost,errors=dict(errors),accepted=ok))
        if ok and (best is None or cost<best[0]):best=(cost,rep,state)
    if best is None:raise RuntimeError("no jointly audited representation")
    return best[1],best[2],tuple(records)

def device_connected_cells(nsites,pairs,*,max_order=4,max_candidates=100000,block=128):
    """Connected hyperedges via device-resident joins and deduplication.

    Output tuple of integer tensors, one per order. No per-cell host
    conversion. Blocks bound temporary join storage; O(E*C) work.
    """
    if nsites<1 or max_order<1 or max_candidates<nsites or block<1 or pairs.ndim!=2 or pairs.shape[1]!=2 or pairs.dtype!=torch.long:
        raise ValueError("invalid candidate controls")
    if pairs.numel() and ((pairs<0).any() or (pairs>=nsites).any() or (pairs[:,0]==pairs[:,1]).any()):
        raise ValueError("invalid edges")
    edges=torch.unique(pairs.sort(dim=1).values,dim=0)
    rows=[torch.arange(nsites,device=pairs.device,dtype=torch.long)[:,None]]
    count=nsites
    if max_order==1:return tuple(rows)
    count+=len(edges)
    if count>max_candidates:raise ValueError("candidate budget exceeded")
    rows.append(edges)
    arcs=torch.cat((edges,edges.flip(1)),dim=0)
    for k in range(2,min(max_order,nsites)):
        prev=rows[-1]
        merged=pairs.new_empty((0,k+1))
        for a in prev.split(block):
            for b in arcs.split(block):
                hit=(a[:,None,:]==b[None,:,0,None]).any(-1)
                unused=~(a[:,None,:]==b[None,:,1,None]).any(-1)
                i,j=torch.where(hit&unused)
                if len(i):
                    new=torch.cat((a[i],b[j,1,None]),1).sort(dim=1).values
                    merged=torch.unique(torch.cat((merged,new)),dim=0)
                    if count+len(merged)>max_candidates:raise ValueError("candidate budget exceeded")
        rows.append(merged);count+=len(merged)
        if not len(merged):break
    return tuple(rows)

@dataclass(frozen=True)
class GroupedOmissionCalibration:
    """One-sided grouped split-conformal inflation of predicted norm bounds.

    Calibration record: (group_id, predicted, measured), with dictionaries
    keyed by observable. Include outside-tail and all omitted-cell records,
    including adaptive refinement stages, in the same group. Simultaneous
    coverage is conditional on exchangeable independent groups and frozen
    predictor; it is NOT a deterministic guarantee.
    """
    margins: dict
    alpha: float
    groups: int

    @classmethod
    def fit(cls,records,*,alpha=.1,training_groups=()):
        if not 0<alpha<1:raise ValueError("invalid alpha")
        group={};keys=None
        for g,p,y in records:
            if g in training_groups:raise ValueError("training/calibration leakage")
            if not p or set(p)!=set(y) or (keys is not None and set(p)!=keys):
                raise ValueError("observable mismatch")
            keys=set(p)
            q=group.setdefault(g,{o:0. for o in keys})
            for o in keys:
                if not all(math.isfinite(v) and v>=0 for v in (p[o],y[o])):raise ValueError("invalid error label")
                q[o]=max(q[o],y[o]-p[o])
        if not group:raise ValueError("empty calibration")
        # Bonferroni across observables; max over stages/cells per group.
        k=math.ceil((len(group)+1)*(1-alpha/len(keys)))
        margins={o:sorted(v[o] for v in group.values())[k-1] if k<=len(group) else math.inf for o in keys}
        return cls(margins,alpha,len(group))

    def inflate(self,predictions):
        return {o:float(v)+self.margins[o] for o,v in predictions.items()}

    def provider(self,predictor):
        """Bind a frozen predictor(c,state,electronic) -> (bounds,tail)."""
        def evaluate(c,state,electronic):
            b,t=predictor(c,state,electronic)
            return {s:self.inflate(v) for s,v in b.items()},self.inflate(t)
        return evaluate


@dataclass(frozen=True)
class EnergeticSheafRepresentation:
    """Joint R=(C, partial, F, T, G, p, r, f) plus physical weights.

    The validated base chain and sheaf differential are generated from
    the resolution's closure and the supplied restriction maps. Local
    metric matrices and weights are immutable numerical snapshots.
    """
    resolution: Representation
    stalk_dims: dict
    restrictions: dict
    metrics: dict
    weights: dict
    latent_rank: int
    def __post_init__(self):
        import numpy as np
        from types import MappingProxyType
        from .complex import CellMetric
        from .hierarchical_incidence import CellularSheaf
        cells=self.resolution.complex.closure
        if set(self.stalk_dims)!=cells or set(self.metrics)!=cells or set(self.weights)!=cells or not 1<=self.latent_rank<=self.resolution.rank or any(int(d)!=d or d<self.latent_rank for d in self.stalk_dims.values()):raise ValueError("invalid joint sheaf representation")
        def frozen(A):
            x=np.array(A,dtype=float,copy=True);x.setflags(write=False);return x
        G={c:frozen(v) for c,v in self.metrics.items()}
        for c,v in G.items():
            if v.shape!=(self.stalk_dims[c],)*2:raise ValueError("local metric shape mismatch")
            CellMetric(v,self.stalk_dims[c])
        W={c:float(v) for c,v in self.weights.items()}
        if any(not math.isfinite(v) or v<=0 for v in W.values()):raise ValueError("positive physical strengths required")
        T={k:frozen(v) for k,v in self.restrictions.items()}
        CellularSheaf(self.resolution.complex.chain_complex(),self.stalk_dims,T)
        for name,value in (("stalk_dims",dict(self.stalk_dims)),("restrictions",T),("metrics",G),("weights",W)):
            object.__setattr__(self,name,MappingProxyType(value))
    @property
    def complex(self):return self.resolution.complex
    @property
    def chain(self):return self.complex.chain_complex()
    def sheaf(self):
        from .hierarchical_incidence import CellularSheaf
        return CellularSheaf(self.chain,self.stalk_dims,self.restrictions)
    def hodge(self,rank,**options):
        """Matrix-free dual-chain Hodge; dual metrics are inverse local cochain G."""
        import numpy as np
        from scipy import sparse
        from .complex import MatrixFreeHodge,OperatorMetric
        sh=self.sheaf()
        metrics={k:OperatorMetric(sparse.block_diag([np.linalg.inv(self.metrics[c]) for c in group],format="csr"),lower_bound=min(1/np.linalg.eigvalsh(self.metrics[c])[-1] for c in group)) for k,group in enumerate(sh.labels) if group}
        return MatrixFreeHodge(sh.dual_chain,rank,metrics,**options)
    def stiffness(self,*,max_nnz=1000000):
        """Assemble sparse energetic Hessian in original stalk coordinates."""
        import numpy as np
        from scipy import sparse as sp
        cells=tuple(sorted(self.complex.closure,key=lambda c:(len(c),c)))
        off={};n=0
        for c in cells:off[c]=slice(n,n+self.stalk_dims[c]);n+=self.stalk_dims[c]
        K=sp.block_diag([self.metrics[c] for c in cells],format="csr")
        for (f,c),T in self.restrictions.items():
            if c not in self.complex.active:continue
            d=self.stalk_dims[c];a,b=np.nonzero(T)
            A=sp.csr_matrix((np.r_[np.ones(d),-T[a,b]],(np.r_[np.arange(d),a],np.r_[np.arange(off[c].start,off[c].stop),b+off[f].start])),shape=(d,n))
            K=K+self.weights[c]*(A.T@A)
            if K.nnz>max_nnz:raise ValueError("energetic sheaf fill budget exceeded")
        if K.nnz>max_nnz:raise ValueError("energetic sheaf fill budget exceeded")
        return K,off
    def solve(self,sources,*,rtol=1e-10,max_nnz=1000000):
        import numpy as np
        from scipy.sparse.linalg import cg
        K,off=self.stiffness(max_nnz=max_nnz)
        if set(sources)!=set(off):raise ValueError("one source per stalk required")
        values=[]
        for c,s in off.items():
            v=np.asarray(sources[c],dtype=float)
            if v.shape!=(self.stalk_dims[c],) or not np.isfinite(v).all() or (c not in self.complex.active and np.any(v)):raise ValueError("invalid or closure-only source")
            values.append(v)
        b=np.concatenate(values);x,info=cg(K,b,rtol=rtol,atol=0.,maxiter=3000)
        error=float(np.linalg.norm(K@x-b)/max(np.linalg.norm(b),1e-30))
        if info or not math.isfinite(error) or error>10*rtol:raise RuntimeError("energetic sheaf solve failed")
        return dict(stalks={c:x[s].copy() for c,s in off.items()},energy=float(.5*x@(K@x)-b@x),residual=error,stiffness=K,source=b)
    @classmethod
    def predict(cls,model,resolution,features,stalk_dims,*,latent_rank):
        with torch.no_grad():
            T,G,W=model(resolution,features,stalk_dims,latent_rank=latent_rank)
        convert=lambda d:{k:v.detach().cpu().numpy() for k,v in d.items()}
        return cls(resolution,stalk_dims,convert(T),convert(G),{k:float(v) for k,v in W.items()},latent_rank)
