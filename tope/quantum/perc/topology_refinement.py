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
