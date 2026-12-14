"""Train and calibrate prospective topology/representation decisions.

No test-family records are used during fitting. A learned policy ranks
candidates; the numerical audit, not a predicted error, accepts a result.
"""
from dataclasses import dataclass
import math
import torch
from .topology_refinement import GroupedOmissionCalibration,select_representation

def electronic_features(z,R,groups,complex,state,electronic):
    """Permutation-invariant summaries of evaluated electronic subsystems.
    Angstrom/eV conventions; no information from omitted/full-system solves.
    """
    x=torch.as_tensor(R,dtype=torch.float64).detach().cpu()
    z=torch.as_tensor(z,dtype=torch.float64).cpu()
    centers=torch.stack([x[list(g)].mean(0) for g in groups])
    d=torch.pdist(centers)
    inv=d.clamp_min(1e-6).reciprocal()
    vals=[]
    for c in sorted(complex.active):
        if c not in electronic or "density" not in electronic[c]:
            raise ValueError("native density features unavailable")
        P=electronic[c]["density"].detach().cpu().double()
        vals.append([float(P.norm()),float(P.diag().abs().sum()),float(state[2][c][0].abs())/max(1,len(c))])
    a=torch.tensor(vals,dtype=torch.double)
    return torch.cat((torch.tensor([len(z),len(groups),float(z.mean()),float(z.square().mean()),len(complex.active),max(map(len,complex.active)),float(inv.sum()),float(inv.max()) if len(inv) else 0.,float(inv.square().sum())],dtype=torch.double),a.mean(0),a.amax(0)))

@dataclass
class LogRidge:
    mean: torch.Tensor
    scale: torch.Tensor
    weights: torch.Tensor
    keys: tuple
    training_groups: tuple
    lo: torch.Tensor
    hi: torch.Tensor

    @classmethod
    def fit(cls,records,*,ridge=1e-3):
        rows=list(records)
        if not rows or ridge<=0:raise ValueError("training data required")
        keys=tuple(sorted(rows[0][2]))
        if not keys or any(set(y)!=set(keys) for _,_,y in rows):raise ValueError("label mismatch")
        X=torch.stack([torch.as_tensor(x,dtype=torch.double).cpu() for _,x,_ in rows])
        Y=torch.tensor([[y[k] for k in keys] for _,_,y in rows],dtype=torch.double)
        if X.ndim!=2 or not torch.isfinite(X).all() or not torch.isfinite(Y).all() or (Y<0).any():raise ValueError("invalid features or labels")
        m=X.mean(0);s=X.std(0,unbiased=False).clamp_min(1e-8)
        A=torch.cat((torch.ones(len(X),1,dtype=X.dtype),(X-m)/s),1)
        I=torch.eye(A.shape[1],dtype=A.dtype);I[0,0]=0
        W=torch.linalg.solve(A.T@A+ridge*I,A.T@torch.log1p(Y))
        return cls(m,s,W,keys,tuple(sorted({g for g,_,_ in rows},key=str)),X.amin(0),X.amax(0))

    def predict(self,x,*,strict=True):
        x=torch.as_tensor(x,dtype=torch.double).cpu()
        if x.shape!=self.mean.shape or not torch.isfinite(x).all():raise ValueError("invalid features")
        if strict and ((x<self.lo-1e-9).any() or (x>self.hi+1e-9).any()):
            return {k:math.inf for k in self.keys}
        a=torch.cat((x.new_ones(1),(x-self.mean)/self.scale))
        y=torch.expm1(a@self.weights).clamp_min(0)
        return {k:float(v) for k,v in zip(self.keys,y)}

    def calibrate(self,records,*,alpha=.2):
        return GroupedOmissionCalibration.fit([(g,self.predict(x,strict=False),y) for g,x,y in records],alpha=alpha,training_groups=self.training_groups)

def representation_features(rep,context):
    c=rep.complex
    # Explicit numeric fidelity vocabulary; never silently treat unseen
    # methods as equivalent to a trained electronic method.
    vocab=("rhf","rks","dmrg","multimodal","observable")
    if rep.fidelity not in vocab:raise ValueError("untrained fidelity")
    size=[sum(len(s)==k for s in c.active) for k in range(1,7)]
    def depth(t):
        return 0 if t is None or isinstance(t,int) else 1+max(map(depth,t))
    v=[c.nsites,len(c.active),len(c.closure),rep.order,rep.rank,rep.spatial_level,int(rep.precision=="float64"),depth(rep.tree),*size,*[int(rep.fidelity==k) for k in vocab]]
    return torch.cat((torch.as_tensor(context,dtype=torch.double).flatten().cpu(),torch.tensor(v,dtype=torch.double)))

def learned_representation_search(model,candidates,context,evaluate,tolerances,*,max_evaluations=100,topology_audit=None):
    """Rank joint proposals by predicted measured cost and tolerance excess.
    Never drop a candidate solely on a prediction; audit each selected one."""
    rows=[]
    for i,r in enumerate(candidates):
        y=model.predict(representation_features(r,context))
        if "cost" not in y or any(k not in y for k in tolerances):raise ValueError("missing policy targets")
        excess=sum(max(0.,y[k]/max(t,1e-30)-1) for k,t in tolerances.items())
        rows.append((excess,y["cost"],i,r))
    rows.sort(key=lambda a:a[:3])
    return select_representation((r for _,_,_,r in rows),evaluate,tolerances,max_evaluations=max_evaluations,topology_audit=topology_audit)

def calibrated_tail_provider(model,calibration,z,R,groups):
    """Predict total omitted tail for the whole active chart.
    Candidate cell labels must be separately supplied if the candidate
    universe is nonempty; this adapter targets the isolated-fragment chart."""
    def predict(c,state,electronic):
        y=model.predict(electronic_features(z,R,groups,c,state,electronic))
        return {},calibration.inflate(y)
    return predict


def fit_joint_topology_policy(records,*,ridge=1e-3):
    """Train physical error, topology error and measured cost jointly.

    Each record is (group, Representation, context, physical_errors,
    topology_errors, measured_cost); no simulated costs inserted.
    """
    rows=[]
    for group,rep,context,physical,topology,cost in records:
        if not physical or not topology or set(physical)&set(topology) or "cost" in physical or "cost" in topology:raise ValueError("distinct physical and topology labels required")
        rows.append((group,representation_features(rep,context),{**physical,**topology,"cost":cost}))
    return LogRidge.fit(rows,ridge=ridge)
