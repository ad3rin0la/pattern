"""General symmetric distinct-site tensor reference and rank refinement.

An unrestricted finite table can be represented exactly by sparse
coefficients, with compressed TT plus a sparse residual. This is not a
claim that arbitrary tensors admit low rank. Rank selection is offline,
never a geometry-dependent hard switch in a production Hamiltonian.
"""
from dataclasses import dataclass
from itertools import combinations,permutations
import math
import torch
from .global_tensor_operators import tt_distinct_contract
from .compression.tensor_train import TensorTrain

def validate_table(n,order,entries):
    if not 2<=order<=6 or n<order:raise ValueError("invalid distinct-site tensor")
    keys=tuple(combinations(range(n),order))
    if set(entries)!=set(keys):raise ValueError("complete unordered reference table required")
    a=torch.stack([torch.as_tensor(entries[k]) for k in keys])
    if a.ndim!=1 or not torch.isfinite(a).all():raise ValueError("finite scalar coefficients required")
    return keys,a

def dense_symmetric_tensor(n,order,entries,*,max_elements=2_000_000):
    if n**order>max_elements:raise ValueError("dense tensor cap exceeded")
    keys,a=validate_table(n,order,entries)
    T=a.new_zeros((n,)*order)
    for c,v in zip(keys,a):
        for p in permutations(c):T[p]=v
    return T

def tt_svd(T,rank):
    if rank<1 or T.ndim<2:raise ValueError("invalid TT-SVD")
    cores=[];x=T;l=1
    for d in T.shape[:-1]:
        U,S,V=torch.linalg.svd(x.reshape(l*d,-1),full_matrices=False)
        r=min(rank,len(S));cores.append(U[:,:r].reshape(l,d,r))
        x=S[:r,None]*V[:r];l=r
    cores.append(x.reshape(l,T.shape[-1],1))
    return TensorTrain(tuple(cores))

def symmetric_entry(tt,c):
    return torch.stack([tt.entry(p) for p in permutations(c)]).mean()

@dataclass
class TensorFit:
    tt: TensorTrain
    residual: dict
    coefficient_l2: float
    coefficient_l1: float
    max_error: float
    order: int
    n: int
    def entry(self,c):
        c=tuple(sorted(c))
        if len(c)!=self.order or len(set(c))!=len(c):raise ValueError("invalid tuple")
        return symmetric_entry(self.tt,c)+self.residual.get(c,0)
    def contract(self,weights=None):
        w=self.tt.cores[0].new_ones(self.n) if weights is None else weights
        e=tt_distinct_contract(self.tt.cores,w)
        for c,v in self.residual.items():e=e+v*w[list(c)].prod()
        return e
    def error_bound(self,weights=None):
        # For arbitrary weights, |sum residual*w| <= L1 * max|w|^order.
        return self.coefficient_l1*(1. if weights is None else float(weights.detach().abs().max())**self.order)

def fit_tensor(n,order,entries,*,rank=4,residual_budget=0,max_elements=2_000_000):
    """Fit complete finite table; retain largest residual entries exactly."""
    if residual_budget<0:raise ValueError("invalid residual budget")
    T=dense_symmetric_tensor(n,order,entries,max_elements=max_elements)
    keys,a=validate_table(n,order,entries)
    tt=tt_svd(T,rank)
    errors=a-torch.stack([symmetric_entry(tt,c) for c in keys])
    idx=torch.argsort(errors.detach().abs(),descending=True)[:residual_budget].tolist()
    residual={keys[i]:errors[i] for i in idx}
    left=errors.clone()
    if idx:left[idx]=0
    return TensorFit(tt,residual,float(left.detach().norm()),float(left.detach().abs().sum()),
                     float(left.detach().abs().max()),order,n)

def refine_tensor(n,order,entries,*,ranks=(1,2,4,8),tolerance=1e-6,residual_budget=0,max_elements=2_000_000):
    """Select smallest tested rank satisfying a rigorous finite-table L1 bound."""
    if tolerance<0 or not ranks:raise ValueError("invalid refinement")
    history=[]
    for rank in sorted(set(ranks)):
        f=fit_tensor(n,order,entries,rank=rank,residual_budget=residual_budget,max_elements=max_elements)
        history.append(dict(rank=rank,l1=f.coefficient_l1,l2=f.coefficient_l2,parameters=f.tt.parameters,residual=len(f.residual)))
        if f.coefficient_l1<=tolerance:return f,history
    return f,history

def sparse_exact_contract(entries,weights):
    """Exact arbitrary unordered coefficients, including non-low-rank cases."""
    e=weights.sum()*0
    for c,v in entries.items():
        if len(set(c))!=len(c):raise ValueError("distinct sites required")
        e=e+v*weights[list(c)].prod()
    return e


class GeneralTensorEnergy(torch.nn.Module):
    """Differentiable fixed-rank TT/Tucker chart plus exact sparse overrides.

    provider(R) returns cores for TT, (core,factors) for Tucker, or a
    complete unordered mapping for exact mode. Sparse overrides supply
    TRUE coefficient callbacks, not deltas: subtract the compressed
    coefficient and replace it exactly. All provider derivatives enter
    the energy; do not fit/round a changing rank inside this callback.
    """
    def __init__(self,provider,*,representation="tt",overrides=None):
        super().__init__()
        if representation not in ("tt","tucker","exact") or not callable(provider):raise ValueError("invalid tensor provider")
        self.provider=provider;self.representation=representation
        self.overrides=dict(overrides or {})
        if any(tuple(sorted(s))!=s or len(set(s))!=len(s) or not callable(v) for s,v in self.overrides.items()):
            raise ValueError("fixed distinct-site override callbacks required")
        if representation=="exact" and self.overrides:raise ValueError("exact chart does not need overrides")
    def forward(self,R):
        from .global_tensor_operators import tucker_distinct_contract
        data=self.provider(R)
        if self.representation=="exact":return sparse_exact_contract(data,R.new_ones(len(R)))
        if self.representation=="tt":
            tt=TensorTrain(tuple(data));e=tt_distinct_contract(tt.cores)
            entry=lambda s:symmetric_entry(tt,s)
            order=len(tt.cores);n=tt.shape[0]
        else:
            core,factors=data;e=tucker_distinct_contract(core,factors)
            order=core.ndim;n=factors[0].shape[0]
            def entry(s):
                vals=[]
                for p in permutations(s):
                    x=core
                    for f,i in zip(factors,p):x=torch.tensordot(f[i],x,dims=1)
                    vals.append(x)
                return torch.stack(vals).mean()
        if n!=len(R):raise ValueError("tensor site count differs")
        for s,callback in self.overrides.items():
            if len(s)!=order or min(s)<0 or max(s)>=n:raise ValueError("override outside chart")
            e=e+callback(R)-entry(s)
        return e+R.sum()*0
