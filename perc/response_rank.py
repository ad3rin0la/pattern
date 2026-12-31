"""Response-aware finite-table rank audit, independent of model training.

Each candidate compresses energies, force components, and response
components independently at a common rank cap. The result is a measured
rank requirement for this sampled table, not a shared differentiable
geometry model or an extrapolation guarantee.
"""
import torch
from .general_manybody_tensor import fit_tensor

def audit_jet_ranks(n,order,jets,*,ranks=(1,2,4,8,16),energy_tol=1e-5,force_tol=1e-4,response_tol=1e-3,residual_budget=0):
    if min(energy_tol,force_tol,response_tol)<=0:raise ValueError("positive tolerances required")
    keys=sorted(jets)
    E=torch.tensor([jets[s]["energy"] for s in keys],dtype=torch.double)[:,None]
    F=torch.stack([torch.as_tensor(jets[s]["forces"],dtype=torch.double).flatten() for s in keys])
    X=torch.stack([torch.as_tensor(jets[s]["response"],dtype=torch.double).flatten() for s in keys])
    if not all(torch.isfinite(v).all() for v in (E,F,X)):raise ValueError("finite complete jets required")
    history=[]
    for rank in sorted(set(ranks)):
        errors=[]
        for v in (E,F,X):
            # Summed componentwise absolute residuals are conservative
            # upper bounds on the L2 error of the unweighted contraction.
            b=[]
            for j in range(v.shape[1]):
                fit=fit_tensor(n,order,dict(zip(keys,v[:,j])),rank=rank,residual_budget=residual_budget)
                b.append(fit.coefficient_l1)
            errors.append(float(torch.tensor(b,dtype=torch.double).norm()))
        accepted=all(a<=b for a,b in zip(errors,(energy_tol,force_tol,response_tol)))
        history.append(dict(rank=rank,energy_bound=errors[0],force_bound=errors[1],response_bound=errors[2],accepted=accepted))
        if accepted:return dict(required_rank=rank,history=history)
    return dict(required_rank=None,history=history)

def correlation_ranks(n,order,entries,*,ranks=(1,2,4,8,16),tolerance=1e-4):
    from .general_manybody_tensor import refine_tensor
    f,h=refine_tensor(n,order,entries,ranks=ranks,tolerance=tolerance)
    return dict(required_rank=h[-1]["rank"] if f.coefficient_l1<=tolerance else None,history=h)


def shared_jet_rank(n,order,jets,*,ranks=(1,2,4,8,16,32),energy_tol=1e-5,force_tol=1e-4,response_tol=1e-5,max_elements=2_000_000):
    """Shared physical TT cores, final output axis holds E/F/response.

    Normalize each channel group by its error budget before SVD. Audit
    the original units, not a scalarized training loss. Fixed snapshot
    bases do not imply a conservative geometry-dependent jet model.
    """
    from itertools import combinations,permutations
    from .general_manybody_tensor import tt_svd
    if not 2<=order<=6 or min(energy_tol,force_tol,response_tol)<=0 or not ranks:raise ValueError("invalid rank controls")
    keys=list(combinations(range(n),order))
    if set(keys)!=set(jets):raise ValueError("complete jets required")
    E=torch.tensor([jets[s]["energy"] for s in keys],dtype=torch.double)[:,None]
    F=torch.stack([torch.as_tensor(jets[s]["forces"],dtype=torch.double).flatten() for s in keys])
    X=torch.stack([torch.as_tensor(jets[s]["response"],dtype=torch.double).flatten() for s in keys])
    V=torch.cat((E/energy_tol,F/force_tol,X/response_tol),dim=1)
    if n**order*V.shape[1]>max_elements or not torch.isfinite(V).all():raise ValueError("shared TT table cap or invalid labels")
    T=V.new_zeros((n,)*order+(V.shape[1],))
    for s,v in zip(keys,V):
        for p in permutations(s):T[p]=v
    hist=[]
    for rank in sorted(set(ranks)):
        tt=tt_svd(T,rank)
        def entry(s):
            out=[]
            for p in permutations(s):
                a=V.new_ones(1,1)
                for c,i in zip(tt.cores[:-1],p):a=a@c[:,i,:]
                out.append((a@tt.cores[-1].squeeze(-1)).flatten())
            return torch.stack(out).mean(0)
        err=(V-torch.stack([entry(s) for s in keys])).abs().sum(0)
        bounds=[float(err[:1].norm())*energy_tol,float(err[1:1+F.shape[1]].norm())*force_tol,float(err[1+F.shape[1]:].norm())*response_tol]
        accepted=all(a<=b for a,b in zip(bounds,(energy_tol,force_tol,response_tol)))
        hist.append(dict(rank=rank,energy_bound=bounds[0],force_bound=bounds[1],response_bound=bounds[2],parameters=tt.parameters,accepted=accepted))
        if accepted:return dict(required_rank=rank,history=hist)
    return dict(required_rank=None,history=hist)
