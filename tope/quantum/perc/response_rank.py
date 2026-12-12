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
