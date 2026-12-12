"""Separate held-out errors for energy, force, response and coefficients."""
from dataclasses import dataclass
import math
import torch

@dataclass(frozen=True)
class GlobalTolerance:
    energy: float
    force: float
    response: float
    coefficients: float
    def __post_init__(self):
        if any(not math.isfinite(x) or x<=0 for x in (self.energy,self.force,self.response,self.coefficients)):
            raise ValueError("positive finite tolerances required")

@dataclass(frozen=True)
class GlobalAudit:
    energy: float
    force: float
    response: float
    coefficients: float
    accepted: bool

def _error(a,b):
    x=torch.as_tensor(a);y=torch.as_tensor(b,device=x.device)
    if x.shape!=y.shape or not x.numel() or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("invalid or missing comparison")
    return float((x-y).norm())

def global_audit(candidate,reference,tolerance):
    """Inputs are matched dictionaries; forces and response use L2 norms.

    Coefficient error is L2 across identical subset keys. No missing
    component is treated as zero. The reference must be independent.
    """
    names=("energy","forces","response","coefficients")
    if any(k not in candidate or k not in reference for k in names):raise ValueError("all four audit targets required")
    a,b=candidate["coefficients"],reference["coefficients"]
    if set(a)!=set(b) or not a:raise ValueError("coefficient keys differ")
    de=_error(candidate["energy"],reference["energy"])
    df=_error(candidate["forces"],reference["forces"])
    dr=_error(candidate["response"],reference["response"])
    dc=math.sqrt(sum(_error(a[k],b[k])**2 for k in a))
    return GlobalAudit(de,df,dr,dc,de<=tolerance.energy and df<=tolerance.force and dr<=tolerance.response and dc<=tolerance.coefficients)

def normalized_errors(a,tol):
    return (a.energy/tol.energy,a.force/tol.force,a.response/tol.response,a.coefficients/tol.coefficients)
