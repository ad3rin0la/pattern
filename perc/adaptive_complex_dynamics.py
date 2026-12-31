"""Conservative fixed-union energy chart and reference velocity Verlet."""
import math
import torch
from .adaptive_complex import canonical
from .topology_transport import smooth_gate

class AdaptiveCellPotential:
    def __init__(self,baseline,coefficients,scores,*,lo=0.,hi=1.):
        self.baseline=baseline
        self.coefficients={canonical(c):fn for c,fn in coefficients.items()}
        self.scores={canonical(c):fn for c,fn in scores.items()}
        if set(self.coefficients)!=set(self.scores) or not lo<hi:raise ValueError("fixed chart support mismatch")
        self.lo=lo;self.hi=hi

    def __call__(self,R):
        e=self.baseline(R)
        for c,fn in self.coefficients.items():
            w=smooth_gate(self.scores[c](R),self.lo,self.hi)
            e=e+w*fn(R)
        if e.ndim!=0:raise ValueError("scalar total energy required")
        return e

def energy_force(potential,R,*,create_graph=False):
    # Keep input graph if already differentiable; no detach of gates.
    with torch.enable_grad():
        x=R if R.requires_grad else R.detach().requires_grad_(True)
        e=potential(x)+0*x.sum()
        f=-torch.autograd.grad(e,x,create_graph=create_graph)[0]
    return e,f

def verlet(potential,R,V,mass,dt,steps,*,audit=None):
    """Fixed differentiable PES, caller-supplied consistent units.
    audit(R,E,F) may abort; never silently switch chart midtrajectory."""
    if R.ndim!=2 or V.shape!=R.shape or mass.shape!=(len(R),) or not torch.isfinite(mass).all() or (mass<=0).any() or not math.isfinite(dt) or dt<=0 or steps<0:
        raise ValueError("invalid dynamics controls")
    r=R.detach().clone();v=V.detach().clone();m=mass[:,None]
    records=[]
    for i in range(steps+1):
        e,f=energy_force(potential,r);e=e.detach();f=f.detach()
        if not torch.isfinite(e) or not torch.isfinite(f).all():raise RuntimeError("nonfinite dynamics")
        if audit is not None and not audit(r,e,f):raise RuntimeError("dynamics audit failed")
        records.append((r.clone(),v.clone(),float(e+(m*v*v).sum()/2)))
        if i==steps:break
        half=v+dt*f/(2*m);r=r+dt*half
        _,fnext=energy_force(potential,r);v=half+dt*fnext.detach()/(2*m)
    return records
