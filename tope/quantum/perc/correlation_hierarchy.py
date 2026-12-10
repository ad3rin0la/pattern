"""Nested subtractive electronic correlation charts with conservative switching.

Each region has fixed atom membership, embedding convention and electronic
state. Callbacks return full-system energy/force jets in identical units
(including link/embedding reaction forces where applicable).
"""
from dataclasses import dataclass
from time import perf_counter
import torch

@dataclass(frozen=True)
class CorrelationRegion:
    name: str
    sites: tuple
    low: object
    high: object
    score: object
    on: float=0.
    off: float=1.
    def __post_init__(self):
        if not self.name or not self.sites or len(set(self.sites))!=len(self.sites) or min(self.sites)<0 or not self.on<self.off:
            raise ValueError("invalid region")

def smooth_weight(x,on,off):
    u=((x-on)/(off-on)).clamp(0,1)
    return u**3*(10-15*u+6*u*u)

class CorrelationHierarchy:
    """E=E_base+sum w_i(E_high,i-E_low,i).

    Supply regions from outer to inner; each low method must match the
    parent high method on that region at the same boundary convention.
    Identical region energies at every overlapping geometry are essential.
    No automatic construction of link atoms or electron counts.
    """
    def __init__(self,baseline,regions):
        self.baseline=baseline;self.regions=tuple(regions)
        names=set()
        for i,r in enumerate(self.regions):
            if r.name in names:raise ValueError("duplicate region")
            names.add(r.name)
            if i and not set(r.sites)<set(self.regions[i-1].sites):
                raise ValueError("regions must be strictly nested")
    def evaluate(self,R,*,force_full=False):
        R=torch.as_tensor(R)
        if R.ndim!=2 or R.shape[1]!=3 or not R.is_floating_point():
            raise ValueError("expected floating Nx3 positions")
        timings={}
        def jet(fn,name):
            t=perf_counter()
            e,f=fn(R.detach())
            e=torch.as_tensor(e,dtype=R.dtype,device=R.device)
            f=torch.as_tensor(f,dtype=R.dtype,device=R.device)
            if e.ndim or f.shape!=R.shape or not torch.isfinite(e) or not torch.isfinite(f).all():
                raise RuntimeError("invalid jet: "+name)
            timings[name]=perf_counter()-t
            return e,f
        energy,force=jet(self.baseline,"baseline")
        x=R.detach().requires_grad_(True);parent=x.new_ones(())
        weights=[]
        for r in self.regions:
            if max(r.sites)>=len(R):raise ValueError("region index exceeds geometry")
            if force_full:parent=x.new_ones(())
            else:
                s=r.score(x)
                if s.ndim or not torch.isfinite(s):raise ValueError("invalid promotion score")
                parent=parent*smooth_weight(s,r.on,r.off)
            weights.append(parent)
        rows=[]
        for r,w in zip(self.regions,weights):
            dw=torch.autograd.grad(w,x,retain_graph=True,allow_unused=True)[0] if w.requires_grad else None
            if dw is None:dw=torch.zeros_like(x)
            w=w.detach();dw=dw.detach()
            if float(w)==0. and not bool(dw.any()):
                rows.append(dict(name=r.name,weight=0.,evaluated=False));continue
            eh,fh=jet(r.high,r.name+":high");el,fl=jet(r.low,r.name+":low")
            de=eh-el
            energy=energy+w*de
            force=force+w*(fh-fl)-de*dw
            rows.append(dict(name=r.name,weight=float(w),evaluated=True,delta_energy=float(de),
                             transition_force_norm=float((de*dw).norm())))
        return dict(energy=energy,forces=force,regions=rows,timings=timings,
                    elapsed=sum(timings.values()))
    def audit(self,R,*,energy_tol,force_tol):
        a=self.evaluate(R);b=self.evaluate(R,force_full=True)
        de=float((a["energy"]-b["energy"]).abs())
        df=float((a["forces"]-b["forces"]).norm())
        return dict(adaptive=a,reference=b,energy_error=de,force_error=df,
                    accepted=de<=energy_tol and df<=force_tol)

def energy_jet(fn):
    """Wrap a differentiable scalar energy as a conservative jet callback."""
    def evaluate(R):
        x=R.detach().requires_grad_(True);e=fn(x)
        f=-torch.autograd.grad(e,x)[0]
        return e.detach(),f.detach()
    return evaluate
