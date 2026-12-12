"""Conservative jointly adaptive range/order/rank charts.

Calibration is a grouped empirical conformal bound on normalized error
scores, not a universal guarantee. Keep fixed chart definitions and
frozen score functions during production. Never hard-switch an active
energy on a failed audit; raise and let caller handle dynamics safely.
"""
from dataclasses import dataclass
import math
import torch
from .compression.smooth_resolution import Resolution,SmoothResolution,torch_energy_forces,smooth_gate
from .global_error_audit import global_audit,normalized_errors

@dataclass(frozen=True)
class GlobalChart:
    name: str
    radius: float
    order: int
    rank: int
    depth: int
    energy: object
    def __post_init__(self):
        if not self.name or not math.isfinite(self.radius) or self.radius<=0 or min(self.order,self.rank,self.depth)<1 or not callable(self.energy):
            raise ValueError("invalid global chart")

def calibrate_global_margin(records,tolerance,*,alpha=.1,training_groups=()):
    """records: (group, candidate, reference, predicted four scores)."""
    if not 0<alpha<1 or not records:raise ValueError("invalid calibration")
    g={}
    for group,candidate,reference,pred in records:
        if group in training_groups:raise ValueError("calibration leakage")
        p=torch.as_tensor(pred)
        if p.shape!=(4,) or not torch.isfinite(p).all() or (p<0).any():raise ValueError("invalid predicted scores")
        target=p.new_tensor(normalized_errors(global_audit(candidate,reference,tolerance),tolerance))
        g[group]=max(g.get(group,0.),float((target-p).max().clamp_min(0)))
    k=math.ceil((len(g)+1)*(1-alpha))
    return sorted(g.values())[k-1] if k<=len(g) else float("inf")

class AdaptiveGlobalRange:
    """Blend nested full-energy charts with C2 conservative transitions.

    score(R,index) returns four smooth nonnegative normalized predicted
    errors. Infinity margin promotes deterministically to final chart.
    The actual blended response/coefficient audit is supplied by caller:
    averaging response tensors is not generally physically valid.
    """
    def __init__(self,charts,score,*,margin=float("inf"),tolerance=None):
        self.charts=tuple(charts);self.score=score;self.margin=margin;self.tolerance=tolerance
        if not self.charts or math.isnan(margin) or margin<0:raise ValueError("invalid charts/margin")
        dims=lambda c:(c.radius,c.order,c.rank,c.depth)
        for a,b in zip(self.charts,self.charts[1:]):
            if not all(x<=y for x,y in zip(dims(a),dims(b))) or dims(a)==dims(b):raise ValueError("nested chart metadata required")
        resolutions=[Resolution(c.name,c.order,c.rank,c.depth,torch_energy_forces(c.energy)) for c in self.charts]
        def gate(R,i):
            if math.isinf(margin):return R.sum()*0+1.
            p=self.score(R,i)
            if p.shape!=(4,) or not torch.isfinite(p).all() or (p<0).any():raise ValueError("invalid global score")
            q=smooth_gate(p+margin,.5,1.)
            return 1-(1-q).prod()
        self.policy=SmoothResolution(resolutions,[lambda R,i=i:gate(R,i) for i in range(len(resolutions)-1)])
    def evaluate(self,R,*,audit=False,candidate=None,reference=None):
        a=self.policy.evaluate(R)
        if audit:
            if self.tolerance is None or candidate is None or reference is None:raise ValueError("audit requires independent four-target callbacks")
            c=dict(candidate(R));c.update(energy=a.energy,forces=a.forces)
            report=global_audit(c,reference(R),self.tolerance)
            if not report.accepted:raise RuntimeError("global audit failed: "+str(report))
            from dataclasses import replace
            a=replace(a,audit=report)
        return a
    def energy_forces(self,R):
        a=self.evaluate(R);return a.energy,a.forces
