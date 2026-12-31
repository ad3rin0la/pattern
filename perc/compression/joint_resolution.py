"""Joint candidate and local-cell resolution training with conservative gates.

Candidate descriptors: (fragment order, rank, spatial level, precision bits).
All candidate energies must represent the same target and share units and
energy zero. The last candidate is the reference. Calibration is group-wise,
not a proof of accuracy outside the calibrated distribution.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from .learned_resolution import ResolutionCCANN, ResolutionRecord
from .smooth_resolution import smooth_gate, torch_energy_forces


@dataclass(frozen=True)
class JointRecord:
    record: ResolutionRecord
    descriptors: torch.Tensor
    local_energy: torch.Tensor = None  # signed irreducible coefficients
    local_force: torch.Tensor = None   # padded force coefficients
    correlation: torch.Tensor = None  # log1p normalized correlation diagnostics

    def __post_init__(self):
        r=self.record;k=len(r.energies);n=len(r.cells)
        if self.descriptors.shape!=(k,4) or not torch.isfinite(self.descriptors).all():
            raise ValueError("expected candidate descriptors (K,4)")
        if torch.any(self.descriptors[:,[0,1,3]]<=0) or torch.any(self.descriptors[:,2]<0):
            raise ValueError("invalid candidate descriptors")
        if (self.local_energy is None)!=(self.local_force is None):
            raise ValueError("supply both local labels or neither")
        if self.local_energy is not None:
            if self.local_energy.shape!=(n,) or self.local_force.shape!=(n,*r.positions.shape):
                raise ValueError("local coefficient labels must match cell order")
            if not torch.isfinite(self.local_energy).all() or not torch.isfinite(self.local_force).all():
                raise ValueError("nonfinite local labels")
        if self.correlation is not None and (self.correlation.shape!=(2,) or not torch.isfinite(self.correlation).all() or torch.any(self.correlation<0)):
            raise ValueError("expected two nonnegative correlation labels")


class JointResolutionCCANN(nn.Module):
    """Shared QCCANN, candidate-conditioned separate E/F heads and local labels.

    Electronic correlation is an auxiliary predicted feature: no expensive
    electronic solve or detached electronic diagnostic inside an MD gate.
    """
    def __init__(self,width=24,length_scale=4.):
        super().__init__()
        self.backbone=ResolutionCCANN(width,width=width,length_scale=length_scale)
        self.correlation=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,2),nn.Softplus())
        self.candidate=nn.Sequential(nn.Linear(width+6,width),nn.SiLU(),nn.Linear(width,2),nn.Softplus())
        self.local=nn.Sequential(nn.Linear(width+2,width),nn.SiLU(),nn.Linear(width,2))

    def forward(self,z,r,cells,descriptors):
        h,v=self.backbone(z,r,cells,local=True)
        c=self.correlation(h)
        d=descriptors.to(h)
        d=torch.log1p(d)/d.new_tensor([2.,6.,2.,5.])
        x=torch.cat((h.expand(len(d),-1),c.expand(len(d),-1),d),dim=-1)
        local=self.local(torch.cat((v,c.expand(len(v),-1)),dim=-1))
        return self.candidate(x),torch.stack((local[:,0],torch.nn.functional.softplus(local[:,1])),dim=-1),c


def targets(sample,et,ft):
    if not math.isfinite(et) or not math.isfinite(ft) or min(et,ft)<=0:
        raise ValueError("positive finite tolerances required")
    r=sample.record
    de=(r.energies[:-1]-r.energies[-1]).abs()/et
    df=(r.forces[:-1]-r.forces[-1]).flatten(1).norm(dim=1)/ft
    return torch.log1p(torch.stack((de,df),dim=-1))


def prediction(model,sample,positions=None):
    r=sample.record
    return model(r.z,r.positions if positions is None else positions,r.cells,sample.descriptors[:-1])


def supervised_loss(model,sample,et,ft,*,local_weight=.25,correlation_weight=.1):
    pred,local,c=prediction(model,sample);t=targets(sample,et,ft).to(pred)
    d=pred-t
    loss=(d.square()*(1+1*(d<0).to(d))).mean()
    if sample.local_energy is not None:
        # Signed log transform preserves the sign of irreducible interactions.
        e=sample.local_energy/et
        f=sample.local_force.flatten(1).norm(dim=1)/ft
        labels=torch.stack((e.sign()*torch.log1p(e.abs()),torch.log1p(f)),dim=-1).to(local)
        loss=loss+local_weight*(local-labels).square().mean()
    if sample.correlation is not None:
        loss=loss+correlation_weight*(c-sample.correlation.to(c)).square().mean()
    return loss


def ensemble_prediction(models,sample,positions=None,*,uncertainty_weight=1.,epsilon=1e-12):
    """Smooth mean plus standard deviation; epsilon avoids zero variance cusp."""
    if not models or uncertainty_weight<0 or epsilon<=0:raise ValueError("invalid ensemble")
    values=torch.stack([prediction(m,sample,positions)[0] for m in models])
    mu=values.mean(0)
    sigma=((values-mu).square().mean(0)+epsilon).sqrt()
    return mu+uncertainty_weight*sigma,mu,sigma


def calibrate_ensemble(models,records,et,ft,*,training_groups=(),alpha=None,uncertainty_weight=1.):
    """Group-max residual across candidates and both heads.

    alpha=None: empirical max. alpha provided: split-conformal order
    statistic under exchangeability of whole groups. If too few groups,
    return +inf (force reference); no fabricated finite confidence bound.
    """
    if not records or set(training_groups)&{s.record.group for s in records}:
        raise ValueError("calibration groups must be disjoint")
    groups={}
    with torch.no_grad():
        for s in records:
            pred,_,_=ensemble_prediction(models,s,uncertainty_weight=uncertainty_weight)
            v=(targets(s,et,ft).to(pred)-pred).amax().clamp_min(0)
            groups.setdefault(s.record.group,[]).append(v)
    scores=torch.stack([torch.stack(v).max() for v in groups.values()]).sort().values
    if alpha is None:return scores[-1]
    if not 0<alpha<1:raise ValueError("invalid alpha")
    k=math.ceil((len(scores)+1)*(1-alpha))
    return scores[k-1] if k<=len(scores) else scores.new_tensor(float("inf"))


def candidate_weights(scores,margin=0.,*,low=.5,high=1.):
    """Any one of the two error heads may promote a candidate.

    Sequential candidates are ordered by the caller. Weights do not
    imply that errors are monotonic with order/rank/precision.
    """
    if scores.ndim!=2 or scores.shape[1]!=2 or not 0<=low<high:
        raise ValueError("invalid scores or transition limits")
    if torch.isinf(torch.as_tensor(margin)).any():
        return torch.cat((scores[:,0]*0,scores.new_ones(1)))
    g=smooth_gate(scores+margin,math.log1p(low),math.log1p(high))
    promote=1-(1-g[:,0])*(1-g[:,1])
    remain=scores.new_ones(());out=[]
    for p in promote:
        out.append(remain*(1-p));remain=remain*p
    return torch.stack([*out,remain])


def joint_prediction(models,sample,margin=0.,*,create_graph=False,low=.5,high=1.,uncertainty_weight=1.):
    r=sample.record;x=r.positions.detach().requires_grad_(True)
    s,_,_=ensemble_prediction(models,sample,x,uncertainty_weight=uncertainty_weight)
    w=candidate_weights(s,margin,low=low,high=high)
    e=(w*r.energies).sum()
    grad=torch.autograd.grad(e,x,create_graph=create_graph,retain_graph=True)[0]
    f=(w[:,None,None]*r.forces).sum(0)-grad
    return e,f,w


def joint_loss(model,sample,et,ft,*,cost_weight=.1,margin=0.,activity_scale=.05):
    """Train using actual blended force jets, including transition forces.

    Proxy counts both active charts in the overlap. Actual measured or
    algorithmic cost labels should include all dependency work.
    """
    r=sample.record
    e,f,w=joint_prediction([model],sample,margin,create_graph=True)
    de=(e-r.energies[-1]).abs()/et;df=(f-r.forces[-1]).norm()/ft
    proxy=((1-torch.exp(-w/activity_scale))*r.costs).sum()/r.costs[-1]
    return torch.relu(de-1).square()+torch.relu(df-1).square()+cost_weight*proxy


def local_weights(local_scores,*,energy_budget=1.,force_budget=1.,low=.5,high=1.):
    """Allocate normalized omitted-cell budgets, then gate each local term.

    Inputs: signed log1p energy and nonnegative log1p force norm. Budget
    is divided among cells; triangle inequality controls fixed-gate error
    only if labels are exact. Transition forces must be audited separately.
    """
    if local_scores.ndim!=2 or local_scores.shape[1]!=2 or min(energy_budget,force_budget)<=0:
        raise ValueError("invalid local scores")
    n=len(local_scores)
    if not n:return local_scores[:,0]
    e=torch.expm1(local_scores[:,0].abs())/(energy_budget/n)
    f=torch.expm1(local_scores[:,1])/(force_budget/n)
    g=smooth_gate(torch.stack((e,f),-1),low,high)
    return 1-(1-g[:,0])*(1-g[:,1])


def local_jet_prediction(model,sample,base_indices,*,create_graph=False):
    """Local MBE gate: each supervised coefficient is an energy/force jet.

    base_indices retained unconditionally. Remaining terms are gated.
    Computing a true fragment coefficient needs its subset dependency
    calculations; this routine is not a claim of cheap coefficient access.
    """
    if sample.local_energy is None:raise ValueError("local labels required")
    r=sample.record;x=r.positions.detach().requires_grad_(True)
    _,local,_=prediction(model,sample,x)
    keep=torch.ones(len(local),dtype=torch.bool,device=x.device)
    keep[list(base_indices)]=False
    weights=torch.ones_like(local[:,0])
    weights[keep]=local_weights(local[keep])
    e=(weights*sample.local_energy).sum()
    g=torch.autograd.grad(e,x,create_graph=create_graph,retain_graph=True,allow_unused=True)[0] if e.requires_grad else None
    f=(weights[:,None,None]*sample.local_force).sum(0)
    if g is not None:f=f-g
    return e,f,weights


def local_potential(model,z,cells,descriptors,base_indices,coefficient_callbacks):
    """Production scalar potential from fixed smooth cell energy callbacks.

    Active coefficient callbacks may be cached/learned or exact; their
    dependency cost must be tracked externally. Gate network stays fixed.
    """
    cells=tuple(cells);callbacks=tuple(coefficient_callbacks)
    if len(cells)!=len(callbacks):raise ValueError("one callback per cell")
    base=set(base_indices)
    def energy(x):
        _,scores,_=model(z,x,cells,descriptors[:-1])
        ids=[i for i in range(len(cells)) if i not in base]
        g=local_weights(scores[ids])
        weights={i:g[j] for j,i in enumerate(ids)}
        e=x.sum()*0
        for i,callback in enumerate(callbacks):
            w=weights.get(i,x.new_ones(()))
            if w.detach().item()!=0.:e=e+w*callback(x)
        return e
    return torch_energy_forces(energy)


def evaluate_joint(models,samples,margin,et,ft,*,low=.5,high=1.):
    out=[]
    for s in samples:
        e,f,w=joint_prediction(models,s,margin,low=low,high=high)
        r=s.record
        de=float((e-r.energies[-1]).abs().detach());df=float((f-r.forces[-1]).norm().detach())
        active=w.detach()!=0
        pred,mu,std=ensemble_prediction(models,s)
        out.append(dict(group=r.group,energy_error=de,force_error=df,passed=de<=et and df<=ft,
            covered=bool((pred.detach()+margin>=targets(s,et,ft)-1e-10).all()),
            weights=w.detach().tolist(),cost=float(r.costs[active].sum()/r.costs[-1]),
            uncertainty=float(std.detach().mean())))
    return out


class JointPolicy:
    """Production adapter for FIXED, individually conservative candidate charts.

    Geometry-only ensemble; no precision rounding charts or mutable rank
    choices hidden inside callbacks. Keep models frozen during production.
    """
    def __init__(self,models,z,cells,descriptors,resolutions,margin,*,low=.5,high=1.,
                 reference=None,energy_tol=0.,force_tol=0.,uncertainty_weight=1.):
        self.models=tuple(models);self.z=z;self.cells=tuple(cells)
        self.descriptors=descriptors.detach().clone();self.resolutions=tuple(resolutions)
        self.margin=torch.as_tensor(margin).detach().clone()
        self.low=low;self.high=high;self.reference=reference
        self.energy_tol=energy_tol;self.force_tol=force_tol;self.uncertainty_weight=uncertainty_weight
        if not self.models or len(self.resolutions)<2 or self.descriptors.shape!=(len(self.resolutions),4):
            raise ValueError("candidate chart metadata mismatch")
        if torch.isnan(self.margin).any() or torch.any(self.margin<0):raise ValueError("invalid margin")
        for m in self.models:
            if m.training:raise ValueError("put score models in eval mode before production")

    def weights(self,x):
        values=torch.stack([m(self.z,x,self.cells,self.descriptors[:-1])[0] for m in self.models])
        mu=values.mean(0);std=((values-mu).square().mean(0)+1e-12).sqrt()
        return candidate_weights(mu+self.uncertainty_weight*std,self.margin.to(mu),low=self.low,high=self.high)

    def evaluate(self,r,*,audit=False):
        from .smooth_resolution import AdaptiveResult,audit_result,_gradient
        with torch.enable_grad():
            x=r.detach().requires_grad_(True);w=self.weights(x)
            dw=torch.stack([_gradient(v,x) for v in w]).detach();w=w.detach()
        e=r.new_zeros(());f=torch.zeros_like(r);switch=torch.zeros_like(r);active=[]
        for i,chart in enumerate(self.resolutions):
            if w[i]==0 and not torch.any(dw[i]):continue
            v,g=chart.energy_forces(r.detach())
            v=torch.as_tensor(v,dtype=r.dtype,device=r.device);g=torch.as_tensor(g,dtype=r.dtype,device=r.device)
            if v.ndim or g.shape!=r.shape or not torch.isfinite(v) or not torch.isfinite(g).all():
                raise RuntimeError("invalid candidate chart")
            e=e+w[i]*v;f=f+w[i]*g;switch=switch-v*dw[i];active.append(chart.name)
        f=f+switch;report=None
        if audit:
            if self.reference is None:raise ValueError("no reference auditor")
            report=audit_result(e,f,switch,self.reference,r,energy_tol=self.energy_tol,force_tol=self.force_tol)
            if not report.accepted:raise RuntimeError("physical audit failed: "+str(report))
        return AdaptiveResult(e,f,w,switch,tuple(active),report)

    def energy_forces(self,r):
        a=self.evaluate(r);return a.energy,a.forces
