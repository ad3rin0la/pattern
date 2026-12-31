"""Trainable, geometry-only CCANN error scores and empirical calibration.

Targets are measured candidate errors, not attention weights. At inference
the score is a fixed differentiable function of geometry. Training and
calibration groups must be disjoint; no coverage guarantee from tiny data.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from ..layers import QCCANN
from .smooth_resolution import Transition,ladder_weights,SmoothResolution


class ResolutionCCANN(nn.Module):
    """Invariant atom/cell message passing, per-cell and pooled score heads.

    Outputs nonnegative log1p normalized error scores, one per promotion.
    Fixed candidate cells and atom types; no dependence on prior MD history.
    """
    def __init__(self,levels,width=24,length_scale=4.):
        super().__init__()
        if levels<1 or width<1 or not math.isfinite(length_scale) or length_scale<=0:
            raise ValueError("invalid score dimensions")
        self.levels=levels;self.length_scale=length_scale
        self.atom=nn.Embedding(119,width)
        self.geo=nn.Sequential(nn.Linear(5,width),nn.SiLU(),nn.Linear(width,width))
        self.up=QCCANN(width,width,attention=True)
        self.down=QCCANN(width,width,attention=True)
        self.readout=nn.Sequential(nn.Linear(2*width,width),nn.SiLU(),nn.Linear(width,levels))
        self.cell_readout=nn.Linear(width,levels)

    def forward(self,z,r,cells,*,local=False):
        if r.shape!=(len(z),3) or z.dtype!=torch.long or not len(z) or torch.any((z<1)|(z>118)):
            raise ValueError("invalid atoms")
        h=self.atom(z);src=[];dst=[];features=[]
        for k,c in enumerate(cells):
            ids=tuple(c.sites) if hasattr(c,"sites") else tuple(c)
            if len(ids)<2 or len(set(ids))!=len(ids) or min(ids)<0 or max(ids)>=len(z):
                raise ValueError("invalid score cell")
            x=r[list(ids)];i,j=torch.triu_indices(len(ids),len(ids),offset=1,device=r.device)
            d=(x[i]-x[j]).square().sum(-1)/self.length_scale**2
            # Smooth invariant features, including short-contact sensitivity.
            v=torch.stack([d.mean(),d.square().mean(),torch.exp(-d).mean(),
                          (1+d).reciprocal().mean(),d.new_tensor(math.log(len(ids)))])
            features.append(h[list(ids)].mean(0)+self.geo(v.to(h)))
            src.extend(ids);dst.extend([k]*len(ids))
        if not features:raise ValueError("nonempty cell set required")
        v=torch.stack(features);s=torch.tensor(src,device=r.device);t=torch.tensor(dst,device=r.device)
        maps=h.new_ones((len(s),1,1))
        v=v+self.up(h[:,None],s,t,maps,v[:,None])[:,0]
        h=h+self.down(v[:,None],t,s,maps,h[:,None])[:,0]
        pred=torch.nn.functional.softplus(self.readout(torch.cat((h.mean(0),v.mean(0)))))
        # Local scores are latent diagnostics; global supervision alone does
        # not identify a unique attribution of nonadditive force errors.
        return (pred,torch.nn.functional.softplus(self.cell_readout(v))) if local else pred


@dataclass(frozen=True)
class ResolutionRecord:
    z: torch.Tensor
    positions: torch.Tensor
    cells: tuple
    energies: torch.Tensor  # ascending candidate resolutions, last reference
    forces: torch.Tensor
    group: str
    provenance: str
    costs: torch.Tensor

    def __post_init__(self):
        k=len(self.energies)
        if k<2 or self.energies.ndim!=1 or self.forces.shape!=(k,*self.positions.shape) or self.costs.shape!=(k,):
            raise ValueError("candidate label shapes disagree")
        if not self.group or not self.provenance or any(not torch.isfinite(x).all() for x in (self.energies,self.forces,self.costs)) or torch.any(self.costs<=0):
            raise ValueError("finite labels, positive costs and provenance required")


def normalized_errors(record,energy_tol,force_tol):
    if energy_tol<=0 or force_tol<=0:raise ValueError("positive tolerances required")
    de=(record.energies[:-1]-record.energies[-1]).abs()/energy_tol
    df=(record.forces[:-1]-record.forces[-1]).flatten(1).norm(dim=1)/force_tol
    # Sum is a conservative scalarization of the two measured ratios.
    return de+df


def score_loss(model,record,energy_tol,force_tol):
    target=torch.log1p(normalized_errors(record,energy_tol,force_tol))
    pred=model(record.z,record.positions,record.cells)
    if pred.shape!=target.shape:raise ValueError("wrong number of promotion heads")
    # Extra penalty for underpredicting the required resolution.
    d=pred-target.to(pred)
    return (d.square()*(1+2*(d<0).to(d))).mean()


def empirical_margin(model,records,*,energy_tol,force_tol,training_groups=()):
    """Worst observed one-sided log-error residual per head on calibration groups."""
    if not records or set(training_groups)&{r.group for r in records}:
        raise ValueError("calibration groups must be nonempty and disjoint from training")
    with torch.no_grad():
        return torch.stack([torch.log1p(normalized_errors(r,energy_tol,force_tol)).to(r.positions)
                            -model(r.z,r.positions,r.cells) for r in records]).amax(0).clamp_min(0).detach()


def learned_transitions(model,z,cells,margin,*,low=.5,high=1.):
    """Freeze model before production; gates act on calibrated log1p errors."""
    if margin.shape!=(model.levels,) or torch.any(margin<0) or not torch.isfinite(margin).all() or not 0<=low<high:
        raise ValueError("invalid calibration margin or interval")
    cells=tuple(cells);margin=margin.detach().clone()
    return tuple(Transition(lambda r,i=i:model(z,r,cells)[i]+margin[i].to(r),
                 math.log1p(low),math.log1p(high)) for i in range(model.levels))


def adaptive_prediction(model,record,margin,*,create_graph=False):
    """Differentiate gates while using measured E/F labels at this geometry.

    The candidate labels are fixed local first-order jets, not differentiable
    reference solvers. The transition term is included exactly at the label.
    """
    r=record.positions.detach().requires_grad_(True)
    transitions=learned_transitions(model,record.z,record.cells,margin)
    w=ladder_weights(r,transitions)
    e=(w*record.energies).sum()
    g=torch.autograd.grad(e,r,create_graph=create_graph,retain_graph=True)[0]
    f=(w.reshape((-1,1,1))*record.forces).sum(0)-g
    return e,f,w


def adaptive_loss(model,record,margin,energy_tol,force_tol,*,cost_weight=.01):
    """Optional differentiable fine-tuning: physical violations + cost proxy.

    Both candidates are evaluated inside an overlap. The smooth activity
    proxy approximates but does not measure wall-clock cost.
    Recalibrate on independent data after fine-tuning.
    """
    e,f,w=adaptive_prediction(model,record,margin,create_graph=True)
    de=(e-record.energies[-1]).abs()/energy_tol
    df=(f-record.forces[-1]).norm()/force_tol
    proxy=((1-torch.exp(-w/.05))*record.costs).sum()/record.costs[-1]
    return torch.relu(de-1).square()+torch.relu(df-1).square()+cost_weight*proxy


def evaluate_records(model,records,margin,*,energy_tol,force_tol):
    results=[]
    for r in records:
        e,f,w=adaptive_prediction(model,r,margin)
        de=float((e-r.energies[-1]).abs());df=float((f-r.forces[-1]).norm())
        ratios=normalized_errors(r,energy_tol,force_tol)
        predicted=(model(r.z,r.positions,r.cells)+margin.to(r.positions)).detach()
        results.append({"group":r.group,"energy_error":de,"force_error":df,
             "passed":de<=energy_tol and df<=force_tol,
             "score_covered":bool((predicted>=torch.log1p(ratios)-1e-10).all()),
             "weights":w.detach().tolist(),
             "active_cost_proxy":float(r.costs[w.detach()!=0].sum()),
             "reference_cost_proxy":float(r.costs[-1])})
    return results
