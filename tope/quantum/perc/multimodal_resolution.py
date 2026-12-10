"""Smooth order and tensor-rank promotion in fixed geometry charts."""
import torch
from torch import nn
from .multimodal_encoder import smoothstep

class ModalResolution(nn.Module):
    def __init__(self,width,base_order=2):
        super().__init__()
        self.base_order=base_order
        self.score=nn.Sequential(nn.Linear(5*width,width),nn.SiLU(),nn.Linear(width,1))
    def forward(self,x,cells,*,adaptive=True):
        if not len(cells):return x.new_zeros(0)
        size=x.new_tensor([len(c.sites if hasattr(c,"sites") else c) for c in cells])
        if not adaptive:return torch.ones_like(size)
        gate=smoothstep((self.score(x.flatten(1)).squeeze(-1)+1)/2)
        return torch.where(size<=self.base_order,torch.ones_like(gate),gate**(size-self.base_order))

def activity_proxy(order_weights,rank_gates,cutoff):
    """Differentiable effective activity, not observed operation count."""
    if not len(order_weights):return cutoff.sum()*0
    return (cutoff*order_weights*(1+rank_gates.sum((-1,-2)))).sum()

class MultimodalCandidateScores(nn.Module):
    """Separate E/F error heads for physical candidates.

    Descriptors: many-body order, operator rank, spatial level, precision
    bits, electronic fidelity index, maximum modal rank. Scores are
    log1p normalized errors. Precision rounding belongs in audits only.
    """
    def __init__(self,width=24):
        super().__init__()
        from .multimodal_encoder import MultimodalEncoder
        self.encoder=MultimodalEncoder(width)
        self.head=nn.Sequential(nn.Linear(6*width+6,width),nn.SiLU(),nn.Linear(width,2),nn.Softplus())
    def forward(self,z,R,cells,descriptors,*,charge=0,spin=0):
        h,x,cut,_=self.encoder(z,R,cells,charge=charge,spin=spin)
        pooled=(x*cut[:,None,None]).sum(0).flatten()/(1+cut.sum())
        features=torch.cat((h.mean(0),pooled))
        d=descriptors.to(features)
        if d.ndim!=2 or d.shape[1]!=6 or (d<0).any():raise ValueError("invalid candidate metadata")
        return self.head(torch.cat((features.expand(len(d),-1),torch.log1p(d)),-1))

def modal_candidate_jet(model,z,R,cells,descriptors,energies,forces,costs,*,et,ft,charge=0,spin=0,margin=0.,create_graph=False):
    """Train or audit measured candidate E/F jets on a common reference."""
    from .compression.joint_resolution import candidate_weights
    if min(et,ft)<=0 or len(energies)<2 or descriptors.shape!=(len(energies),6) or forces.shape!=(len(energies),*R.shape) or costs.shape!=energies.shape or (costs<=0).any():
        raise ValueError("invalid candidate jet")
    x=R.detach().requires_grad_(True)
    pred=model(z,x,cells,descriptors[:-1],charge=charge,spin=spin)
    target=torch.log1p(torch.stack(((energies[:-1]-energies[-1]).abs()/et,(forces[:-1]-forces[-1]).flatten(1).norm(dim=1)/ft),-1))
    w=candidate_weights(pred,margin)
    E=(w*energies).sum()
    F=(w[:,None,None]*forces).sum(0)-torch.autograd.grad(E,x,create_graph=create_graph,retain_graph=True)[0]
    de=(E-energies[-1]).abs()/et;df=(F-forces[-1]).norm()/ft
    error=pred-target
    loss=(error.square()*(1+(error<0).to(error))).mean()+torch.relu(de-1).square()+torch.relu(df-1).square()
    cost=((1-torch.exp(-w/.05))*costs).sum()/costs[-1]
    return dict(energy=E,forces=F,weights=w,loss=loss,cost_proxy=cost,scores=pred,targets=target)

def calibrated_modal_margin(model,records,*,alpha=.1,training_groups=()):
    """Group-max split conformal margin. Insufficient groups -> infinity.

    Records are dicts with group and keyword arguments for modal_candidate_jet.
    Exchangeability is necessary; does not certify blended force error.
    """
    import math
    if not 0<alpha<1 or not records or set(training_groups)&{r["group"] for r in records}:raise ValueError("invalid calibration split")
    scores={}
    for r in records:
        a=modal_candidate_jet(model,**{k:v for k,v in r.items() if k!="group"})
        v=float((a["targets"]-a["scores"]).max().clamp_min(0).detach())
        scores[r["group"]]=max(scores.get(r["group"],0.),v)
    k=math.ceil((len(scores)+1)*(1-alpha))
    return sorted(scores.values())[k-1] if k<=len(scores) else float("inf")

def modal_physical_policy(model,z,cells,descriptors,resolutions,*,charge=0,spin=0,margin=0.,reference=None,energy_tol=0.,force_tol=0.):
    """Bridge general multimodal error prediction to existing conservative
    chart policy. Every production chart must be a fixed conservative PES;
    do not pass discontinuous precision rounding or history-dependent ranks.
    """
    import math
    from .compression.smooth_resolution import SmoothResolution,Transition
    if model.training or descriptors.shape!=(len(resolutions),6) or len(resolutions)<2 or math.isnan(margin) or margin<0:
        raise ValueError("frozen model and matching chart metadata required")
    desc=descriptors.detach().clone()
    def score(x,i):
        v=model(z,x,cells,desc[:-1],charge=charge,spin=spin)[i]+margin
        if math.isinf(margin):return x.sum()*0+1.
        g=smoothstep((v-math.log1p(.5))/(math.log(2)-math.log1p(.5)))
        return 1-(1-g[0])*(1-g[1])
    transitions=[Transition(lambda x,i=i:score(x,i),0.,1.) for i in range(len(resolutions)-1)]
    return SmoothResolution(resolutions,transitions,reference=reference,energy_tol=energy_tol,force_tol=force_tol)
