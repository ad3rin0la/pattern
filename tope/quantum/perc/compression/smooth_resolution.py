"""Geometry-controlled adaptive potentials on a common physical phase space.

No history-dependent model switching is hidden in an energy evaluation.
Candidate charts, scores, energy offsets and units must be fixed before
production. All gate scores must be smooth functions of geometry.
"""
from dataclasses import dataclass
import math
import torch


def smooth_gate(score, low, high):
    """C2 compact transition, identically zero/one beyond endpoints."""
    if not math.isfinite(low) or not math.isfinite(high) or not low<high:
        raise ValueError("invalid gate interval")
    x=((score-low)/(high-low)).clamp(0,1)
    return x**3*(10+x*(-15+6*x))


@dataclass(frozen=True)
class Transition:
    score: object
    low: float
    high: float

    def __call__(self,r):
        s=self.score(r)
        if not isinstance(s,torch.Tensor) or s.ndim or not torch.isfinite(s):
            raise ValueError("expected finite scalar score")
        return smooth_gate(s,self.low,self.high)


@dataclass(frozen=True)
class Resolution:
    name: str
    order: int
    rank: int
    spatial_level: int
    energy_forces: object

    def __post_init__(self):
        if self.order<1 or self.rank<1 or self.spatial_level<0:
            raise ValueError("invalid resolution")


def ladder_weights(r,transitions):
    """Nested promotions: w_j=prod(g[:j])*(1-g[j]), last=prod(g).

    Weights are nonnegative, sum to one, and can overlap in transition
    regions. This is a deterministic coordinate function, not a scheduler.
    """
    remaining=r.new_ones(())
    weights=[]
    for transition in transitions:
        g=transition(r)
        weights.append(remaining*(1-g))
        remaining=remaining*g
    return torch.stack([*weights,remaining])


def _gradient(y,x):
    if not y.requires_grad:return torch.zeros_like(x)
    v=torch.autograd.grad(y,x,retain_graph=True,allow_unused=True)[0]
    return torch.zeros_like(x) if v is None else v


def weights_and_gradients(r,transitions):
    r=r.detach().requires_grad_(True)
    weights=ladder_weights(r,transitions)
    return weights.detach(),torch.stack([_gradient(w,r) for w in weights]).detach()


def torch_energy_forces(energy):
    """Adapt a differentiable scalar potential to a (E,F) callback."""
    def evaluate(r):
        with torch.enable_grad():
            x=r.detach().requires_grad_(True)
            e=energy(x)
            return e.detach(),-_gradient(e,x).detach()
    return evaluate


@dataclass(frozen=True)
class Audit:
    energy_error: float
    force_error: float
    transition_force: float
    accepted: bool


@dataclass(frozen=True)
class AdaptiveResult:
    energy: torch.Tensor
    forces: torch.Tensor
    weights: torch.Tensor
    transition_forces: torch.Tensor
    active: tuple
    audit: object = None


def audit_result(energy,forces,transition_forces,reference,r,*,energy_tol,force_tol):
    if not all(math.isfinite(t) and t>=0 for t in (energy_tol,force_tol)):
        raise ValueError("invalid audit tolerances")
    e,f=reference(r)
    e=torch.as_tensor(e,dtype=r.dtype,device=r.device)
    f=torch.as_tensor(f,dtype=r.dtype,device=r.device)
    if e.ndim or f.shape!=r.shape or not torch.isfinite(e) or not torch.isfinite(f).all():
        raise ValueError("invalid reference")
    de=float((energy-e).abs())
    df=float(torch.linalg.vector_norm(forces-f))
    drift=float(torch.linalg.vector_norm(transition_forces))
    return Audit(de,df,drift,de<=energy_tol and df<=force_tol)


class SmoothResolution:
    """Mix complete scalar energies, with conservative transition forces.

    Each callback must return energy and its negative coordinate gradient
    in common units and on the SAME coordinates. Mixing separately solved
    energies is not equivalent to solving a mixed electronic Hamiltonian.
    """
    def __init__(self,resolutions,transitions,*,reference=None,energy_tol=0.,force_tol=0.):
        self.resolutions=tuple(resolutions);self.transitions=tuple(transitions)
        if not self.resolutions or len(self.transitions)!=len(self.resolutions)-1:
            raise ValueError("one transition between successive resolutions required")
        if len({x.name for x in self.resolutions})!=len(self.resolutions):
            raise ValueError("duplicate resolution names")
        self.reference=reference;self.energy_tol=energy_tol;self.force_tol=force_tol

    def evaluate(self,r,*,audit=False):
        if not torch.isfinite(r).all() or not r.is_floating_point():
            raise ValueError("finite real coordinates required")
        with torch.enable_grad():
            w,dw=weights_and_gradients(r,self.transitions)
        e=r.new_zeros(());f=torch.zeros_like(r);switch=torch.zeros_like(r)
        active=[]
        for i,model in enumerate(self.resolutions):
            # The C2 gate has zero gradient at inactive endpoints. Skip only
            # exact zeros, never threshold a small nonzero weight.
            if w[i]==0 and not torch.any(dw[i]):continue
            v,g=model.energy_forces(r.detach())
            v=torch.as_tensor(v,dtype=r.dtype,device=r.device)
            g=torch.as_tensor(g,dtype=r.dtype,device=r.device)
            if v.ndim or g.shape!=r.shape or not torch.isfinite(v) or not torch.isfinite(g).all():
                raise RuntimeError("invalid candidate energy/forces: "+model.name)
            e=e+w[i]*v;f=f+w[i]*g;switch=switch-v*dw[i]
            active.append(model.name)
        f=f+switch
        report=None
        if audit:
            if self.reference is None:raise ValueError("no reference auditor supplied")
            report=audit_result(e,f,switch,self.reference,r,energy_tol=self.energy_tol,force_tol=self.force_tol)
            if not report.accepted:
                raise RuntimeError("physical audit failed: "+str(report))
        return AdaptiveResult(e,f,w,switch,tuple(active),report)

    def energy_forces(self,r):
        a=self.evaluate(r);return a.energy,a.forces


def ccann_resolution(model,z,cells,*,name,rank,spatial_level=0,**context):
    """A fixed cell candidate set; promote body order via the smooth ladder."""
    cells=tuple(cells)
    return Resolution(name,max((len(c.sites) for c in cells),default=1),rank,
        spatial_level,torch_energy_forces(lambda r:model(z,r,cells,**context)))


def lifted_spatial_resolution(hierarchy,level,coarse_energy,*,residual_energy=None,name=None):
    """Coarse potential on full coordinates with optional unresolved energy.

    Never discards positions/momenta. coarse_energy(Q) and
    residual_energy(x-PQ,Q) must together specify a stable target model.
    """
    def energy(r):
        p=hierarchy.embedding(level).to(r);x=hierarchy.masses.to(r).sqrt()[:,None]*r
        q=p.T@x
        e=coarse_energy(q)
        if residual_energy is not None:e=e+residual_energy(x-p@q,q)
        return e
    return Resolution(name or f"spatial-{level}",1,1,level,torch_energy_forces(energy))


def harmonic_free_energy_correction(stiffness,beta):
    """Compensate Gaussian unresolved-mode entropy in a canonical marginal.

    K must be positive definite on actual unresolved coordinates (not a
    singular projector). Constant normalization is omitted. -logdet(K)/2β
    cancels the determinant factor from integrating exp(-β y^T K y/2).
    """
    if beta<=0 or stiffness.ndim!=2 or stiffness.shape[0]!=stiffness.shape[1]:
        raise ValueError("invalid Gaussian compensation")
    if not torch.allclose(stiffness,stiffness.mH):
        raise ValueError("symmetric stiffness required")
    l=torch.linalg.cholesky(stiffness)
    return -l.diagonal().log().sum()/beta


def verlet_step(model,r,p,masses,dt,*,audit=False):
    """Fixed Hamiltonian velocity Verlet in full-dimensional phase space."""
    if dt<=0 or not math.isfinite(dt):raise ValueError("invalid timestep")
    m=torch.as_tensor(masses,dtype=r.dtype,device=r.device)
    if m.shape!=(len(r),) or p.shape!=r.shape or torch.any(m<=0) or not torch.isfinite(m).all():
        raise ValueError("invalid masses or momenta")
    shape=(len(r),)+(1,)*(r.ndim-1);m=m.reshape(shape)
    def evaluate(x):
        if audit:
            a=model.evaluate(x,audit=True)
            return a.energy,a.forces
        return model.energy_forces(x)
    _,f=evaluate(r);p=p+.5*dt*f
    r=r+dt*p/m
    e,f=evaluate(r);p=p+.5*dt*f
    return r,p,e+.5*(p.square()/m).sum()


def switching_work(old_model,new_model,r):
    """External instantaneous model change, at fixed configuration/momenta."""
    old,_=old_model.energy_forces(r);new,_=new_model.energy_forces(r)
    return new-old


def canonical_step(target,r,beta,scale,*,generator=None,proposal_model=None):
    """Symmetric Gaussian MH on fixed full coordinates.

    Optional delayed acceptance: cheap smooth model screens a symmetric
    proposal; correction with target energy restores target detailed
    balance. Target must be fixed, deterministic, normalizable. No
    temperature/ensemble claim for arbitrary time-dependent model updates.
    """
    if not math.isfinite(beta) or beta<=0 or not math.isfinite(scale) or scale<=0:
        raise ValueError("invalid beta or proposal scale")
    q=r+scale*torch.randn(r.shape,dtype=r.dtype,device=r.device,generator=generator)
    def accept(delta):
        if not torch.isfinite(delta):raise RuntimeError("nonfinite energy difference")
        logu=torch.rand((),dtype=r.dtype,device=r.device,generator=generator).log()
        return bool(logu<torch.minimum(-beta*delta,r.new_zeros(())))
    cheap_delta=r.new_zeros(())
    if proposal_model is not None:
        cheap_delta=proposal_model.energy_forces(q)[0]-proposal_model.energy_forces(r)[0]
        if not accept(cheap_delta):return r,False
    delta=target.energy_forces(q)[0]-target.energy_forces(r)[0]
    return (q,True) if accept(delta-cheap_delta) else (r,False)
