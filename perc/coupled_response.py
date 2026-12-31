"""Joint electronic/orbital stationary optimization and implicit response.

Independent real coordinates are supplied by the caller. Hessian-vector
products differentiate the same scalar energy used for forces, including
the cross electronic/orbital blocks. Gauge-null directions must be removed
from the parameterization or projected out before solving.
"""
from dataclasses import dataclass
import math
import torch
from .density_transport import orthonormal_frame
from .density_field import variational_energy


@dataclass(frozen=True)
class CoupledResult:
    electronic: torch.Tensor
    orbital: torch.Tensor
    energy: float
    residual: float
    iterations: int
    converged: bool


def _coordinates(electronic,orbital):
    if electronic.is_complex() or orbital.is_complex() or not electronic.is_floating_point() or not orbital.is_floating_point():
        raise ValueError("independent real tangent coordinates required")
    if electronic.device!=orbital.device or electronic.dtype!=orbital.dtype:
        raise ValueError("coordinate dtype/device mismatch")
    q=torch.cat((electronic.flatten(),orbital.flatten())).detach()
    if not len(q) or not torch.isfinite(q).all():
        raise ValueError("finite nonempty coordinates required")
    n=electronic.numel()
    def unpack(v):return v[:n].reshape(electronic.shape),v[n:].reshape(orbital.shape)
    return q,unpack


def _gradient(function,q):
    value=function(q)
    if value.ndim or value.is_complex() or not torch.isfinite(value):
        raise ValueError("finite real scalar energy required")
    g,=torch.autograd.grad(value,q,create_graph=True)
    return value,g


def _cg(action,b,*,tolerance=1e-10,maxiter=100,curvature_floor=1e-14):
    """Conjugate gradients with a positive-curvature and true residual audit."""
    x=torch.zeros_like(b)
    r=b.clone()
    p=r.clone()
    rr=r@r
    for i in range(maxiter):
        if float(rr.sqrt())<=tolerance:
            break
        ap=action(p)
        denom=p@ap
        if not torch.isfinite(denom) or denom<=curvature_floor*(p@p):
            return x,False
        x=x+(rr/denom)*p
        r=r-(rr/denom)*ap
        new=r@r
        p=r+(new/rr)*p
        rr=new
    return x,float(torch.linalg.vector_norm(action(x)-b))<=tolerance


def optimize_coupled(energy,positions,electronic,orbital,*,tolerance=1e-8,
                     maxiter=100,cg_maxiter=100,damping=1e-6,trust_radius=1.):
    """Damped Newton optimization, with backtracking and gradient fallback."""
    if (not all(math.isfinite(v) for v in (tolerance,damping,trust_radius)) or
        min(tolerance,trust_radius)<=0 or damping<0 or min(maxiter,cg_maxiter)<1):
        raise ValueError("invalid stationary optimization controls")
    q,unpack=_coordinates(electronic,orbital)
    R=positions.detach()
    f=lambda v:energy(R,*unpack(v))
    for step in range(maxiter+1):
        q=q.detach().requires_grad_(True)
        value,g=_gradient(f,q)
        residual=float(torch.linalg.vector_norm(g.detach()))
        if residual<=tolerance or step==maxiter:
            a,b=unpack(q.detach())
            return CoupledResult(a,b,float(value.detach()),residual,step,residual<=tolerance)
        def action(v):
            hv,=torch.autograd.grad(g,q,grad_outputs=v,retain_graph=True)
            return hv.detach()+damping*v
        gd=g.detach()
        direction,ok=_cg(action,-gd,tolerance=max(tolerance*.1,residual*1e-5),
                         maxiter=cg_maxiter)
        if not ok or direction@gd>=0:
            direction=-gd
        direction=direction*min(1.,trust_radius/max(1e-30,float(direction.norm())))
        base=float(value.detach())
        slope=float(gd@direction)
        scale=1.
        with torch.no_grad():
            for _ in range(40):
                proposed=q.detach()+scale*direction
                candidate=float(f(proposed))
                if math.isfinite(candidate) and candidate<=base+1e-4*scale*slope:
                    break
                scale*=.5
            else:
                a,b=unpack(q.detach())
                return CoupledResult(a,b,base,residual,step,False)
        q=proposed
    raise AssertionError("unreachable")


@dataclass(frozen=True)
class CoupledResponse:
    energy: torch.Tensor
    force: torch.Tensor
    parameter_response: torch.Tensor
    relaxed_hessian: torch.Tensor
    stationary_residual: float
    response_residual: float


def coupled_response(energy,positions,solution,*,stationary_tolerance=1e-7,
                     response_tolerance=1e-9,cg_maxiter=200,curvature_audit_limit=128):
    """Solve Hqq dq/dR=-HqR by HVPs; build relaxed nuclear Hessian.

    No damping is used in the physical response. Nonstationary, singular or
    negative-curvature solves are rejected. A bounded exact Hessian curvature
    audit is performed for small charts; large charts have directional CG
    curvature checks. This assumes a smooth, locally isolated stationary branch.
    """
    if not solution.converged or min(stationary_tolerance,response_tolerance)<=0:
        raise ValueError("converged stationary solution required")
    if not positions.is_floating_point() or positions.is_complex():
        raise ValueError("real nuclear coordinates required")
    q,unpack=_coordinates(solution.electronic,solution.orbital)
    q=q.requires_grad_(True)
    R=positions.detach().requires_grad_(True)
    value=energy(R,*unpack(q))
    gq,gR=torch.autograd.grad(value,(q,R),create_graph=True)
    residual=float(gq.detach().norm())
    if residual>stationary_tolerance:
        raise ValueError("coupled stationary residual exceeds tolerance")
    def action(v):
        y,=torch.autograd.grad(gq,q,grad_outputs=v,retain_graph=True)
        return y.detach()
    if len(q)<=curvature_audit_limit:
        eye=torch.eye(len(q),dtype=q.dtype,device=q.device)
        H=torch.stack([action(v) for v in eye],1)
        eig=torch.linalg.eigvalsh((H+H.T)/2)
        if float(eig[0])<=max(1e-12,1e-10*float(eig[-1].abs())):
            raise ValueError("coupled Hessian has a gauge-null or unstable direction")
    mixed=[];bare=[];response=[];worst=0.
    for entry in gR.flatten():
        b,c=(torch.autograd.grad(entry,(q,R),retain_graph=True,allow_unused=True)
             if entry.requires_grad else (None,None))
        b=torch.zeros_like(q) if b is None else b.detach()
        c=torch.zeros_like(R) if c is None else c.detach()
        x,ok=_cg(action,-b,tolerance=response_tolerance,maxiter=cg_maxiter)
        error=float((action(x)+b).norm())
        if not ok or error>response_tolerance:
            raise ValueError("coupled orbital response did not converge")
        mixed.append(b);bare.append(c.flatten());response.append(x)
        worst=max(worst,error)
    d=torch.stack(response,1)
    h=torch.stack(bare)+torch.stack(mixed)@d
    if not torch.allclose(h,h.T,atol=10*response_tolerance,rtol=1e-7):
        raise ValueError("relaxed Hessian reciprocity check failed")
    return CoupledResponse(value.detach(),-gR.detach(),d,(h+h.T)/2,residual,worst)


def molecular_energy_builder(overlap_builder,state_builder,hamiltonian_builder,
                             nuclear_energy,generator_builder):
    """Adapt AO overlap and tensor-train builders to a joint variational chart.

    state_builder(R,C,electronic) and generator_builder(R,orbital) must
    preserve gradients. Hamiltonian terms carry the geometry/frame response.
    """
    def energy(R,electronic,orbital):
        C=orthonormal_frame(overlap_builder(R),generator_builder(R,orbital))
        state=state_builder(R,C,electronic)
        return variational_energy(state,hamiltonian_builder(R,C),nuclear_energy(R))
    return energy
