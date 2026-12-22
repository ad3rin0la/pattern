"""Rational anchors and differentiable real/complex coefficient spheres."""
from dataclasses import dataclass
from fractions import Fraction
import torch
from .exact import rational, projective_height


@dataclass(frozen=True)
class RationalAnchor:
    coordinates: tuple

    def __post_init__(self):
        c = tuple(map(rational,self.coordinates))
        if not c or sum(x*x for x in c)!=1:
            raise ValueError("exactly normalized rational point required")
        object.__setattr__(self,"coordinates",c)

    @classmethod
    def stereographic(cls, parameters):
        t = tuple(map(rational,parameters))
        s = sum(x*x for x in t)
        return cls(tuple(2*x/(1+s) for x in t)+(Fraction(1-s)/(1+s),))

    @property
    def height(self):
        return projective_height(self.coordinates)

    def tensor(self, *, dtype=torch.float64, device=None):
        return torch.tensor([float(x) for x in self.coordinates],
                            dtype=dtype,device=device)


def _norm(x):
    if not (x.is_complex() or x.is_floating_point()) or not torch.isfinite(x).all():
        raise ValueError("finite floating/complex coefficients required")
    if x.ndim<1 or x.shape[-1]<1:
        raise ValueError("nonempty coefficient axis required")
    return torch.linalg.vector_norm(x,dim=-1,keepdim=True)


def polar_coefficients(x):
    """Nonzero coefficients = radius times unit direction (Euclidean metric)."""
    r = _norm(x)
    if (r==0).any():
        raise ValueError("zero coefficient vector has no sphere direction")
    return r, x/r


def _unit(x):
    r = _norm(x)
    if not torch.allclose(r,torch.ones_like(r),atol=32*torch.finfo(r.dtype).eps,rtol=0):
        raise ValueError("unit-sphere point required")


def tangent_projection(point, vector):
    """Real Riemannian tangent of S^(d-1) or S^(2d-1) for complex C^d."""
    _unit(point)
    if point.shape!=vector.shape or point.dtype!=vector.dtype or point.device!=vector.device:
        raise ValueError("matching tangent coordinates required")
    _norm(vector)
    return vector-point*(point.conj()*vector).sum(-1,keepdim=True).real


def parallel_transport(source, target, vector, *, antipodal_tol=1e-7):
    """Shortest-great-circle Levi-Civita transport; differentiable off antipodes.

    This is sphere transport, NOT a projective Berry connection. If a physical
    generator frame changes, align it with a supplied isometry before calling.
    """
    _unit(source)
    _unit(target)
    if (source.shape!=target.shape or source.dtype!=target.dtype or
            source.device!=target.device or not 0<antipodal_tol<1):
        raise ValueError("incompatible sphere points or tolerance")
    v = tangent_projection(source,vector)
    dot = (source.conj()*target).sum(-1,keepdim=True).real
    if (1+dot<=antipodal_tol).any():
        raise ValueError("antipodal transport is not uniquely defined")
    return v-(source+target)*(target.conj()*v).sum(-1,keepdim=True).real/(1+dot)


def sphere_retract(point, direction, step=1.):
    """Normalized tangent step, differentiable on a fixed chart."""
    return polar_coefficients(point+step*tangent_projection(point,direction))[1]


def align_phase(reference, state, *, min_overlap=1e-8):
    """Align pure-state representatives; not a global projective chart."""
    _unit(reference)
    _unit(state)
    if reference.shape!=state.shape or reference.dtype!=state.dtype or reference.device!=state.device:
        raise ValueError("matching pure-state coordinates required")
    overlap=(reference.conj()*state).sum(-1,keepdim=True)
    if (overlap.abs()<=min_overlap).any():
        raise ValueError("phase is ambiguous for orthogonal states")
    return state*overlap.conj()/overlap.abs()
