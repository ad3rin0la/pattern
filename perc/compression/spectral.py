"""Smooth, gauge-equivariant spectral filtering without singular-vector derivatives."""
import math
import torch


def smooth_spectral_filter(a,scale):
    """A f(A†A), f(x)=x/(x+scale²).

    Uses a positive-definite solve, not a rank-changing SVD. Differentiable
    at repeated singular values and zero singular values for scale>0.
    This is shrinkage, NOT an exact rank reduction or certified error bound.
    """
    if a.ndim!=2 or not math.isfinite(scale) or scale<=0 or not torch.isfinite(a).all():
        raise ValueError("finite matrix and positive spectral scale required")
    # Use the smaller Gram matrix; both expressions are equivalent.
    if a.shape[1]<=a.shape[0]:
        g=a.mH@a
        return a@torch.linalg.solve(g+scale**2*torch.eye(len(g),dtype=g.dtype,device=g.device),g)
    g=a@a.mH
    return torch.linalg.solve(g+scale**2*torch.eye(len(g),dtype=g.dtype,device=g.device),g)@a
