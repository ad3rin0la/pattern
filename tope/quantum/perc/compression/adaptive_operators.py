"""Gauge-invariant convex blending of complete compressed operators.

Do not interpolate arbitrary individual tensor cores across gauges. Blend
operators, not their coordinates in an arbitrary gauge. Within a transition
the sum rank can exceed either endpoint; no discontinuous SVD truncation.
"""
import torch
from .cholesky import ERIFactors
from .mpo import MPO
from .tensor_train import TensorTrain


def validate_weights(weights,n):
    if weights.shape!=(n,) or not weights.is_floating_point() or not torch.isfinite(weights).all() or torch.any(weights<0):
        raise ValueError("nonnegative real weights required")
    if not torch.allclose(weights.sum(),weights.new_ones(()),atol=1e-10,rtol=1e-7):
        raise ValueError("weights must sum to one")


class BlendedERI:
    """PSD sum of Cholesky/THC Coulomb operators; no dense or sqrt weights."""
    def __init__(self,operators,weights):
        self.operators=tuple(operators);self.weights=weights
        validate_weights(weights,len(self.operators))
        if not self.operators:raise ValueError("empty operator set")
        self.shape=self.operators[0].shape
        if any(o.shape!=self.shape or o.is_complex() for o in self.operators):
            raise ValueError("incompatible ERI operators")

    def is_complex(self):return False

    def coulomb(self,p):
        return sum((w*o.coulomb(p) for w,o in zip(self.weights,self.operators)),torch.zeros_like(p))

    def jk(self,p):
        j=torch.zeros_like(p);k=torch.zeros_like(p)
        for w,o in zip(self.weights,self.operators):
            a,b=o.jk(p);j=j+w*a;k=k+w*b
        return j,k


def blend_mpo(operators,weights,*,hermitize=True):
    """Exact weighted sum of fixed candidate MPOs (no hard truncation)."""
    operators=tuple(operators);validate_weights(weights,len(operators))
    value=None
    for w,o in zip(weights,operators):
        term=o.scale(w);value=term if value is None else value.add(term)
    if value is None:raise ValueError("empty MPO candidates")
    return value.add(value.adjoint()).scale(.5) if hermitize else value


def blend_tt(operators,weights):
    operators=tuple(operators);validate_weights(weights,len(operators))
    value=None
    for w,o in zip(weights,operators):
        term=TensorTrain((o.cores[0]*w,*o.cores[1:]))
        value=term if value is None else value.add(term)
    if value is None:raise ValueError("empty TT candidates")
    return value


def align_factor_block(reference,current):
    """Diagnostic Procrustes gauge transport within a complete equal-rank block.

    Orthogonal rotation preserves L L^T. Never independently weight columns
    after arbitrary rotation. Alignment is for reuse, not a force derivative.
    """
    if reference.ndim!=2 or reference.shape!=current.shape or reference.is_complex() or current.is_complex():
        raise ValueError("equal-shape real factors required")
    with torch.no_grad():
        u,s,vh=torch.linalg.svd(current.T@reference,full_matrices=False)
        aligned=current@(u@vh)
    return aligned,s


def align_tensor_bonds(reference,current):
    """Reuse existing MPS gauge alignment for TT or flattened MPO cores.

    Requires identical bond dimensions and physical index order. For MPO,
    physical output/input are fused only for alignment. Do not substitute
    this diagnostic for the derivative of an operator.
    """
    from ...gauge_connection import align_mps
    def cores(obj):
        if isinstance(obj,MPO):
            return tuple(a.permute(0,2,3,1).reshape(a.shape[0],a.shape[2]*a.shape[3],a.shape[1]) for a in obj.cores)
        if isinstance(obj,TensorTrain):return obj.cores
        raise TypeError("expected TT or MPO")
    if type(reference)!=type(current):raise ValueError("representation mismatch")
    with torch.no_grad():
        return align_mps(cores(reference),cores(current))
