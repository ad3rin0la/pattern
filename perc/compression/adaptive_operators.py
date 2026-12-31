"""Gauge-invariant convex blending of complete compressed operators.

Do not interpolate arbitrary individual tensor cores across gauges. Blend
operators, not their coordinates in an arbitrary gauge. Within a transition
the sum rank can exceed either endpoint; no discontinuous SVD truncation.
"""
from dataclasses import dataclass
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
    from ..quantum.gauge_connection import align_mps
    def cores(obj):
        if isinstance(obj,MPO):
            return tuple(a.permute(0,2,3,1).reshape(a.shape[0],a.shape[2]*a.shape[3],a.shape[1]) for a in obj.cores)
        if isinstance(obj,TensorTrain):return obj.cores
        raise TypeError("expected TT or MPO")
    if type(reference)!=type(current):raise ValueError("representation mismatch")
    with torch.no_grad():
        return align_mps(cores(reference),cores(current))


@dataclass(frozen=True)
class OperatorResolution:
    name: str
    factory: object  # deterministic smooth operator as a function of geometry
    rank: int
    order: int=1
    spatial_level: int=0

    def __post_init__(self):
        if self.rank<1 or self.order<1 or self.spatial_level<0:
            raise ValueError("invalid operator resolution")


class SmoothOperatorFamily:
    """Coordinate-controlled lazy operator charts on a common index space.

    Factory outputs must be smooth on their active supports; no hidden
    discrete truncation or gauge-dependent weights. At flat gate endpoints
    inactive factories are not called. The resulting rank changes by exact
    direct sums/selection, not by SVD inside a derivative.
    """
    def __init__(self,candidates,transitions,kind):
        self.candidates=tuple(candidates);self.transitions=tuple(transitions)
        if not self.candidates or len(self.transitions)!=len(self.candidates)-1:
            raise ValueError("one transition between candidates required")
        if kind not in ("eri","mpo","tt"):raise ValueError("unknown operator kind")
        if len({c.name for c in self.candidates})!=len(self.candidates):
            raise ValueError("duplicate candidate name")
        self.kind=kind

    def evaluate(self,r):
        from .smooth_resolution import ladder_weights
        w=ladder_weights(r,self.transitions)
        # Quintic nested gates are flat wherever the weight is exactly zero.
        # Do not use a positive numerical screening threshold here.
        ids=[i for i in range(len(w)) if w[i].detach().item()!=0.]
        ops=[self.candidates[i].factory(r) for i in ids]
        v=w[ids]
        if self.kind=="eri":out=BlendedERI(ops,v)
        elif self.kind=="mpo":out=blend_mpo(ops,v)
        else:out=blend_tt(ops,v)
        return out,{"weights":w,"active":tuple(self.candidates[i].name for i in ids),
                    "active_rank_budget":sum(self.candidates[i].rank for i in ids)}

    def __call__(self,r):return self.evaluate(r)[0]


def align_thc_permutation(reference,current,permutation):
    """Align THC interpolation labels by an explicit one-to-one permutation.

    An arbitrary orthogonal rotation of X columns is NOT a THC gauge.
    The matching central metric must be permuted together with X.
    """
    from .thc import THCFactors
    ids=torch.as_tensor(permutation,dtype=torch.long,device=current.X.device)
    n=current.X.shape[1]
    if reference.X.shape!=current.X.shape or sorted(ids.tolist())!=list(range(n)):
        raise ValueError("matching THC point sets and permutation required")
    out=THCFactors(current.X[:,ids],current.Z[ids][:,ids],current.factor_residual)
    return out,torch.linalg.norm(reference.X-out.X)
