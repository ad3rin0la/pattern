"""Gauge-aware electronic state reuse, with mandatory physical validation.

Predictions are guesses, not accepted quantum solutions. Cross-geometry
overlap is supplied by the caller. Orbital rotations are restricted to
caller-selected blocks (e.g. occupied and virtual separately).
"""
from dataclasses import dataclass
import torch
from ...gauge_connection import align_orbitals,align_mps,GaugeDiagnostics,GaugeTriggerPolicy


@dataclass(frozen=True)
class ReuseDecision:
    candidate: object
    error: float
    action: object
    accept: bool


def orbital_residual(previous,current,cross_overlap,blocks):
    """Return aligned frame and residual; preserve designated orbital subspaces."""
    aligned=current.clone();spectra=[]
    flat=[i for block in blocks for i in block]
    if sorted(flat)!=list(range(current.shape[1])): raise ValueError("blocks must partition orbitals")
    for block in blocks:
        if not block: raise ValueError("empty orbital block")
        ids=list(block)
        a=align_orbitals(previous[:,ids],current[:,ids],metric=cross_overlap)
        aligned[:,ids]=a.aligned;spectra.append(a.singular_values)
    return aligned,aligned-previous,torch.cat(spectra)


def predict_density(previous_orbitals,current_orbitals,cross_overlap,current_metric,occupied,validator,
                    *,threshold=1e-8,policy=None):
    """Transport occupied frame, orthonormalize in current metric, audit density.

    validator(P) must compute a current-geometry physical error (e.g. SCF
    residual). Return a candidate and decision; even accepted candidates may
    need further variational/energy checks required by the simulation.
    """
    if not 0<occupied<=current_orbitals.shape[1] or threshold<=0: raise ValueError("invalid occupancy or threshold")
    prev=previous_orbitals[:,:occupied];curr=current_orbitals[:,:occupied]
    a=align_orbitals(prev,curr,metric=cross_overlap)
    c=a.aligned;v,u=torch.linalg.eigh(c.mH@current_metric@c)
    if v.min()<=1e-12: raise ValueError("singular occupied subspace")
    c=c@((u*v.rsqrt())@u.mH)
    p=2*c@c.mH
    error=float(validator(p))
    if not torch.isfinite(torch.tensor(error)) or error<0: raise ValueError("invalid physical error")
    action=(policy or GaugeTriggerPolicy()).decide(GaugeDiagnostics.from_singular_values(a.singular_values,predictive_error=error))
    return ReuseDecision(p,error,action,error<=threshold and not action.reference_calculation)


def mps_residual(previous,current):
    """Gauge-canonical residuals; matching bond dimensions and orbital order."""
    a=align_mps(previous,current)
    return tuple(x-y for x,y in zip(a.aligned,a.reference)),a


def predict_tensor(previous,older=None):
    """First-order temporal predictor in a common, externally aligned frame."""
    return previous.clone() if older is None else 2*previous-older


def encode_residual(actual,predicted):
    """Numerical residual for prediction, not bitwise lossless floating-point coding."""
    if actual.shape!=predicted.shape: raise ValueError("shape mismatch")
    return actual-predicted
