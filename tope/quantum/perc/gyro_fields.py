"""Opt-in logical readout for PERC-EN and homogeneous ATG-CCANN messages."""
from __future__ import annotations

import math
from itertools import combinations

import torch
from torch import Tensor

from .atg_ccann import MessagePlan, shared_geometry
from .compression.tensor_train import TensorTrain
from .gyrosimplex import _real, gyro_sum, pauli
from .mps_solver import ProductTerm, expectation


def logical_bloch(state: TensorTrain, words: tuple[str, ...]) -> Tensor:
    """Normalized expectations of pairwise anticommuting Pauli strings.

    One letter per TT site. I can also span a non-qubit nuclear mode.
    These coordinates describe a restriction of the state. A pure logical
    state can lie on the boundary even for a large physical system.
    """
    if not words or any(len(w) != len(state.shape) or set(w) - set("IXYZ")
                        or set(w) == {"I"} for w in words):
        raise ValueError("nonidentity Pauli words matching the TT required")
    for a, b in combinations(words, 2):
        if sum(x != y and "I" not in (x, y) for x, y in zip(a, b)) % 2 == 0:
            raise ValueError("logical Pauli words must anticommute")
    first = state.cores[0]
    dtype = torch.complex128 if first.dtype in (torch.float64, torch.complex128) else torch.complex64
    cores = tuple(c.to(dtype) for c in state.cores)
    ops = dict(zip("XYZ", pauli(dtype=dtype, device=first.device)))
    eyes = tuple(torch.eye(n, dtype=dtype, device=first.device) for n in state.shape)

    def value(factors):
        return expectation(cores, (ProductTerm(1., factors),)).real

    norm2 = value(eyes)
    if not torch.isfinite(norm2) or norm2 <= 0:
        raise ValueError("finite nonzero TT norm required")
    values = []
    for word in words:
        if any(x != "I" and d != 2 for x, d in zip(word, state.shape)):
            raise ValueError("Pauli action requires a two-level site")
        values.append(value(tuple(ops.get(x, eye) for x, eye in zip(word, eyes))))
    r = torch.stack(values) / norm2
    _real(r)
    return r


def gyro_field(plan: MessagePlan, positions: Tensor, masses: Tensor,
               vertices: Tensor, coefficients: Tensor, *, kmax: int,
               r_on: float, r_off: float, site_weights: Tensor | None = None) -> Tensor:
    """One unprojected message per plan cell, including zeros for inactive cells.

    Vertices are (M,d) shared or (sites,M,d) in a common logical frame.
    The (M,2+kmax//2) coefficients act on scalar invariant_stalk features.
    Distribute each site's prior mass over active incident cells *before*
    applying cell-dependent exp(logit) and vertex-dependent gamma factors.
    """
    if (not 0 <= r_on < r_off or not math.isfinite(r_off) or kmax < 0
            or positions.shape != (plan.nsites, 3) or masses.shape != (plan.nsites,)
            or vertices.ndim not in (2, 3)
            or (vertices.ndim == 3 and vertices.shape[0] != plan.nsites)
            or coefficients.shape != (vertices.shape[-2], 2 + kmax // 2)):
        raise ValueError("invalid field geometry, chart or spectral coefficients")
    if site_weights is None:
        site_weights = positions.new_ones(plan.nsites)
    _real(site_weights)
    if site_weights.shape != (plan.nsites,) or (site_weights < 0).any():
        raise ValueError("one nonnegative prior per site required")
    _real(coefficients)
    features, gates, _ = shared_geometry(positions, masses, plan, kmax, r_on, r_off)
    _, source, target, _, _ = plan.indices(positions.device)
    # Rounded smoothstep can overshoot 1 near the outer cutoff.
    edge_gate = gates[target].clamp(0, 1)
    totals = gates.new_zeros(plan.nsites).index_add(0, source, edge_gate)
    # Every site has an active singleton of weight 1.
    share = site_weights[source] * (edge_gate / totals[source])
    logits = features @ coefficients.T
    # Use one scale across the whole plan. Per-cell softmax would lose mass.
    weights = torch.where(gates[:, None] > 0, logits, 0.).exp()
    if not torch.isfinite(weights).all() or (weights == 0).any():
        raise ValueError("field exponential out of range; rescale common intercept")
    points = vertices if vertices.ndim == 2 else vertices[source]
    messages = gyro_sum(points, weights[target] * share[:, None])
    out = messages.new_zeros(len(plan.cells), messages.shape[-1]).index_add(0, target, messages)
    _real(out)
    return out


def kraus_transport(operator: Tensor, kraus: Tensor) -> Tensor:
    """Apply sum K X K† without normalizing. K has shape (count, out, in).

    A common positive input scale is preserved for trace-preserving maps.
    General filters may change the trace. The caller supplies PSD inputs.
    """
    if (operator.ndim < 2 or operator.shape[-1] != operator.shape[-2] or kraus.ndim != 3
            or not all(kraus.shape) or kraus.shape[-1] != operator.shape[-1]
            or not all((t.is_complex() or t.is_floating_point()) and torch.isfinite(t).all()
                       for t in (operator, kraus))):
        raise ValueError("invalid operator or Kraus dimensions")
    dtype = torch.promote_types(operator.dtype, kraus.dtype)
    k = kraus.to(dtype)
    return (k @ operator.to(dtype).unsqueeze(-3) @ k.mH).sum(-3)


def face_distance(parent: Tensor, face: Tensor, restriction: Tensor) -> Tensor:
    """Local trace distance after restricting the parent to the shared face.

    Inputs are unnormalized positive operators in the respective frames.
    Agreement on a face does not establish global representability.
    """
    def normalized(x):
        if x.ndim < 2 or x.shape[-2] != x.shape[-1]:
            raise ValueError("square state required")
        tr = x.diagonal(dim1=-2, dim2=-1).sum(-1).real
        if (not torch.isfinite(x).all() or not torch.allclose(x, x.mH)
                or not torch.isfinite(tr).all() or (tr <= 0).any()):
            raise ValueError("finite Hermitian operator with positive trace required")
        y = x / tr[..., None, None]
        if (torch.linalg.eigvalsh(y) < -32 * torch.finfo(y.dtype).eps).any():
            raise ValueError("positive state required")
        return y

    reduced = kraus_transport(normalized(parent), restriction)
    if face.shape != reduced.shape:
        raise ValueError("shared face dimension mismatch")
    return torch.linalg.eigvalsh(normalized(reduced) - normalized(face)).abs().sum(-1) / 2
