"""Positive spin-factor mixtures in Einstein–Klein coordinates.

The last axis of a message is (time, spatial...). Only sum messages in
the same operator frame and with the same weight convention. Intermediate
sums are ordinary tensors, so torch reductions and autograd work directly.
"""
from __future__ import annotations
from dataclasses import dataclass

import torch
from torch import Tensor


def _real(x: Tensor) -> None:
    if x.dtype not in (torch.float32, torch.float64) or not torch.isfinite(x).all():
        raise ValueError("finite float32 or float64 tensor required")


def _gap(r: Tensor, *, closed=False) -> Tensor:
    _real(r)
    if r.ndim < 1 or not r.shape[-1]:
        raise ValueError("missing Bloch coordinates")
    gap = 1 - r.square().sum(-1)
    if (gap < 0 if closed else gap <= 0).any():
        raise ValueError("outside the closed Bloch ball" if closed else
                         "Lorentz lift requires strictly interior vertices")
    return gap


def lorentz_lift(r: Tensor) -> Tensor:
    """Unit future-timelike vectors for (..., d) interior points."""
    gamma = _gap(r).rsqrt().unsqueeze(-1)
    return torch.cat((gamma, gamma * r), -1)


def gyro_sum(vertices: Tensor, weights: Tensor) -> Tensor:
    """Sum m_i U_i over M, broadcasting leading axes of (..., M, d) and (..., M).

    Zero sums are allowed for inactive cells. They cannot be projected.
    """
    _real(weights)
    if (vertices.ndim < 2 or not vertices.shape[-2] or weights.ndim < 1
            or weights.shape[-1] != vertices.shape[-2] or (weights < 0).any()):
        raise ValueError("one nonnegative weight per vertex required")
    total = (weights.unsqueeze(-1) * lorentz_lift(vertices)).sum(-2)
    _real(total)
    return total


def project(message: Tensor) -> Tensor:
    """Normalize once, rejecting empty, lightlike and spacelike messages."""
    _real(message)
    if message.ndim < 1 or message.shape[-1] < 2 or (message[..., 0] <= 0).any():
        raise ValueError("positive total time component required")
    r = message[..., 1:] / message[..., :1]
    _gap(r)
    return r


def invariant_mass(message: Tensor) -> Tensor:
    """M such that M U(project(S)) = S, without squaring a large time component."""
    return message[..., 0] * _gap(project(message)).sqrt()


def boost(message: Tensor, u: Tensor) -> Tensor:
    """Linear Lorentz boost. Projection gives left Einstein addition by u."""
    project(message)
    gamma = _gap(u).rsqrt().unsqueeze(-1)
    time, spatial = message[..., :1], message[..., 1:]
    if spatial.shape[-1] != u.shape[-1]:
        raise ValueError("boost dimension mismatch")
    dot = (spatial * u).sum(-1, keepdim=True)
    # gamma^2/(1+gamma) avoids dividing by ||u||^2 at the origin.
    along = gamma * (time + gamma / (1 + gamma) * dot)
    result = torch.cat((gamma * (time + dot), spatial + along * u), -1)
    _real(result)
    return result


def pauli(*, dtype=torch.complex128, device=None) -> Tensor:
    """X, Y, Z in the computational basis."""
    return torch.tensor([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]],
                        dtype=dtype, device=device)


def spin_density(r: Tensor, generators: Tensor | None = None) -> Tensor:
    """Small dense reference (I + r.Gamma)/D, including physical boundary states."""
    _gap(r, closed=True)
    g = pauli(dtype=torch.complex128 if r.dtype == torch.float64 else torch.complex64,
              device=r.device) if generators is None else generators
    if (g.ndim != 3 or g.shape[0] != r.shape[-1] or g.shape[1] != g.shape[2]
            or not g.shape[1] or not (g.is_complex() or g.is_floating_point())
            or not torch.isfinite(g).all()):
        raise ValueError("expected d finite square generators")
    eye = torch.eye(g.shape[-1], dtype=g.dtype, device=g.device)
    tol = 32 * torch.finfo(g.dtype).eps
    if (not torch.allclose(g, g.mH, atol=tol, rtol=0)
            or (g.diagonal(dim1=-2, dim2=-1).sum(-1).abs() > tol).any()):
        raise ValueError("traceless Hermitian generators required")
    for i, a in enumerate(g):
        for j in range(i + 1):
            if not torch.allclose(a @ g[j] + g[j] @ a, (2 if i == j else 0) * eye,
                                  atol=tol, rtol=0):
                raise ValueError("Clifford anticommutators required")
    return (eye + torch.einsum("...i,ijk->...jk", r.to(g.dtype), g)) / len(eye)


def coherent_density(references: Tensor, factor: Tensor) -> Tensor:
    """Normalize V W V† for W = L L†. Columns of V need not be orthogonal.

    A single column of L represents amplitudes. Multiple columns encode
    a PSD coefficient matrix, with no dephasing of off-diagonal terms.
    """
    if (references.ndim < 2 or factor.ndim < 2 or references.shape[-1] != factor.shape[-2]
            or not all(t.is_complex() or t.is_floating_point() for t in (references, factor))):
        raise ValueError("expected (..., D, k) references and (..., k, rank) factor")
    dtype = torch.promote_types(references.dtype, factor.dtype)
    psi = references.to(dtype) @ factor.to(dtype)
    rho = psi @ psi.mH
    trace = rho.diagonal(dim1=-2, dim2=-1).real.sum(-1)
    if not torch.isfinite(rho).all() or not torch.isfinite(trace).all() or (trace <= 0).any():
        raise ValueError("nonzero finite encoded state required")
    return rho / trace[..., None, None]


@dataclass(frozen=True)
class ChartFit:
    weights: Tensor
    point: Tensor
    trace_distance: float
    dual_gap: float


@torch.no_grad()
def fit_chart(vertices: Tensor, target: Tensor) -> ChartFit:
    """Offline closest convex mixture in a single spin-factor family.

    Optimize ordinary probabilities on the simplex, then undo gamma.
    The Frank-Wolfe gap bounds suboptimality in half squared Euclidean loss.
    The reported trace distance is the actual error of the feasible fit.
    """
    from scipy.optimize import minimize

    if (vertices.ndim != 2 or not len(vertices) or target.shape != vertices.shape[1:]
            or vertices.device != target.device):
        raise ValueError("one nonempty chart and one matching target required")
    gap = _gap(vertices)
    _gap(target, closed=True)
    delta = (vertices.double() - target.double()).cpu().numpy()
    n = len(vertices)

    def objective(p):
        residual = p @ delta
        return 0.5 * (residual @ residual), delta @ residual

    result = minimize(objective, [1 / n] * n, method="SLSQP", jac=True,
                      bounds=[(0, 1)] * n,
                      constraints={"type": "eq", "fun": lambda p: p.sum() - 1,
                                   "jac": lambda p: p * 0 + 1},
                      options={"ftol": 1e-14, "maxiter": 500})
    if not result.success:
        raise RuntimeError(result.message)
    p = vertices.new_tensor(result.x).clamp_min(0)
    weights = p * gap.sqrt()
    point = project(gyro_sum(vertices, weights))
    residual = point - target
    dual_gap = ((point - vertices) @ residual.to(vertices.dtype)).max().clamp_min(0)
    return ChartFit(weights, point, float(residual.norm() / 2), float(dual_gap))


@torch.no_grad()
def refine_chart(samples: Tensor, initial: tuple[int, ...], *, tolerance: float,
                 max_vertices: int) -> tuple[int, ...]:
    """Greedily enrich a chart from a finite interior sample pool.

    Return sample indices. A hard budget fails explicitly if the measured
    training trace distances still exceed tolerance. Prune redundant points
    only after rechecking all samples. There is no out-of-sample guarantee.
    """
    import math

    indices = list(initial)
    if (samples.ndim != 2 or not indices or len(indices) != len(set(indices))
            or any(i < 0 or i >= len(samples) for i in indices)
            or not math.isfinite(tolerance) or tolerance < 0
            or not isinstance(max_vertices, int) or max_vertices < len(indices)):
        raise ValueError("invalid training pool, initial indices, tolerance or budget")
    _gap(samples)

    def worst(selected):
        vertices = samples[selected]
        return max(((fit_chart(vertices, sample).trace_distance, i)
                    for i, sample in enumerate(samples) if i not in selected),
                   default=(0., None))

    while True:
        error, index = worst(indices)
        if error <= tolerance:
            break
        if len(indices) == max_vertices:
            raise RuntimeError(f"chart budget exhausted at trace distance {error:g}")
        indices.append(index)
    for index in tuple(indices):
        candidate = [i for i in indices if i != index]
        if candidate and worst(candidate)[0] <= tolerance:
            indices = candidate
    return tuple(indices)
