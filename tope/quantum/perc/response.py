"""Differentiable dense reference solves and coherent attribution."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Solution:
    value: Tensor
    relative_residual: Tensor
    condition: Tensor


def _square(matrix):
    if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2]:
        raise ValueError("expected a square matrix")


def _solve(matrix, rhs):
    value = torch.linalg.solve(matrix, rhs)
    with torch.no_grad():
        norm = torch.linalg.matrix_norm
        scale = norm(matrix) * norm(value) + norm(rhs)
        residual = norm(matrix @ value - rhs) / scale.clamp_min(torch.finfo(scale.dtype).tiny)
        condition = torch.linalg.cond(matrix)
    return Solution(value, residual, condition)


def dyson(chi0, coupling):
    """Solve (I - chi0 @ coupling) chi = chi0, with optional batch axes."""
    _square(chi0)
    _square(coupling)
    if chi0.shape[-1] != coupling.shape[-1]:
        raise ValueError("chi0 and coupling must have equal channel dimensions")
    dtype = torch.promote_types(chi0.dtype, coupling.dtype)
    chi0, coupling = chi0.to(dtype), coupling.to(dtype)
    identity = torch.eye(chi0.shape[-1], dtype=dtype, device=chi0.device)
    return _solve(identity - chi0 @ coupling, chi0)


def walk_orders(chi0, coupling, max_order):
    """Return exact finite Neumann terms by walk order and the exact solve remainder."""
    if max_order < 0:
        raise ValueError("max_order must be nonnegative")
    solution = dyson(chi0, coupling).value
    term = chi0.to(solution.dtype).expand_as(solution)
    transition = chi0.to(solution.dtype) @ coupling.to(solution.dtype)
    terms = [term]
    for _ in range(max_order):
        term = transition @ term
        terms.append(term)
    stacked = torch.stack(terms)
    return stacked, solution - stacked.sum(dim=0)


def coherent_power(amplitudes, dim=0):
    """Return coherent amplitude, incoherent power, and interference cross term."""
    amplitude = amplitudes.sum(dim=dim)
    incoherent = amplitudes.abs().square().sum(dim=dim)
    return amplitude, incoherent, amplitude.abs().square() - incoherent


def oscillator(omega, mass_factor, stiffness_factor, damping_factor, readout, *,
               mass_floor=1e-8):
    """Passive force response C D^-1 C† with exp(-i omega t) convention.

    Each factor has shape (state, columns). Positive mass and stiffness floors
    exclude zero modes. Undamped real-axis poles raise a linear algebra error.
    """
    if mass_floor <= 0:
        raise ValueError("mass_floor must be positive")
    if mass_factor.ndim != 2 or not mass_factor.is_floating_point():
        raise ValueError("provide a two-dimensional real floating-point mass factor")
    factors = (stiffness_factor, damping_factor, readout)
    if any(f.ndim != 2 or f.dtype != mass_factor.dtype or f.device != mass_factor.device
           for f in factors):
        raise ValueError("factors and readout must share mass factor dtype and device")
    size = mass_factor.shape[0]
    if (stiffness_factor.shape[0] != size or damping_factor.shape[0] != size
            or readout.shape[1] != size):
        raise ValueError("incompatible oscillator state dimensions")
    device, dtype = mass_factor.device, mass_factor.dtype
    identity = torch.eye(size, device=device, dtype=dtype)
    mass = mass_factor @ mass_factor.T + mass_floor * identity
    stiffness = stiffness_factor @ stiffness_factor.T + mass_floor * identity
    damping = damping_factor @ damping_factor.T
    frequency = torch.as_tensor(omega, device=device, dtype=dtype)[..., None, None]
    matrix = stiffness - frequency.square() * mass - 1j * frequency * damping
    projection = readout.to(matrix.dtype)
    state = _solve(matrix, projection.mH)
    return Solution(projection @ state.value, state.relative_residual, state.condition)
