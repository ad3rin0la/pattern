"""Persistent Born-Oppenheimer response for additive, aligned fragment blocks."""
from dataclasses import dataclass, replace
import torch
from .block_discovery import discover, Spectrum


@dataclass(frozen=True)
class History:
    frame: str
    spectrum: Spectrum
    energy_bound: torch.Tensor
    state_sine_bound: torch.Tensor
    full_solves: int


class JointHistoryProvider:
    """ResidentVerlet provider. Build returns H[region,bead,d,d] and a
    certified lower bound on eigenvalue 2, broadcastable to [region,bead].
    None requests exact diagonalization. Supply mutually compatible blocks
    only. Frame names identify a fixed orbital ordering and symmetry sector.
    """
    def __init__(self, build, frame, seeds, *, rotation=None, tol=1e-8, capacity=12, width=4, rounds=3):
        if not frame or seeds.ndim != 2 or seeds.size(1) > capacity:
            raise ValueError("expected named frame and bounded generator matrix")
        self.build, self.frame = build, frame
        self.rotation = rotation
        self.seeds = seeds.detach().clone()
        self.options = dict(tol=tol, capacity=capacity, width=width, rounds=rounds)

    @torch.enable_grad()
    def __call__(self, positions, previous=None):
        x = positions.detach().requires_grad_(True)
        h, lower = self.build(x)
        if h.ndim != 4 or h.size(-1) < 2:
            raise ValueError("expected [region,bead,d,d]")
        shape = h.shape[:2]
        a = h.flatten(0, 1)
        u = None
        if self.rotation is not None:
            g = self.rotation(x).expand_as(h).flatten(0, 1)
            u = torch.matrix_exp(g - g.mH)
            a = u.mH @ a @ u
        q = self.seeds
        if previous is not None:
            if previous.frame != self.frame:
                raise ValueError("incompatible history frame")
            q = previous.spectrum.basis
        cap = None
        if lower is not None:
            lower = torch.as_tensor(lower, device=h.device, dtype=h.real.dtype)
            lower = lower.detach().expand(shape).reshape(-1)
            if not lower.isfinite().all():
                raise ValueError("nonfinite spectral bound")
            cap = torch.nextafter(lower, torch.full_like(lower, -torch.inf))
        # A lower bound below the true ground energy is valid but uninformative.
        # Screen with it, then use exact fallback without imposing it on exact states.
        result = discover(a.detach(), q, refresh=lower is None,
                          screen_ceiling=cap, **self.options)
        exact = torch.zeros_like(result.energies, dtype=torch.bool)
        for batch in result.batches:
            exact[batch] = True
        gap = torch.ones_like(result.energies)
        if lower is not None:
            gap[~exact] = lower[~exact] - result.energies[~exact]
        if (gap <= 0).any():
            raise ArithmeticError("unresolved spectral separation")
        sine = torch.where(exact, 0., result.residuals / gap).clamp(max=1)
        bound = torch.where(exact, 0., result.residuals.square() / gap)
        v = result.states.unsqueeze(-1)
        # Differentiate the moving frame with stationary Ritz coefficients fixed.
        # Cache basis in latent coordinates and report states in physical coordinates.
        if u is not None:
            result = replace(result, states=(u.detach() @ v).squeeze(-1))
        energy = (v.mH @ a @ v).real.sum() / shape[1]
        force = -torch.autograd.grad(energy, x)[0] if energy.requires_grad else torch.zeros_like(x)
        if not (energy.isfinite() and force.isfinite().all()):
            raise ArithmeticError("nonfinite electronic result")
        full = sum(map(len, result.batches))
        full += sum(n for n, d in result.projected if d == a.size(-1))
        return energy.detach(), force, History(
            self.frame, result, bound.sum()/shape[1], sine.reshape(shape), full)
