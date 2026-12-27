"""PERC-Fold. Single-chain reference contacts, optional electronic refinement.

Use one ordered anchor atom per residue. Coordinates in angstrom, energy
in eV. The reference bias is optional and makes a run structure-guided.
"""
from dataclasses import dataclass
import math

import torch

from .mlip import PERCMLIP


@dataclass(frozen=True)
class ContactMap:
    anchors: tuple
    pairs: torch.Tensor
    native: torch.Tensor

    @classmethod
    def build(cls, reference, anchors, cutoff=8., gap=3):
        """Select nonlocal contacts once. O(L²) setup, O(contacts) per frame."""
        anchors = tuple(anchors)
        if (reference.ndim != 2 or reference.shape[1] != 3 or
                not reference.is_floating_point() or not reference.isfinite().all()
                or not anchors or len(set(anchors)) != len(anchors)
                or any(type(i) is not int or not 0 <= i < len(reference) for i in anchors)
                or not math.isfinite(cutoff) or cutoff <= 0
                or type(gap) is not int or gap < 1):
            raise ValueError("invalid reference or residue selection")
        x = reference.detach()
        ids = torch.tensor(anchors, device=x.device)
        pairs = ids[torch.triu_indices(len(ids), len(ids), gap, device=x.device)]
        distances = (x[pairs[0]] - x[pairs[1]]).norm(dim=1)
        keep = distances <= cutoff
        if not keep.any() or (distances == 0).any():
            raise ValueError("need nonzero, nonlocal reference contacts")
        return cls(anchors, pairs[:, keep], distances[keep])

    def occupancy(self, r):
        i, j = self.pairs.to(r.device)
        d = (r[i] - r[j]).norm(dim=1)
        return torch.sigmoid(5 * (1.2 * self.native.to(r) - d))

    def score(self, z, r):
        return self.occupancy(r).mean()

    def radius(self, r):
        x = r[list(self.anchors)]
        return (x - x.mean(0)).square().sum(1).mean().sqrt()


class DMRGReference:
    """Build a full matched reference surface for PERCMLIP switching.

    problem(z,r) returns keyword arguments for topology_adaptive_dmrg,
    including orbital positions and orbital-index cells. surface(result,z,r)
    must check convergence and return full-system energy and forces, including
    embedding, orbital response and double-counting corrections as applicable.
    """
    def __init__(self, problem, surface, solver=None):
        if solver is None:
            from .compression.operator_schmidt import topology_adaptive_dmrg
            solver = topology_adaptive_dmrg
        self.problem, self.surface, self.solver = problem, surface, solver

    def __call__(self, z, r):
        result = self.solver(**self.problem(z, r))
        return self.surface(result, z, r)


@dataclass(frozen=True)
class FoldFrame:
    positions: torch.Tensor
    velocities: torch.Tensor
    energy: torch.Tensor
    forces: torch.Tensor
    contact_fraction: torch.Tensor
    radius_of_gyration: torch.Tensor


class PERCFold(PERCMLIP):
    """Extend Verlet with diagnostics and an optional smooth contact bias.

    score controls electronic switching independently of the bias. Pass
    reference=DMRGReference(...) and a calibrated differentiable score together.
    """
    def __init__(self, potential, contacts, *, strength=0., reference=None, score=None):
        super().__init__(potential, reference=reference, score=score)
        if not math.isfinite(strength) or strength < 0:
            raise ValueError("strength must be nonnegative eV per contact")
        self.contacts, self.strength = contacts, strength

    @torch.enable_grad()
    def evaluate(self, z, positions):
        energy, forces = super().evaluate(z, positions)
        if not self.strength:
            return energy, forces
        r = positions.detach().requires_grad_(True)
        bias = -self.strength * self.contacts.occupancy(r).sum()
        gradient, = torch.autograd.grad(bias, r)
        return energy + bias.detach(), forces - gradient

    def sample(self, *args, **kwargs):
        for frame in self.trajectory(*args, **kwargs):
            r = frame[0]
            yield FoldFrame(*frame, self.contacts.occupancy(r).mean(),
                            self.contacts.radius(r))
