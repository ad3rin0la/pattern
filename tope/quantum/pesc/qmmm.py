"""Optional QM/MM and reactive-response components for PESC."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class QMResult:
    energy: Tensor
    density: Optional[Tensor] = None
    orbitals: Optional[Tensor] = None
    metadata: Optional[dict[str, Any]] = None


class ElectronicCCANNAdapter:
    """Closed-shell SCF with an optional Hermitian CCANN core correction.

    Coordinates and point-charge positions are in bohr. Energies are hartree.
    The correction callback receives coordinates and returns a real AO matrix.
    This reference SCF path is numerical and does not propagate autograd.
    """

    def __init__(self, symbols, *, basis="sto-3g", charge=0, correction=None):
        self.symbols = list(symbols)
        self.basis = basis
        self.charge = charge
        self.correction = correction

    def integrals(self, coordinates, point_charges=()):
        import numpy as np
        from pennylane import qchem

        xyz = coordinates.detach().cpu().double().numpy()
        mol = qchem.Molecule(self.symbols, xyz, basis_name=self.basis, charge=self.charge)
        basis = mol.basis_set
        overlap = qchem.overlap_matrix(basis)()
        core = qchem.core_matrix(basis, mol.nuclear_charges, xyz)()
        eri = qchem.repulsion_tensor(basis)()
        constant = float(np.asarray(qchem.nuclear_energy(mol.nuclear_charges, xyz)()).item())
        for position, charge in point_charges:
            point = np.asarray(position, dtype=float).reshape(1, 3)
            distances = np.linalg.norm(xyz - point, axis=1)
            if np.any(distances == 0):
                raise ValueError("point charge coincides with a nucleus")
            core = core + qchem.attraction_matrix(basis, [charge], point)()
            constant += np.dot(mol.nuclear_charges, charge / distances)
        if self.correction is not None:
            delta = self.correction(coordinates).detach().cpu().numpy()
            if delta.shape != core.shape or not np.allclose(delta, delta.T):
                raise ValueError("expected symmetric AO correction")
            core = core + delta
        return tuple(np.asarray(a) for a in (overlap, core, eri)) + (constant, mol.n_electrons)

    def __call__(self, coordinates, point_charges=()):
        import numpy as np
        from scipy.linalg import eigh

        overlap, h, eri, constant, electrons = self.integrals(coordinates, point_charges)
        if electrons % 2 or not 0 < electrons <= 2 * len(h):
            raise ValueError("closed-shell electron count required")
        density = np.zeros_like(h)
        for iteration in range(100):
            fock = h + np.einsum("pqrs,rs->pq", eri, density)
            fock -= 0.5 * np.einsum("prqs,rs->pq", eri, density)
            _, orbitals = eigh(fock, overlap)
            occupied = orbitals[:, :electrons // 2]
            updated = 2 * occupied @ occupied.T
            if np.linalg.norm(updated - density) < 1e-10:
                energy = constant + 0.5 * np.sum(updated * (h + fock))
                return QMResult(torch.as_tensor(energy), torch.from_numpy(updated),
                                torch.from_numpy(orbitals), {"converged": True,
                                "iterations": iteration + 1})
            density = 0.5 * (density + updated)
        raise RuntimeError("RHF density failed to converge in 100 iterations")


class Block2Adapter:
    """Small block2 bridge for a driver exposing ``run(hamiltonian)``."""

    def __init__(self, driver: Any):
        self.driver = driver

    def __call__(self, hamiltonian: Any) -> QMResult:
        if not hasattr(self.driver, "run"):
            raise TypeError("block2 driver must expose run(hamiltonian)")
        result = self.driver.run(hamiltonian)
        energy = result.energy if hasattr(result, "energy") else result
        return QMResult(torch.as_tensor(energy), metadata={"backend": "block2"})


class ReactiveHamiltonian(nn.Module):
    """Differentiable reference Hamiltonian with arbitrary-order hyperedges."""

    def __init__(self, feature_dim: int, hidden_dim: int = 64, max_order: int = 4):
        super().__init__()
        if feature_dim < 1 or hidden_dim < 1 or max_order < 1:
            raise ValueError("feature_dim, hidden_dim and max_order must be positive")
        self.max_order = max_order
        self.project = nn.Linear(feature_dim, hidden_dim)
        self.one_body = nn.Linear(hidden_dim, 1)
        self.order_weights = nn.Parameter(torch.zeros(max_order))
        self.distance_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, coordinates: Tensor, features: Tensor,
                hyperedges: Sequence[Sequence[int]] = ()) -> Tensor:
        if coordinates.ndim != 2 or coordinates.shape[-1] != 3:
            raise ValueError("coordinates must have shape (n_sites, 3)")
        if features.ndim != 2 or features.shape[0] != coordinates.shape[0]:
            raise ValueError("features must have shape (n_sites, feature_dim)")
        state = torch.tanh(self.project(features))
        energy = self.one_body(state).sum()
        for edge in hyperedges:
            edge = tuple(edge)
            if not edge or len(edge) > self.max_order or any(i < 0 or i >= len(state) for i in edge):
                raise ValueError("hyperedge has invalid order or site index")
            product = state[list(edge)].prod(dim=0).mean()
            distances = torch.pdist(coordinates[list(edge)]) if len(edge) > 1 else coordinates.new_zeros(1)
            geometry = torch.exp(-self.distance_scale.abs() * distances.square()).mean()
            energy = energy + self.order_weights[len(edge) - 1] * product * geometry
        return energy.squeeze()


class HigherOrderEmbedding(nn.Module):
    """Embed arbitrary PESC hyperedges into site responses."""

    def __init__(self, feature_dim: int, output_dim: int, max_order: int = 4):
        super().__init__()
        if max_order < 1:
            raise ValueError("max_order must be positive")
        self.max_order = max_order
        self.projection = nn.Linear(feature_dim, output_dim)
        self.order_scale = nn.Parameter(torch.ones(max_order))

    def forward(self, features: Tensor, hyperedges: Sequence[Sequence[int]]) -> Tensor:
        if features.ndim != 2:
            raise ValueError("features must be a rank-2 tensor")
        output = features.new_zeros((features.shape[0], self.projection.out_features))
        projected = self.projection(features)
        for edge in hyperedges:
            edge = tuple(edge)
            if not edge or len(edge) > self.max_order:
                raise ValueError("hyperedge order exceeds max_order")
            if any(i < 0 or i >= len(features) for i in edge):
                raise ValueError("hyperedge contains an invalid site index")
            message = projected[list(edge)].prod(dim=0) * self.order_scale[len(edge) - 1]
            output[list(edge)] = output[list(edge)] + message
        return output
