"""Optional external QM/MM reference adapters; native PERC solvers remain primary.

PennyLane and block2 are optional validation dependencies, not required for
importing PERC. Reactive primitives are shared with the native package.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
from torch import Tensor

from .reactive import ReactiveHamiltonian, HigherOrderEmbedding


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

__all__ = ["QMResult", "ElectronicCCANNAdapter", "Block2Adapter",
           "ReactiveHamiltonian", "HigherOrderEmbedding"]
