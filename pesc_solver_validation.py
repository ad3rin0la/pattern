"""Run from the repository root with python -m pesc_solver_validation."""
import tempfile

import numpy as np
import torch
from pyblock2.driver.core import DMRGDriver, SymmetryTypes
from tope.quantum.pesc import ElectronicCCANNAdapter, Block2Adapter


def validate():
    model = ElectronicCCANNAdapter(["H", "H"])
    for distance in (0.74, 1.5, 2.5):
        xyz = torch.tensor([[0, 0, 0], [0, 0, distance / 0.529177210903]], dtype=torch.double)
        for charges in ((), [([1.8, 0, 1.9], 0.3)]):
            rhf = model(xyz, charges)
            _, h, eri, constant, electrons = model.integrals(xyz, charges)
            c = rhf.orbitals.numpy()
            h = c.T @ h @ c
            eri = np.einsum("pa,qb,rc,sd,pqrs->abcd", c, c, c, c, eri)
            # One alpha and one beta electron in an orthonormal spatial basis.
            exact = np.kron(h, np.eye(2)) + np.kron(np.eye(2), h)
            exact += eri.transpose(0, 2, 1, 3).reshape(4, 4)
            reference = constant + np.linalg.eigvalsh(exact)[0]
            with tempfile.TemporaryDirectory() as scratch:
                driver = DMRGDriver(scratch=scratch, symm_type=SymmetryTypes.SU2,
                                    n_threads=1, stack_mem=100000000)
                driver.initialize_system(n_sites=2, n_elec=electrons, spin=0)
                mpo = driver.get_qc_mpo(h, eri, ecore=constant, iprint=0)
                ket = driver.get_random_mps(tag="KET", bond_dim=8, nroots=1)

                class Solver:
                    def run(self, operator):
                        return np.float64(driver.dmrg(operator, ket, n_sweeps=6,
                                          bond_dims=[8], noises=[0.0], iprint=0))

                energy = Block2Adapter(Solver())(mpo).energy.item()
                del mpo, ket, driver
            print(distance, bool(charges), rhf.energy.item(), reference, energy)
            assert abs(energy - reference) < 1e-8
            if distance == 0.74 and not charges:
                assert abs(rhf.energy.item() + 1.1167593) < 1e-6


if __name__ == "__main__":
    validate()
