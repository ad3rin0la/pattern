import unittest
import numpy as np
from tope.quantum.perc.ab_initio import ActiveHamiltonian, tensor
from tope.quantum.perc.ab_initio.joint import hamiltonian


class Bridge(unittest.TestCase):
    def test_interacting_sector(self):
        rng = np.random.default_rng(42)
        h = rng.normal(size=(4, 4))
        v = rng.normal(size=(4,) * 4)
        v = v - v.swapaxes(0, 1)
        v = v - v.swapaxes(2, 3)
        a = ActiveHamiltonian(h + h.T, v + v.transpose(2, 3, 0, 1), 2, 0.3)
        H, bits = hamiltonian(a.h, a.v, 2)
        states = [
            tensor.product([np.eye(2)[(b >> i) & 1] for i in range(4)]) for b in bits
        ]
        mpo = a.mpo(3.0)
        y = [tensor.apply(mpo, x) for x in states]
        np.testing.assert_allclose(
            [[tensor.inner(x, z) for z in y] for x in states],
            H.toarray() + 0.3 * np.eye(6),
            atol=1e-10,
        )

    def test_hydrogen(self):
        from tope.quantum.perc.integrals import molecular_integrals

        a = ActiveHamiltonian.from_native(
            molecular_integrals([1, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]])
        )
        ref = a.reference(np.diag([1.0, 1.0, 0.0, 0.0]), sweeps=0)
        self.assertTrue(ref["accepted"])
        self.assertAlmostEqual(ref["total_energy"], -1.13727594, places=6)
        e, _, _ = a.dmrg([1, 1, 0, 0], penalty=2.0, bond_dim=8, sweeps=8)
        self.assertAlmostEqual(float(e.real), ref["total_energy"], places=7)
