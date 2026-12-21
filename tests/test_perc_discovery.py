import unittest

import numpy as np

from tope.quantum.perc.subsystem_continuation import (
    audit, marginal, mixed_benchmark, purification, spin_path,
)
from tope.quantum.perc.reference_discovery import ReferenceDiscovery


class TestSubsystem(unittest.TestCase):
    def test_shared_witness(self):
        rng = np.random.default_rng(4)
        v = rng.normal(size=(12, 3, 2)) + 1j*rng.normal(size=(12, 3, 2))
        f = rng.normal(size=(3, 2)) + 1j*rng.normal(size=(3, 2))
        x = purification(v, f)
        rho = sum(a @ f @ f.conj().T @ a.conj().T for a in v.transpose(2,0,1))
        np.testing.assert_allclose(x @ x.conj().T, rho/rho.trace())
        dims = (2, 3, 2)
        cells = {s: marginal(x, dims, s) for s in [(1,0), (2,1), (0,1,2)]}
        np.testing.assert_allclose(audit(x, dims, cells), 0, atol=1e-12)
        cells[2,1] = np.diag([1.,0,0,0,0,0])
        self.assertGreater(min(audit(x, dims, cells)), .1)
        with self.assertRaises(ValueError):
            purification(np.ones((2,2)), [[1],[-1]])

    def test_noncommuting(self):
        a, b = [marginal(np.linalg.eigh(spin_path(t))[1][:,:1], (2,)*3, (0,))
                for t in (-1, 1)]
        self.assertGreater(np.linalg.norm(a @ b-b @ a), .01)
        self.assertGreater(min(np.linalg.det(a).real, np.linalg.det(b).real), 0)
        scores = mixed_benchmark()
        self.assertLess(scores['ritz'], .022)
        self.assertLess(scores['geodesic'], scores['linear'])

    def test_memory(self):
        bank = ReferenceDiscovery(1, 8, 2)
        for t in [-.5, .5, -.5, 1.]:
            h = spin_path(t)
            def discover():
                return np.linalg.eigh(h)[1][:,0]
            e, _, residual, new = bank.solve([t], h.dot, discover, k=1)
            self.assertAlmostEqual(e, np.linalg.eigvalsh(h)[0])
            self.assertLess(residual, 1e-10)
            if t == .5:
                bank([.1])[0].backward()
                self.assertGreater(bank.controller.weight.grad.norm().item(), 0)
            if t == -.5 and bank.valid.all():
                self.assertFalse(new)
        self.assertEqual(int(bank.valid.sum()), 2)

    def test_crossing(self):
        bank = ReferenceDiscovery(1, 2)
        bank.solve([0], np.diag([-1,1]).dot, lambda: [1,0])
        h = np.diag([1,-1])
        with self.assertRaises(ValueError):
            bank.solve([0], h.dot, lambda: [1,0], ceiling=0)
        self.assertEqual(int(bank.valid.sum()), 1)
        self.assertTrue(bank.solve([0], h.dot, lambda: [0,1], ceiling=0)[3])

    def test_residual_discovery(self):
        bank = ReferenceDiscovery(1, 2, 3)
        bank.solve([0], np.diag([-1,1]).dot, lambda: [1,0])
        h = np.array([[0,1j],[-1j,0]])
        e, _, residual, called = bank.solve([.1], h.dot, lambda: self.fail(), expansions=1)
        self.assertFalse(called)
        self.assertAlmostEqual(e, -1)
        self.assertLess(residual, 1e-12)
        self.assertEqual(int(bank.valid.sum()), 2)
