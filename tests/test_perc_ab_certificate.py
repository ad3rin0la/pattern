import unittest
import numpy as np
from tope.quantum.perc.ab_initio.closure_contraction import certify


class Tests(unittest.TestCase):
    def check(self, L, b, V, W=None):
        c = certify(L, b, V, degree=12, metric=W)
        e = np.linalg.solve(np.eye(len(b)) - L, b) - c.response
        err = np.linalg.norm(e) if W is None else np.sqrt(np.vdot(e, W @ e).real)
        self.assertLessEqual(err, min(c.bound, c.residual_bound) + 1e-12)
        return c

    def test_chain(self):
        for n in (8, 32, 128):
            L = 0.2 * (np.eye(n, k=1) + np.eye(n, k=-1))
            b = np.eye(n)[:, 0]
            c = self.check(L, b, np.eye(n)[:, :5])
            self.assertLess(c.rho, 0.4)

    def test_complex_weighted(self):
        L = np.array([[0.1, 0.1j], [0.03, 0.2]])
        b = np.array([1, 1j])
        self.check(L, b, np.array([[1], [0]]), np.diag([2.0, 3.0]))

    def test_exact_closure(self):
        c = certify(np.diag([0.3, 0.2]), np.array([1.0, 0]), np.array([[1.0], [0.0]]))
        self.assertTrue(c.accepted)

    def test_reject(self):
        with self.assertRaises(ValueError):
            certify(np.eye(2), np.ones(2), np.eye(2))

    def test_source_defect(self):
        c = certify(np.zeros((2, 2)), np.ones(2), np.array([[1.0], [0.0]]))
        self.assertFalse(c.accepted)


if __name__ == "__main__":
    unittest.main()
