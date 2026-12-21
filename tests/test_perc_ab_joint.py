import unittest
import numpy as np
from tope.quantum.perc.ab_initio.joint import *


class JointTests(unittest.TestCase):
    def test_slater(self):
        ds = bits(6, 3)
        x = np.eye(1, len(ds)).ravel()
        C, _ = cumulants(x, ds, 6)
        self.assertLess(np.linalg.norm(C[2]), 1e-12)
        self.assertLess(np.linalg.norm(C[3]), 1e-12)

    def test_derivative(self):
        rng = np.random.default_rng(2)
        ds = bits(5, 3)
        x = rng.normal(size=len(ds))
        x /= np.linalg.norm(x)
        y = rng.normal(size=len(ds))
        y -= x * (x @ y)
        C, D = cumulants(x, ds, 5, y)
        a, _ = cumulants(x + 1e-5 * y, ds, 5)
        b, _ = cumulants(x - 1e-5 * y, ds, 5)
        for k in C:
            np.testing.assert_allclose(D[k], (a[k] - b[k]) / 2e-5, atol=1e-7)

    def test_merge(self):
        A = np.array([[2.0, 1.5, 0], [1.5, 2, 1.5], [0, 1.5, 3]]) + np.eye(3) * 0.3
        g, d, e, h = merge_preconditioner(A, target=0.5)
        self.assertLess(len(g), 3)
        self.assertLessEqual(h[-1][1], 0.5)

    def test_joint(self):
        n = 4
        h = np.diag([-2.0, -1.0, 1.0, 2.0])
        h[0, 2] = h[2, 0] = 0.4
        v = np.zeros((n,) * 4)
        p = np.diag([1.0, 0, 0, 0])
        r = joint(h, v, 2, p, det_budget=2, sweeps=1)
        self.assertTrue(r["accepted"])
        self.assertLess(r["response_bound"], 1e-8)
        self.assertLessEqual(r["energy"], r["selected_energy"] + 1e-10)


if __name__ == "__main__":
    unittest.main()
