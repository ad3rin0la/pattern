import unittest
import numpy as np
from tope.quantum.perc.ab_initio.adaptive_solver import (
    solve,
    block_problem,
    connected_covariance,
    choose,
)


class Tests(unittest.TestCase):
    def test_chain(self):
        for n in (32, 128, 1024):

            def L(x):
                return 0.2 * (np.r_[0, x[:-1]] + np.r_[x[1:], 0])

            b = np.eye(1, n).ravel()
            r = solve(L, b, 0.4)
            self.assertTrue(r.accepted)
            self.assertLess(r.basis.shape[1], 32)
            if n <= 128:
                A = np.eye(n) - 0.2 * (np.eye(n, k=1) + np.eye(n, k=-1))
                self.assertLessEqual(
                    np.linalg.norm(np.linalg.solve(A, b) - r.response), r.bound + 1e-14
                )
            s = solve(L, b, 0.4, inherited=r.basis)
            self.assertTrue(s.accepted)
            self.assertEqual(len(s.history), 1)

    def test_blocks(self):
        L, b, rho, recover = block_problem(
            [np.eye(2) * 2, np.eye(2) * 3], {(0, 1): np.eye(2) * 0.4}, np.ones(4)
        )
        r = solve(L, b, rho)
        A = np.block(
            [[2 * np.eye(2), 0.4 * np.eye(2)], [0.4 * np.eye(2), 3 * np.eye(2)]]
        )
        self.assertTrue(r.accepted)
        np.testing.assert_allclose(
            recover(r.response), np.linalg.solve(A, np.ones(4)), atol=1e-8
        )

    def test_sectors(self):
        r = solve(lambda x: 0.2 * x, np.ones(4), 0.2, sectors=[0, 0, 1, 1])
        self.assertTrue(r.accepted)
        self.assertEqual(r.basis.shape[1], 2)

    def test_reject(self):
        with self.assertRaises(ValueError):
            solve(lambda x: x, np.ones(2), 1)
        self.assertFalse(
            solve(lambda x: x[::-1] * 0.4, np.array([1.0, 0]), 0.4, max_rank=1).accepted
        )

    def test_covariance(self):
        np.testing.assert_array_equal(connected_covariance([[2]], [1], [2]), [[0]])

    def test_choose(self):
        best, _ = choose(
            [
                ("bad", lambda x: x, np.ones(2), 1),
                ("good", lambda x: 0.2 * x, np.ones(2), 0.2),
            ]
        )
        self.assertEqual(best[0], "good")


if __name__ == "__main__":
    unittest.main()
