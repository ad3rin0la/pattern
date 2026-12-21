import unittest
import numpy as np
from tope.quantum.perc.ab_initio.tensor import *


class Tests(unittest.TestCase):
    def test_response(self):
        for n in [8, 32, 100]:
            b = product([[1, 0]] * n)
            w = [I.reshape(1, 1, 2, 2)] * n
            w = list(w)
            w[0] = 0.2 * Z.reshape(1, 1, 2, 2)
            x, h, ok = response(w, b, 0.2, 1e-7)
            self.assertTrue(ok)
            self.assertLess(abs(inner(b, x) - 1.25), 1e-7)

    def test_fermion(self):
        a = product([[0, 1], [1, 0], [0, 1]])
        self.assertAlmostEqual(rdm(a, [0], [0]), 1)
        self.assertAlmostEqual(rdm(a, [0, 2], [0, 2]), 1)
        self.assertAlmostEqual(cumulant2(a, [0, 2], [0, 2]), 0)

    def test_compress(self):
        a = product([[1, 0]] * 5)
        b = product([[0, 1]] * 5)
        x = add(a, b)
        y, e = compress(x, 1)
        self.assertAlmostEqual(e, 1)
        self.assertAlmostEqual(norm(add(x, scale(y, -1))), 1)

    def test_mpo(self):
        a = product([[1, 0]] * 4)
        w = sum_mpo([(1, [Z, I, I, I]), (2, [I, Z, I, I])])
        self.assertAlmostEqual(inner(a, apply(w, a)), 3)


if __name__ == "__main__":
    unittest.main()
