import unittest
import numpy as np
from tope.quantum.perc.state_continuation import align, benchmark, chord_weight, continue_state


class TestContinuation(unittest.TestCase):
    def test_phase(self):
        v = np.array([1, 1j])
        np.testing.assert_allclose(align(v, -1j*v), v)

    def test_duplicate_states(self):
        h = np.array([[0, 1j], [-1j, 0]])
        e, _, residual = continue_state(np.array([[1, 1, 0], [0, 0, 1]]), h.dot)
        self.assertAlmostEqual(e, -1)
        self.assertLess(residual, 1e-12)

    def test_geodesic(self):
        p = chord_weight(.2, .99, .25, True)
        self.assertAlmostEqual(.2 + .79*p, np.tanh(.75*np.arctanh(.2)+.25*np.arctanh(.99)))
        with self.assertRaises(ValueError):
            chord_weight(1., 0., .5)

    def test_hubbard(self):
        scores = benchmark()
        np.testing.assert_allclose(scores["past/ritz"], [199, 9.676386e-8, 2.59017e-8], rtol=1e-5)
        np.testing.assert_allclose(scores["between/gyro"], [197, .06756807, .03340613], rtol=1e-5)
