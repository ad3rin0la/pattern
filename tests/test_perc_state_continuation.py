import unittest
import numpy as np
from tope.quantum.perc.state_continuation import boost, factor_energy, generalized_ground, lift, project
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

    def test_singular_metric(self):
        v = np.array([[1, 1, 1j], [0, 0, 1]])
        g = v.conj().T @ v
        h = v.conj().T @ np.diag([-2, 3]) @ v
        e, f = generalized_ground(h, g)
        self.assertAlmostEqual(e, -2)
        np.testing.assert_allclose(f.conj().T @ g @ f, [[1]])
        self.assertAlmostEqual(factor_energy(f, h, g)[0], e)
        with self.assertRaises(ValueError):
            generalized_ground(np.eye(2), np.diag([-1, 1]))

    def test_coherence_and_gradient(self):
        h = np.array([[0, 1j], [-1j, 0]])
        g = np.eye(2)
        self.assertAlmostEqual(factor_energy(g, h, g)[0], 0)
        self.assertAlmostEqual(factor_energy([[1], [1j]], h, g)[0], -1)
        f = np.array([[1, .3j], [.2j, 2]])
        direction = np.array([[.1j, 1], [1j, -.5]])
        g[0, 0] = 2
        grad = factor_energy(f, h, g)[1]
        def energy(t):
            return factor_energy(f + t*direction, h, g)[0]
        self.assertAlmostEqual((energy(1e-6)-energy(-1e-6))/2e-6,
                               2*np.vdot(grad, direction).real)

    def test_filter(self):
        a, b = np.array([.2, .3, 0]), np.array([0, 0, .8])
        x, y = lift(a, .7), lift(b, .3)
        p = chord_weight(a, b, .3)
        np.testing.assert_allclose(project(x+y), (1-p)*a + p*b)
        u = [.1, -.4, .2]
        np.testing.assert_allclose(boost(x+y, u), boost(x, u)+boost(y, u))
        def rho(r):
            i, j, k = r
            return np.array([[1+k, i-1j*j], [i+1j*j, 1-k]])/2
        d, v = np.linalg.eigh(rho(u))
        root = (v*np.sqrt(d)) @ v.conj().T
        filtered = root @ rho(project(x+y)) @ root
        np.testing.assert_allclose(rho(project(boost(x+y, u))), filtered/filtered.trace())
