from pathlib import Path
import unittest

import numpy as np
import torch

from tope.quantum.perc.continued_mlip import ContinuedFCI, continued_angular
from tope.quantum.perc.spin_teacher import SpinTeacher

ROOT = Path(__file__).resolve().parents[1] / "benchmarks/perc_angular"


class TestContinuation(unittest.TestCase):
    def test_crossing(self):
        ref = ContinuedFCI()
        ref.ground(np.diag([0., 1.]))
        self.assertEqual(ref.ground(np.diag([0., -1.])), -1.)
        self.assertEqual(ref.full_solves, 2)

    def test_stencil(self):
        ref = ContinuedFCI()
        z = torch.tensor([1, 1])
        for d in (.74, .741):
            x = torch.tensor([[0.,0,0],[d,0,0]], dtype=torch.double)
            e, f = ref(z, x)
            a, b = SpinTeacher(0)(z, x)
            torch.testing.assert_close(e, a, atol=1e-9, rtol=0)
            torch.testing.assert_close(f, b, atol=1e-6, rtol=0)
        self.assertEqual((ref.full_solves, ref.reused), (1, 13))

    def test_blend(self):
        z = torch.tensor([1,1])
        x = torch.tensor([[0.,0,0],[.74,0,0]], dtype=torch.double)
        cheap = continued_angular(ROOT, start=1, stop=2)
        torch.testing.assert_close(cheap.evaluate(z,x), cheap.potential.predict(z,x))
        self.assertEqual(cheap.reference.full_solves, 0)
        model = continued_angular(ROOT, start=.05, stop=.15)
        self.assertTrue(0 < model.score(z,x) < 1)
        _, f = model.evaluate(z,x)
        dx = torch.zeros_like(x)
        dx[1,0] = 1e-5
        fd = (model.evaluate(z,x-dx)[0]-model.evaluate(z,x+dx)[0])/2e-5
        torch.testing.assert_close(f[1,0], fd, atol=2e-6, rtol=0)
        high = continued_angular(ROOT, start=0, stop=.01)
        torch.testing.assert_close(high.evaluate(z,x), ContinuedFCI()(z,x))

    def test_bent(self):
        z = torch.ones(3, dtype=torch.long)
        x = torch.tensor([[0.,0,0],[.81,0,0],[.35,.9,0]], dtype=torch.double)
        ref = ContinuedFCI()
        cold = ContinuedFCI()
        cold.ground = lambda h: np.linalg.eigvalsh(h)[0]
        torch.testing.assert_close(ref(z,x), cold(z,x), atol=1e-6, rtol=0)
        self.assertGreater(ref.reused, 0)
