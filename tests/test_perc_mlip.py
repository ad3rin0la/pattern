import unittest
import torch
from tope.quantum.perc.mlip import PERCMLIP, PERCCCANN, PERCEN, ACCELERATION


class TestMLIP(unittest.TestCase):
    def setUp(self):
        self.z = torch.tensor([1, 1])
        self.r = torch.tensor([[0., 0., 0.], [.74, 0., 0.]], dtype=torch.double)
        self.model = PERCCCANN(width=4).double()
        self.en = PERCEN()

    def test_training(self):
        sample = next(self.en.labels([(self.z, self.r)]))
        self.assertAlmostEqual(sample[2].item(), -30.39, delta=.05)
        self.model.loss(sample).backward()
        assert torch.isfinite(self.model.router.weight.grad).all()

    def test_switch(self):
        for offset in (-1., -.24, 1.):
            engine = PERCMLIP(self.model, reference=self.en,
                              score=lambda z, x: (x[1]-x[0]).norm()+offset)
            x = self.r
            d = torch.zeros_like(x)
            d[1, 0] = 1e-5
            _, f = engine.evaluate(self.z, x)
            fd = (engine.evaluate(self.z, x-d)[0]-engine.evaluate(self.z, x+d)[0])/2e-5
            torch.testing.assert_close(f[1, 0], fd, atol=1e-6, rtol=1e-6)

    def test_verlet(self):
        engine = PERCMLIP(self.model)
        v = self.r*.01
        m = torch.ones(2, dtype=self.r.dtype)
        frames = list(engine.trajectory(self.z, self.r, v, m, .1, 5))
        self.assertEqual(len(frames), 6)
        total = [e + u.square().sum()/(2*ACCELERATION) for _, u, e, _ in frames]
        self.assertLess(float(max(total)-min(total)), 1e-6)
