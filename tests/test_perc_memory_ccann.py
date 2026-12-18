import pytest
import torch

from tope.quantum.perc.memory_ccann import MemoryCCANN
from tope.quantum.perc.operator_memory import OperatorMemory
from tope.quantum.perc.hyperspherical import invariant_stalk


@pytest.fixture
def sample():
    with torch.random.fork_rng():
        torch.manual_seed(42)
        m = MemoryCCANN(OperatorMemory([.4, 1., 2.], .7, 2, rank=2), width=8)
        z = torch.tensor([1, 8, 1])
        x = torch.tensor([[0., 0., 0.], [.9, .1, 0.], [.2, .7, .3]], dtype=torch.double)
        return m, z, x


def test_angular(sample):
    m, z, x = sample
    r, h, lap = m.angular(m.memory.physical(x), len(z))
    ref = invariant_stalk(x, torch.ones_like(z), 4)
    torch.testing.assert_close(r, ref[0])
    torch.testing.assert_close(h, ref[2:])
    torch.testing.assert_close(lap, h*h.new_tensor([12., 32.]))


def test_joint(sample):
    m, z, x = sample
    e, f = m.predict(z, x)
    p = [1, 2, 0]
    ep, fp = m.predict(z[p], x[p]+2)
    torch.testing.assert_close(e, ep)
    torch.testing.assert_close(f[p], fp)
    v = torch.randn_like(x)
    step = 1e-5
    num = (m.predict(z, x-step*v)[0]-m.predict(z, x+step*v)[0])/(2*step)
    torch.testing.assert_close((v*f).sum(), num, atol=1e-7, rtol=1e-6)
    m.loss((z, x, e.detach(), torch.zeros_like(x))).backward()
    for param in (m.router.weight, m.spectral.weight, m.species.weight,
                  m.memory.controller.weight, m.memory.tensor.right.weight):
        assert torch.isfinite(param.grad).all() and param.grad.norm() > 0


def test_dmrg_switch(sample):
    m, _, x = sample
    z = torch.tensor([1, 1])
    r = x[:2].clone()
    r[1] = r.new_tensor([.74, 0., 0.])
    def score(z, x):
        return (x[1]-x[0]).norm() - .24
    surface = m.adaptive(score, ms=0)
    e, f = surface.evaluate(z, r)
    ml = m.predict(z, r)[0]
    assert float((2*e-ml).detach()) == pytest.approx(-30.9471, abs=.001)
    dr = torch.zeros_like(r)
    dr[1, 0] = 1e-5
    num = (surface.evaluate(z, r-dr)[0]-surface.evaluate(z, r+dr)[0])/2e-5
    torch.testing.assert_close(f[1, 0], num, atol=2e-5, rtol=1e-6)


@pytest.mark.parametrize('device', ['cpu', 'cuda', 'mps'])
def test_device(sample, device):
    if (device == 'cuda' and not torch.cuda.is_available()) or (device == 'mps' and not torch.backends.mps.is_available()):
        pytest.skip(device)
    m, z, x = sample
    e, f = m.predict(z, x)
    a, b = m.float().to(device).predict(z.to(device), x.float().to(device), training=True)
    torch.testing.assert_close(a.cpu(), e.float(), atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(b.cpu(), f.float(), atol=2e-5, rtol=1e-4)
    b.square().sum().backward()
    assert torch.isfinite(m.memory.controller.weight.grad).all()


def test_batched_matches_explicit_cells(sample):
    from tope.quantum.perc.foundation import pair_candidates
    m, z, x = sample
    for scale in (1., 5., 10.):
        a, b = m.predict(z, scale*x)
        c, d = m.energy_forces(z, scale*x, pair_candidates(len(z)))
        torch.testing.assert_close(a, c)
        torch.testing.assert_close(b, d)
