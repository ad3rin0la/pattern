import numpy as np
import pytest
import torch

from tope.quantum.perc.operator_memory import OperatorMemory


@pytest.fixture
def case():
    with torch.random.fork_rng():
        torch.manual_seed(7)
        model = OperatorMemory([0., 1., 2.], .8, dimension=2, rank=2)
        xyz = torch.tensor([[0., 0., .1], [1., .2, .3], [.1, .8, 0.]],
                           dtype=torch.double, requires_grad=True)
        return model, xyz


def test_force_response(case):
    m, x = case
    e, f = m.energy_forces(x, create_graph=True)
    direct, = torch.autograd.grad(m(x), x, create_graph=True)
    torch.testing.assert_close(f, -direct)
    assert torch.autograd.gradcheck(m, (x,))
    params = (m.controller.weight, m.tensor.left.weight, m.tensor.right.weight)
    for a, b in zip(torch.autograd.grad(f.square().sum(), params),
                    torch.autograd.grad(direct.square().sum(), params)):
        assert a.norm() > 0
        torch.testing.assert_close(a, b)


def test_curvature(case):
    m, x = case
    s = m.physical(x)
    b, d, dd = m.differential(m.basis, s)
    for lhs, rhs in ((b, d), (d, dd)):
        actual, = torch.autograd.grad(lhs.sum(), s, retain_graph=True)
        torch.testing.assert_close(actual, rhs.sum(-1))
    v = x.detach().roll(1, 0)
    h = 1e-5
    actual = m.differential.hvp(m(x), x, v)
    numeric = (m.energy_forces(x-h*v)[1] - m.energy_forces(x+h*v)[1])/(2*h)
    torch.testing.assert_close(actual, numeric, atol=1e-8, rtol=1e-6)


def test_symmetry(case):
    m, x = case
    e, f = m.energy_forces(x)
    q = torch.tensor([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]], dtype=x.dtype)
    e2, f2 = m.energy_forces(x.flip(0) @ q + 3)
    torch.testing.assert_close(e2, e)
    torch.testing.assert_close(f2, f.flip(0) @ q)
    torch.testing.assert_close(f.sum(0), torch.zeros_like(x[0]))


def test_discovery_and_state(case):
    m, x = case
    e = m(x)
    def apply(v):
        return np.diag([-1., 1.]) @ v
    with pytest.raises(ValueError):
        m.discover(x, apply, lambda: [1., 1.])
    assert not m.reference.valid.any()
    assert m.discover(x, apply, lambda: [1., 0.])[-1]
    restored = OperatorMemory([0., 1., 2.], .8, 2, rank=2)
    restored.load_state_dict(m.state_dict())
    assert not restored.discover(x, apply, lambda: pytest.fail("unexpected oracle"))[-1]
    torch.testing.assert_close(restored(x), e)


def test_invalid(case):
    m, x = case
    with pytest.raises(ValueError):
        m(x * float('nan'))
    with pytest.raises(ValueError):
        OperatorMemory([1., 1.], 1., 2)
