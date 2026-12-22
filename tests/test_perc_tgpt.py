import pytest
import torch

from tope.quantum.perc.tgpt import TGPT
from tope.quantum.perc.mlip import PERCCCANN, PERCMLIP


@pytest.fixture
def case():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        model = TGPT({1: -10., 8: -100.}, sectors=2)
        with torch.no_grad():
            model.readout.normal_()
            model.blocks.normal_()
    return model, torch.tensor([8, 1, 1, 1]), torch.tensor(
        [[0., 0., 0.], [.8, .1, 0.], [0., .9, 0.], [.2, .1, 1.]], dtype=torch.double)


def test_geometry(case):
    m, z, x = case
    p = [3, 0, 2, 1]
    Q = x.new_tensor([[0, 1, 0], [-1, 0, 0], [0, 0, -1]])
    y = x[p]@Q+2
    e, f = m.predict(z, x)
    a, b = m.predict(z[p], y)
    torch.testing.assert_close(a, e)
    torch.testing.assert_close(b, f[p]@Q)
    fields = m.describe(z, x)[2]
    other = m.describe(z[p], y)[2]
    for key in ('vector', 'field'):
        torch.testing.assert_close(fields[key][p]@Q, other[key])
    assert fields['charge'].sum().abs() < 1e-12
    assert fields['charge'].abs().max() > 1e-6
    assert (fields['state'].norm(dim=1) < 1).all()
    assert fields['order'][0, 1] < m.describe(z[:2], x[:2])[2]['order'][0, 1]


def test_forces_and_training(case):
    m, z, x = case
    engine = PERCMLIP(PERCCCANN(width=4, global_field=m).double())
    e, f = engine.evaluate(z, x)
    for d in torch.eye(x.numel(), dtype=x.dtype).view(-1, *x.shape)*1e-5:
        fd = (m(z, x-d)-m(z, x+d))/2e-5
        torch.testing.assert_close(fd, (f*d).sum()/1e-5, atol=2e-8, rtol=1e-6)
    engine.potential.loss((z, x, e, f+1.1*f)).backward()
    for parameter in (m.library, m.readout):
        assert parameter.grad.isfinite().all() and parameter.grad.norm() > 0


def test_limits_and_validation(case):
    m, z, x = case
    e, f = m.predict(z[:1], x[:1])
    assert e == -100 and f.norm() == 0
    assert abs(float(m(z, x*1e5).detach())+130) < 1e-8
    with pytest.raises(ValueError):
        m(z+1, x)
    with pytest.raises(ValueError):
        m(z, x*0)


def test_operator(case):
    m, z, x = case
    h = m(z, x, sector=1)
    torch.testing.assert_close(h, h.T)
    assert not torch.allclose(h, m(z, x, sector=0))
    torch.linalg.eigvalsh(h)[0].backward()
    assert m.blocks.grad[1].norm() > 0


def test_h3_competition_and_cutoff(case):
    m, z, x = case
    z = z[1:]
    x = x.new_tensor([[0, 0, 0], [1, 0, 0], [-1, 0, 0]])
    _, features, fields = m.describe(z, x)
    assert features[11] > 0 and abs(features[12]) < 1e-14
    assert fields['vector'][0].norm() < 1e-14
    x[2] = x.new_tensor([0, 1, 0])
    assert m.describe(z, x)[2]['vector'][0].norm() > 0
    with torch.no_grad():
        m.readout[-2:] = 0  # isolate compact support
    x[1, 0] = m.cutoff
    e, f = m.predict(z[:2], x[:2])
    assert e == -20 and f.norm() == 0
    x[1, 0] -= 1e-5
    assert m.predict(z[:2], x[:2])[1].norm() < 1e-8
