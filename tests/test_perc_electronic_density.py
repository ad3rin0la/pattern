"""Exercise the PERC modules independently of optional graph dependencies."""
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

root = Path(__file__).resolve().parents[1] / 'tope' / 'quantum'
for name, path in [('_density_q', root), ('_density_q.perc', root/'perc'),
                   ('_density_q.perc.compression', root/'perc'/'compression')]:
    package = ModuleType(name)
    package.__path__ = [str(path)]
    sys.modules[name] = package

from _density_q.perc.electronic_density import electronic_density, TensorTrain
from _density_q.perc.electron_nuclear_ccann import CCANNFeedback
from _density_q.perc.reference_discovery import ReferenceDiscovery


def ket(bits, scale=1):
    basis = torch.eye(2, dtype=torch.cdouble)
    return TensorTrain.product([basis[int(i)] for i in bits], scale)


def test_slater_and_parity():
    x = ket('110').add(ket('011', 1j))
    d = electronic_density(x, range(3))
    assert d.gamma[0, 2] == -.5j
    assert d.Gamma[0, 1, 1, 2] == .5j
    assert d.cumulant.abs().max() < 1e-12
    torch.testing.assert_close(torch.einsum('pqrq->pr', d.Gamma), d.gamma)


def test_correlated_and_nuclear_trace():
    a = torch.tensor(2., dtype=torch.double, requires_grad=True)
    x = ket('1100').add(ket('0011', a))
    d = electronic_density(x, range(4))
    assert d.cumulant[0, 1, 2, 3].real.item() == pytest.approx(.4)
    d.Gamma[0, 1, 2, 3].real.backward()
    assert a.grad.item() == pytest.approx(-.12)
    y = ket('10100').add(ket('01011', 2))
    mixed = electronic_density(y, [0, 2, 3, 4])
    torch.testing.assert_close(d.gamma, mixed.gamma)
    assert mixed.Gamma[0, 1, 2, 3] == 0
    assert mixed.cumulant[0, 1, 0, 1].real.item() == pytest.approx(.16)


def test_shared_feedback_and_retrieval():
    class Model:
        modal = SimpleNamespace(in_features=5)

        def __call__(self, *args, modal):
            return modal.clone()

    x = ket('10').add(ket('01'))
    h = SimpleNamespace(shape=x.shape, values=lambda *_: {})
    bridge = CCANNFeedback(h, Model(), None, torch.zeros(1, 3), None,
                           SimpleNamespace(nsites=1), [], [(0,)],
                           orbital_sites=(0, 1), orbital_atoms=(0, 0))
    out, modal, d = bridge.report_with_density(x)
    torch.testing.assert_close(out, d.features().sum(0, keepdim=True).float())
    torch.testing.assert_close(bridge.report(x)[1], modal)
    memory = ReferenceDiscovery(10, 2)
    args = (d, lambda v: np.diag([0., 1.]) @ v, lambda: [1., 0.])
    assert memory.solve(*args)[-1]
    assert not memory.solve(*args)[-1]
    assert memory(d).sum().item() == pytest.approx(1.)


def test_invalid_chart_and_zero_state():
    for sites in [[], [1, 0], [0, 0], [2]]:
        with pytest.raises(ValueError):
            electronic_density(ket('10'), sites)
    with pytest.raises(ValueError):
        electronic_density(ket('10', 0), [0])


@pytest.mark.parametrize('phase', [1., 1j])
@pytest.mark.parametrize('probes', [(), ((0, 1), (0, 1, 2, 3))])
def test_phase_routing_without_dense_exports(monkeypatch, phase, probes):
    from _density_q.perc.electronic_density import ElectronicDensity

    def forbidden(*args):
        raise AssertionError('unexpected dense export or pair sweep')

    for name in ('Gamma', 'cumulant'):
        monkeypatch.setattr(ElectronicDensity, name, property(forbidden))
    if probes:
        monkeypatch.setattr(ElectronicDensity, 'entries', forbidden)
    extra = sum(map(len, probes))

    class Model:
        modal = SimpleNamespace(in_features=5+extra)

        def __call__(self, *args, modal):
            return modal.clone()

    h = SimpleNamespace(shape=(2,)*4, values=lambda *_: {})
    feedback = CCANNFeedback(h, Model(), None, torch.zeros(1, 3), None,
                             SimpleNamespace(nsites=1), [], [(0,)]*3,
                             orbital_sites=range(4), orbital_atoms=(0,)*4,
                             density_probes=probes)
    bank = ReferenceDiscovery(20+extra, 2, capacity=2)
    results = []
    for i, sign in enumerate((1, -1)):
        state = ket('1100').add(ket('0011', sign*phase))
        out, _, d = feedback.report_with_density(state)
        results.append((out, d))
        if probes:
            expected = torch.tensor([complex(sign*phase/2)]*2)
            torch.testing.assert_close(torch.view_as_complex(out[0, 7:].clone().reshape(2, 2)), expected)
        bank.solve(d, lambda v: v, lambda: np.eye(2)[i], refresh=True)
    assert not torch.allclose(results[0][0], results[1][0])
    for i, (_, d) in enumerate(results):
        assert bank(d).argmax().item() == i


def test_stream_and_dense_export_agree():
    x = ket('1100').add(ket('0011', 1j)).add(ket('0101', -2))
    d = electronic_density(x, range(4))
    dense = d.Gamma
    import itertools
    for idx in itertools.product(range(4), repeat=4):
        torch.testing.assert_close(dense[idx], d.element(*idx))
    with pytest.raises(ValueError):
        electronic_density(x, range(4), probes=[(1, 4)])


def test_coherent_projection_matches_dense(monkeypatch):
    x = ket('10010').add(ket('01001', 1j)).add(ket('10001', -2))
    d = electronic_density(x, (0, 1, 3, 4))
    w = torch.arange(1, 5, dtype=torch.double).to(torch.cdouble)/4
    ref = torch.einsum('pqrs,r,s->pq', d.Gamma+d.cumulant, w, w.square()).triu(1) @ w
    monkeypatch.setattr(type(d), 'entries', lambda *_: pytest.fail('quartic sweep'))
    f = d.features()
    torch.testing.assert_close(torch.complex(f[:, 3], f[:, 4]), ref)


def test_electronic_swap_traces_nuclear_modes():
    from _density_q.perc.electronic_density import electronic_distance2
    x = ket('100').add(ket('011', 1j))
    y = ket('110').add(ket('001', -1))
    assert electronic_distance2(x, y, (0, 2)).item() == pytest.approx(0)
    assert electronic_distance2(x, ket('100'), (0, 2)).item() == pytest.approx(.5)


def test_triple_coherence_collision_and_checkpoint():
    a = ket('111000').add(ket('000111'))
    b = ket('111000').add(ket('000111', -1))
    class Model:
        modal = SimpleNamespace(in_features=6)

        def __call__(self, *args, modal):
            return modal.clone()

    h = SimpleNamespace(shape=a.shape, values=lambda *_: {})
    feedback = CCANNFeedback(h, Model(), None, torch.zeros(1, 3), None,
                             SimpleNamespace(nsites=1), [], [(0,)]*5,
                             orbital_sites=range(6), orbital_atoms=(0,)*6,
                             density_anchors=(a,))
    ma, _, da = feedback.report_with_density(a)
    mb, _, db = feedback.report_with_density(b)
    torch.testing.assert_close(da.gamma, db.gamma)
    torch.testing.assert_close(da.Gamma, db.Gamma)
    torch.testing.assert_close(ma[:, :5], mb[:, :5])
    assert ma[0, 5] == 0 and mb[0, 5] == 2
    bank = ReferenceDiscovery(30, 2, capacity=2)
    for i, d in enumerate((da, db)):
        bank.solve(d, lambda v: v, lambda: np.eye(2)[i], refresh=True)
    restored = ReferenceDiscovery(30, 2, capacity=2)
    restored.load_state_dict(bank.state_dict())
    for i, d in enumerate((da, db)):
        assert restored(d).argmax().item() == i
        result = restored.solve(d, lambda v: v, lambda: pytest.fail('miss'), k=1)
        assert abs(result[1][i]) == pytest.approx(1)


@pytest.mark.parametrize('connected', [False, True])
def test_general_pair_action_and_gradient(monkeypatch, connected):
    x = ket('10010').add(ket('01001', 1j)).add(ket('10001', -2))
    d = electronic_density(x, (0, 1, 3, 4))
    weights = torch.randn(4, 4, dtype=torch.cdouble, requires_grad=True)
    dense = d.cumulant if connected else d.Gamma
    expected = torch.einsum('pqrs,rs->pq', dense, weights.triu(1))
    monkeypatch.setattr(type(d), 'entries', lambda *_: pytest.fail('quartic sweep'))
    actual = d.pair_action(weights, connected=connected)
    torch.testing.assert_close(actual, expected)
    def grad(y):
        return torch.autograd.grad(y.abs().square().sum(), weights)[0]
    torch.testing.assert_close(grad(actual), grad(expected))
    u, v = weights[:2], weights[2:]
    skew = u.T @ v - v.T @ u
    torch.testing.assert_close(d.factor_action(u, v, connected=connected),
                               torch.einsum('pqrs,rs->pq', dense, skew.triu(1)))


def test_adaptive_ccann_grows_for_triple_coherence():
    from _density_q.perc.electronic_density import ElectronicAtlas

    class Model:
        modal = SimpleNamespace(in_features=6)

        def __call__(self, *args, modal):
            return modal.clone()

    a = ket('111000').add(ket('000111'))
    b = ket('111000').add(ket('000111', 1j))
    c = ket('111000', -1j).add(ket('000111', -1j))
    h = SimpleNamespace(shape=a.shape, values=lambda *_: {})
    feedback = CCANNFeedback(h, Model(), None, torch.zeros(1, 3), None,
                             SimpleNamespace(nsites=1), [], [(0,)]*5,
                             orbital_sites=range(6), orbital_atoms=(0,)*6)
    atlas = ElectronicAtlas(range(6))
    assert feedback.report_adaptive(a, atlas)[0] == 0
    slot, row, reports, _ = feedback.report_adaptive(b, atlas)
    assert slot == 1 and len(reports) == 2
    torch.testing.assert_close(row, torch.tensor([1., 0.], dtype=torch.double))
    assert reports[0][0, -1] == 1 and reports[1][0, -1] == 0
    slot, row, _, _ = feedback.report_adaptive(c, atlas)
    assert slot == 0 and len(atlas) == 2
    torch.testing.assert_close(row, torch.tensor([0., 1.], dtype=torch.double))
