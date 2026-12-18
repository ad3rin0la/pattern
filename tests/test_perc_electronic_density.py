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
