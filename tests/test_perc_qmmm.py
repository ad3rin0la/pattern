import torch
import pytest

from tope.quantum.perc import (
    HigherOrderEmbedding, ReactiveHamiltonian, Block2Adapter,
    ElectronicCCANNAdapter, QMResult,
)
from tope.quantum.perc import qmmm


def test_reactive_hamiltonian_and_embedding_support_arbitrary_order():
    torch.manual_seed(4)
    coordinates = torch.randn(7, 3, dtype=torch.float64, requires_grad=True)
    features = torch.randn(7, 5, dtype=torch.float64, requires_grad=True)
    edges = [(0, 1), (0, 1, 2, 3), (1, 2, 3, 4, 5, 6)]
    model = ReactiveHamiltonian(5, hidden_dim=8, max_order=7).double()
    energy = model(coordinates, features, edges)
    energy.backward()
    assert torch.isfinite(coordinates.grad).all() and torch.isfinite(features.grad).all()
    embedding = HigherOrderEmbedding(5, 3, max_order=7).double()
    output = embedding(features.detach(), edges)
    assert output.shape == (7, 3) and torch.isfinite(output).all()


def test_reference_bridge_exports():
    assert qmmm.ReactiveHamiltonian is ReactiveHamiltonian
    assert qmmm.HigherOrderEmbedding is HigherOrderEmbedding
    assert qmmm.ElectronicCCANNAdapter is ElectronicCCANNAdapter
    assert qmmm.Block2Adapter is Block2Adapter
    assert qmmm.QMResult is QMResult


def test_optional_block2_adapter_without_external_dependency():
    class Driver:
        def run(self, operator):
            assert operator == 'test'
            return -1.25
    result = Block2Adapter(Driver())('test')
    assert isinstance(result, QMResult)
    assert result.energy.item() == -1.25
    assert result.metadata == {'backend': 'block2'}
    with pytest.raises(TypeError, match='must expose run'):
        Block2Adapter(object())('test')
