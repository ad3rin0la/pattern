import math

import numpy as np
import pytest
import torch

from tope.quantum.pesc import (
    PESC, Coupling, QCCANN, binary_couplings, coherent_power, dyson, mix_tones,
    oscillator, push_forward, walk_orders,
    HigherOrderEmbedding, ReactiveHamiltonian,
)


@pytest.mark.parametrize("order", [2, 4, 7])
def test_n_body_mobius_and_closure(order):
    sites = tuple(range(order))
    coefficients = binary_couplings(
        [2 + bin(mask).count("1") for mask in range((1 << order) - 1)] + [2 + order - 3],
        sites,
    )
    assert coefficients[()] == 2
    assert all(coefficients[(site,)] == 1 for site in sites)
    assert coefficients[sites] == -3
    assert all(v == 0 for k, v in coefficients.items() if 1 < len(k) < order)
    complex_ = PESC(sites, [Coupling(sites, -3, 1)])
    active, membership = complex_.membership(2, 1)
    assert len(active) == 1 and membership.nnz == order
    assert complex_.active(3.1) == ()
    assert max(complex_.closure(max_rank=1)) == 1
    cells = complex_.closure(2, 1)
    assert len(cells[order - 1]) == 1
    for rank in range(1, order):
        assert (PESC.boundary(cells, rank) @ PESC.boundary(cells, rank + 1)).nnz == 0


def test_weighted_hodge_triangle():
    complex_ = PESC(range(3), [Coupling((0, 1, 2), 1)])
    cells = complex_.closure()
    np.testing.assert_array_equal(PESC.hodge(cells, 1).toarray(), 3 * np.eye(3))
    unfilled = complex_.closure(max_rank=1)
    hodge = PESC.hodge(unfilled, 1, {1: [1, 2, 3]}).toarray()
    np.testing.assert_allclose(hodge, hodge.T)
    assert np.linalg.eigvalsh(hodge)[0] == pytest.approx(0, abs=1e-12)


def test_four_body_cell_closes_tetrahedral_void():
    sites = (0, 1, 2, 3)
    faces = [Coupling(tuple(site for site in sites if site != skip), 5) for skip in sites]
    complex_ = PESC(sites, faces + [Coupling(sites, 2)])
    assert (2, 5, 2) in complex_.persistence(max_rank=3)
    assert (2, 5, None) in complex_.persistence(max_rank=2)


def test_dyson_diamond_cancellation_and_remainder():
    chi0 = torch.eye(4, dtype=torch.complex128)
    coupling = torch.zeros_like(chi0)
    coupling[1, 0] = coupling[2, 0] = coupling[3, 1] = 1
    coupling[3, 2] = -1
    solution = dyson(chi0, coupling)
    assert solution.value[3, 0] == 0
    assert solution.relative_residual < 1e-12
    amplitude, incoherent, cross = coherent_power(coupling[3, 1:3] * coupling[1:3, 0])
    assert (amplitude.item(), incoherent.item(), cross.item()) == (0, 2, -2)
    coupling[3, 2] = 1j
    terms, remainder = walk_orders(chi0, coupling, 1)
    assert remainder[3, 0] == 1 + 1j
    torch.testing.assert_close(terms.sum(0) + remainder, dyson(chi0, coupling).value)


def test_passive_oscillator_and_gradient():
    dtype = torch.float64
    unit = torch.ones((1, 1), dtype=dtype)
    floor = 0.25
    mass = (math.sqrt(2 - floor) * unit).requires_grad_()
    stiffness = math.sqrt(8 - floor) * unit
    result = oscillator([0, 2, -2], mass, stiffness, unit, unit, mass_floor=floor)
    torch.testing.assert_close(
        result.value.flatten(), torch.tensor([1 / 8, 0.5j, -0.5j], dtype=torch.complex128),
    )
    assert torch.all(result.relative_residual < 1e-12)
    result.value[1].real.sum().backward()
    assert torch.isfinite(mass.grad).all()


def test_block_gauge_covariance_and_coherent_merge():
    dtype = torch.complex128
    features = torch.tensor([[[1], [2j]], [[-1], [-2j]]], dtype=dtype)
    target_features = features[:1]
    source = torch.tensor([0, 1])
    target = torch.zeros(2, dtype=torch.long)
    maps = torch.eye(2, dtype=dtype).expand(2, 2, 2)
    assert push_forward(features, source, target, maps, 1).count_nonzero() == 0
    model = QCCANN(1, 2, attention=True)
    with torch.no_grad():
        model.attention.weight.fill_(0.1)
    source_unitary = torch.tensor([[[0, 1j], [1, 0]], [[0, 1], [-1j, 0]]], dtype=dtype)
    target_unitary = torch.tensor([[[0, -1], [1j, 0]]], dtype=dtype)
    baseline = model(features, source, target, maps, target_features)
    transformed = model(
        source_unitary @ features, source, target,
        target_unitary[target] @ maps @ source_unitary[source].mH,
        target_unitary @ target_features,
    )
    torch.testing.assert_close(transformed, target_unitary @ baseline)


@pytest.mark.parametrize("order", [4, 6])
def test_nth_order_tones_merge_coherently_with_gradient(order):
    u = torch.tensor([2j, -1j], dtype=torch.complex128, requires_grad=True)
    indices = torch.tensor([[0] * order, [0] * order, [1] * order])
    kernels = torch.tensor([1, -1, 3], dtype=torch.float64) * math.factorial(order)
    bins, response = mix_tones(u, indices, kernels, torch.tensor([1, -1]))
    assert bins.tolist() == [-order, order]
    torch.testing.assert_close(
        response, torch.tensor([3 * (-1j) ** order, 0], dtype=torch.complex128),
    )
    response.real.sum().backward()
    assert torch.isfinite(u.grad).all()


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
