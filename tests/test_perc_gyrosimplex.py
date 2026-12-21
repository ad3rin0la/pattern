"""Independent matrix, tensor-train, and geometry controls for logical charts."""
import math

import pytest
import torch

from tope.quantum.perc import (
    AdaptiveComplex, MessagePlan, boost, coherent_density, face_distance,
    fit_chart, gyro_field, gyro_sum, invariant_mass, kraus_transport,
    logical_bloch, lorentz_lift, pauli, project, refine_chart, spin_density,
)
from tope.quantum.perc.electron_nuclear import TensorTrain

D = torch.float64
C = torch.complex128


def close(a, b):
    torch.testing.assert_close(a, b, rtol=2e-12, atol=2e-12)


def chart():
    return (torch.tensor([[.8, .1, -.2], [.2, .4, .3], [-.2, .1, .6]], dtype=D),
            torch.tensor([.1, .25, 2.], dtype=D))


def test_exact_hierarchy_batches_and_mass():
    rng = torch.Generator().manual_seed(7)
    r = torch.randn((4, 37, 6), dtype=D, generator=rng)
    r /= 1 + r.norm(dim=-1, keepdim=True)
    m = torch.rand((4, 37), dtype=D, generator=rng)
    m[:, 4] = 0.
    total = gyro_sum(r, m)
    pieces = torch.stack([gyro_sum(r[:, i:j], m[:, i:j])
                          for i, j in [(25, 37), (0, 2), (2, 25)]], 1)
    close(pieces.sum(1), total)
    close(gyro_sum(project(pieces), invariant_mass(pieces)), total)
    close(invariant_mass(lorentz_lift(r)), torch.ones_like(m))
    p = m / torch.sqrt(1 - (r * r).sum(-1))
    ref = torch.einsum("bm,bmd->bd", p / p.sum(-1, keepdim=True), r)
    close(project(total), ref)
    assert (ref.norm(dim=-1) < 1).all()
    assert not torch.allclose(project(pieces).mean(1), ref)


def test_filter_and_positive_operator_sum():
    r, m = chart()
    rho = spin_density(r)
    messages = lorentz_lift(r) * m[:, None]
    mixture = spin_density(project(messages.sum(0)))
    raw = (messages[:, 0, None, None] * rho).sum(0)
    close(mixture, raw / raw.trace())
    close(mixture.trace(), torch.tensor(1., dtype=C))
    assert torch.linalg.eigvalsh(mixture).min() > 0
    u = torch.tensor([.15, -.27, .43], dtype=D)
    w, v = torch.linalg.eigh(spin_density(u))
    root = (v * w.sqrt()) @ v.mH
    filtered = root @ mixture @ root
    after = boost(messages, u)
    close(after.sum(0), boost(messages.sum(0), u))
    close(boost(after, -u), messages)
    close(spin_density(project(after.sum(0))), filtered / filtered.trace())
    prob = (root @ rho @ root).diagonal(dim1=-2, dim2=-1).sum(-1).real * messages[:, 0]
    close(after[:, 0] / after[:, 0].sum(), prob / prob.sum())


def test_clifford_trace_distance_and_invalid_generators():
    x, y, z = pauli()
    eye = torch.eye(2, dtype=C)
    g = torch.stack([torch.kron(x, x), torch.kron(x, y), torch.kron(x, z),
                     torch.kron(y, eye), torch.kron(z, eye)])
    r = torch.tensor([[.1, .2, -.3, .4, -.55], [.3, .1, .1, .1, .1]], dtype=D)
    a, b = spin_density(r, g)
    close(torch.linalg.eigvalsh(a - b).abs().sum() / 2, (r[0] - r[1]).norm() / 2)
    assert torch.linalg.eigvalsh(a).min() > 0
    g[1] = g[0]
    with pytest.raises(ValueError, match="Clifford"):
        spin_density(r, g)


def test_coherence_nonorthogonal_and_logical_ghz():
    basis = torch.eye(2, dtype=C)
    psi = torch.tensor([[1.], [1j]], dtype=C)
    v = basis.clone()
    v[0, 1] = .2
    close(coherent_density(v, torch.linalg.solve(v, psi)), psi @ psi.mH / 2)
    close(coherent_density(basis, basis), basis / 2)
    ghz = TensorTrain.product([basis[0]] * 12).add(TensorTrain.product([basis[1]] * 12, 1j))
    r = logical_bloch(ghz, ("X" * 12, "Y" + "X" * 11, "Z" + "I" * 11))
    close(r, torch.tensor([0., 1., 0.], dtype=D))
    close(spin_density(r), psi @ psi.mH / 2)
    with pytest.raises(ValueError, match="anticommute"):
        logical_bloch(ghz, ("X" * 12, "Z" * 12))
    with pytest.raises(ValueError):
        coherent_density(basis, basis * 0)


def test_face_marginal_and_positive_transport():
    # Restriction from two qubits to the first by a partial trace.
    eye = torch.eye(2, dtype=C)
    k = torch.stack([torch.kron(eye, row[None]) for row in eye])
    bell = coherent_density(torch.eye(4, dtype=C), torch.tensor([[1.], [0.], [0.], [1.]]))
    close(kraus_transport(7 * bell, k), 3.5 * eye)
    close(face_distance(7 * bell, eye, k), torch.tensor(0., dtype=D))
    close(face_distance(bell, eye[0, :, None] @ eye[:1], k), torch.tensor(.5, dtype=D))
    with pytest.raises(ValueError):
        face_distance(bell, eye, k * 0)
    # Partial trace hides this negative parent eigenvalue.
    bad = torch.diag(torch.tensor([2., -1., .5, .5], dtype=D))
    with pytest.raises(ValueError, match="positive state"):
        face_distance(bad, eye, k)


def test_fit_chart_and_refine():
    r = torch.tensor([[-.6, 0.], [.2, 0.]], dtype=D)
    q = torch.tensor([.15, .4], dtype=D)
    a = fit_chart(r, q)
    assert a.trace_distance == pytest.approx(.2, abs=1e-10)
    assert a.dual_gap < 1e-10
    close(project(gyro_sum(r, a.weights)), a.point)
    b = fit_chart(torch.cat([r, q[None]]), q)
    assert b.trace_distance < 1e-7
    assert fit_chart(r, torch.tensor([1., 0.], dtype=D)).trace_distance == pytest.approx(.4)


def test_hyperspherical_field_partition_and_forces():
    plan = MessagePlan.build(AdaptiveComplex.build(4, [(0, 1, 2), (1, 2, 3), (0, 1, 2, 3)]))
    pos = torch.tensor([[0., 0., 0.], [1., .1, .2], [.4, .9, -.1], [1.4, 1., 0.]],
                       dtype=D, requires_grad=True)
    masses = torch.tensor([1., 12., 16., 1.], dtype=D)
    r, m = chart()
    vertices = r[None] * torch.linspace(.5, 1., 4, dtype=D)[:, None, None]
    priors = torch.tensor([1., 3., .2, .8], dtype=D)

    def field(p, coeff):
        return gyro_field(plan, p, masses, vertices, coeff, kmax=4, r_on=.5, r_off=2.,
                          site_weights=priors)

    fixed = torch.zeros((3, 4), dtype=D)
    fixed[:, 1] = m.log()
    messages = field(pos, fixed)
    close(messages.sum(0), gyro_sum(vertices, priors[:, None] * m).sum(0))
    assert all(messages[i].norm() == 0 for i in range(len(plan.cells)) if i not in plan.active)
    coeff = torch.tensor([[.2, 0., .1, .03], [0., .1, .3, .2], [-.1, .1, -.1, 0.]],
                         dtype=D, requires_grad=True)

    def energy(p):
        rho = spin_density(project(field(p, coeff).sum(0)))
        return (rho @ (pauli()[2] + .3 * pauli()[0])).trace().real

    force = -torch.autograd.grad(energy(pos), pos, create_graph=True)[0]
    shift = torch.zeros_like(pos)
    shift[1, 0] = 1e-5
    fd = -(energy(pos + shift) - energy(pos - shift)) / 2e-5
    assert abs(fd) > 1e-6
    torch.testing.assert_close(force[1, 0], fd, atol=1e-9, rtol=1e-6)
    close(force.sum(0), torch.zeros(3, dtype=D))
    close(energy(pos), energy(pos[:, [2, 0, 1]] + 4))
    assert torch.isfinite(torch.autograd.grad(force.square().sum(), coeff)[0]).all()


def test_domain_and_gradients():
    r, m = chart()
    assert torch.autograd.gradcheck(lambda x, w: project(gyro_sum(x, w)),
                                    (r.requires_grad_(), m.requires_grad_()))
    close(project(gyro_sum(r, m * 1e200)), project(gyro_sum(r, m)))
    close(project(lorentz_lift(torch.tensor([1 - 1e-10], dtype=D))),
          torch.tensor([1 - 1e-10], dtype=D))
    for bad in [m * 0, -m, m * math.inf, m * math.nan, m[:2]]:
        with pytest.raises(ValueError):
            project(gyro_sum(r, bad))
    for bad in [1., 1.01, math.inf, math.nan]:
        with pytest.raises(ValueError):
            lorentz_lift(torch.tensor([bad], dtype=D))
    with pytest.raises(ValueError):
        project(torch.tensor([1., 2.], dtype=D))


def test_chart_discovery_prunes_redundancy_and_enforces_budget():
    pool = torch.tensor([[0., 0.], [-.5, 0.], [.5, 0.], [0., .5], [.1, .1]], dtype=D)
    with pytest.raises(RuntimeError, match="budget"):
        refine_chart(pool, (0, 1), tolerance=1e-6, max_vertices=2)
    retained = refine_chart(pool, (0, 1), tolerance=1e-6, max_vertices=4)
    assert set(retained) == {1, 2, 3}
    chart = pool[list(retained)]
    assert max(fit_chart(chart, point).trace_distance for point in pool) < 1e-6


def test_closed_cells_do_not_overflow_or_contribute():
    plan = MessagePlan.build(AdaptiveComplex.build(2, [(0, 1)]))
    positions = torch.tensor([[0., 0., 0.], [1e4, 0., 0.]], dtype=D)
    vertices, m = chart()
    coeff = torch.stack([torch.ones_like(m), m.log()], dim=1)
    out = gyro_field(plan, positions, torch.ones(2, dtype=D), vertices,
                     coeff, kmax=0, r_on=.5, r_off=1.)
    close(out[-1], torch.zeros(4, dtype=D))
    close(out.sum(0), 2 * gyro_sum(vertices, m))
