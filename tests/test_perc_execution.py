from types import SimpleNamespace

import pytest
import torch

from tope.quantum.perc.execution import Execution, available_devices
from tope.quantum.perc.compression.cholesky import ERIFactors
from tope.quantum.perc.compression.complementary import WordEnvironment


@pytest.fixture(params=["cpu", "mps", "cuda"])
def backend(request):
    if request.param not in available_devices():
        pytest.skip(f"{request.param} unavailable")
    return Execution(request.param)


def check(backend, actual, expected):
    assert actual.device.type == backend.device.type
    assert actual.dtype == backend.dtype
    tol = 3e-5 if backend.device.type == "mps" else 1e-11
    torch.testing.assert_close(actual.cpu().double(), expected, atol=tol, rtol=tol)


def test_jk_gradient_and_spectrum(backend):
    rng = torch.Generator().manual_seed(31)
    eri = ERIFactors(4, torch.randn(10, 5, generator=rng, dtype=torch.double))
    p = torch.randn(4, 4, generator=rng, dtype=torch.double)
    p = (p + p.T) / 2
    ref = p.requires_grad_()
    j, k = eri.jk(ref)
    x = backend.tensor(p.detach()).requires_grad_()
    a, b = backend.factors(eri).jk(x, batch=2)
    check(backend, a, j)
    check(backend, b, k)
    energy = ((a - b / 2) * x).sum()
    baseline = ((j - k / 2) * ref).sum()
    check(backend, energy, baseline)
    check(backend, torch.autograd.grad(energy, x)[0], torch.autograd.grad(baseline, ref)[0])
    values, vectors = backend.eigh(a - b / 2)
    backend.synchronize()
    check(backend, values, torch.linalg.eigvalsh(j - k / 2))
    check(backend, (a - b / 2) @ vectors, (vectors * values).cpu().double())


def test_reduced(backend):
    rng = torch.Generator().manual_seed(15)
    blocks = {(i, 0, i % 2): torch.randn(3, 2, i // 4 + 1, 2,
              generator=rng, dtype=torch.double) for i in range(8)}
    word = WordEnvironment.__new__(WordEnvironment)
    word.node = None
    word.env = SimpleNamespace(upward=lambda node: blocks)
    word.rank = 1
    word.coeff = torch.tensor([1., -2., .5], dtype=torch.double)
    expected = word.reduced()
    actual = word.reduced(execution=backend)
    assert actual.keys() == expected.keys()
    for key in expected:
        check(backend, actual[key], expected[key])


def test_device_policy(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert Execution("auto").device.type == "cpu"
    for name in ("cuda", "mps"):
        with pytest.raises(RuntimeError):
            Execution(name)
    with pytest.raises(ValueError):
        Execution().tensor(torch.tensor([1j]))


def test_direct_metric(backend):
    from tope.quantum.perc.integrals import molecular_integrals

    atoms = [1, 1, 1, 1]
    coords = [[0., 0., i*1.6] for i in range(4)]
    expected = molecular_integrals(atoms, coords).eri
    opts = dict(execution=backend, eri_format="cholesky", update_block=3,
                cholesky_tolerance=2e-6 if backend.dtype == torch.float32 else 1e-12)
    factors = molecular_integrals(atoms, coords, **opts).eri
    assert factors.converged and factors.rank == len(set(factors.pivots))
    check(backend, factors.dense(), expected)
    with pytest.raises(RuntimeError, match="rank cap"):
        molecular_integrals(atoms, coords, max_rank=1, **opts)


def test_cached_sweeps(backend):
    from tope.quantum.perc.mps_solver import ProductTerm, two_site_dmrg

    x = torch.tensor([[0., 1.], [1., 0.]], dtype=torch.double)
    z = torch.diag(x.new_tensor([1., -1.]))
    eye = torch.eye(2, dtype=torch.double)
    terms = [ProductTerm(-.7, tuple(x if j == i else eye for j in range(5)))
             for i in range(5)]
    terms += [ProductTerm(-1., tuple(z if j in (i, i+1) else eye for j in range(5)))
              for i in range(4)]
    ref = two_site_dmrg(terms, [0]*5, sweeps=3)[0]
    value, states, _ = two_site_dmrg(terms, [0]*5, sweeps=3, execution=backend)
    assert all(t.device.type == backend.device.type for t in states)
    check(backend, value, ref)


def test_h2_energy_force(backend):
    from benchmarks.perc_gpu import measure

    ref, row = measure(None), measure(backend)
    single = backend.dtype == torch.float32
    assert abs(row["energy_Ha"] - ref["energy_Ha"]) < (1e-5 if single else 1e-10)
    key = "force_z_atom2_Ha_bohr"
    assert abs(row[key] - ref[key]) < (5e-4 if single else 1e-9)


@pytest.mark.parametrize("mpo", [False, True])
def test_resident_tree(backend, mpo):
    from tope.quantum.perc.compression.spin_tree import balanced, spin_site
    from tope.quantum.perc.compression.su2_dmrg import SU2TreeDMRG, _MPO
    from tope.quantum.perc.compression.reduced_benchmark_helpers import spin_pair, dense

    terms = sum((spin_pair(4, i, i+1) for i in range(3)), [])
    target = torch.linalg.eigvalsh(dense(terms))[0]
    op = terms
    if mpo:
        w = [torch.stack(s) for s in zip(*(t.operators for t in terms))]
        c = torch.tensor([t.coefficient for t in terms], dtype=torch.double)
        eye = torch.eye(len(c), dtype=torch.double)
        op = _MPO(((c[:, None, None]*w[0])[None], *(
            eye[:, :, None, None]*a[:, None] for a in w[1:-1]), w[-1][:, None]))
    model = SU2TreeDMRG([spin_site()]*4, balanced(range(4)), (0,0,0), batch=4)
    energy = model.sweep(op, 4, execution=backend)
    tol = 2e-5 if backend.dtype == torch.float32 else 1e-10
    assert abs(energy - target) < tol
    assert abs(model.expectation(terms) - target) < tol


def test_cartesian_device(backend):
    from tope.quantum.perc.device_gaussian import device_integrals
    from tope.quantum.perc.integrals import Shell, molecular_integrals

    xyz = torch.tensor([[0., .2, -.1], [.35, -.1, 1.5]], dtype=torch.double)
    shells = [Shell(0, 0, (1.,), (1.,)), Shell(1, 1, (.8,), (1.,)),
              Shell(0, 2, (.5,), (1.,))]
    ref = molecular_integrals([1, 1], xyz, shells=shells)
    mol = device_integrals([1, 1], backend.tensor(xyz), shells=shells)
    for field in ("overlap", "kinetic", "attraction", "eri"):
        check(backend, getattr(mol, field), getattr(ref, field))
    chol = molecular_integrals([1, 1], xyz, shells=shells, execution=backend,
                               eri_format="cholesky", cholesky_tolerance=(
                                   3e-6 if backend.dtype == torch.float32 else 1e-11))
    check(backend, chol.eri.dense(), ref.eri)


@pytest.mark.parametrize("polarized", [False, True])
def test_device_analytic(backend, polarized):
    from tope.quantum.perc.gradients import device_rhf_forces, rhf_analytic_forces
    from tope.quantum.perc.integrals import Shell, molecular_rhf

    xyz = torch.tensor([[0., 0., 0.], [.3, -.2, 1.4]], dtype=torch.double)
    shells = [Shell(i, 0, (1.,), (1.,)) for i in range(2)] + [
        Shell(1, 1, (.7,), (1.,))] if polarized else None
    res, f = device_rhf_forces([1, 1], xyz, backend, shells=shells)
    cpu, forces, _ = rhf_analytic_forces([1, 1], xyz, shells=shells,
                                         scf_options={"tolerance": 1e-10})
    check(backend, res.energy, cpu.energy)
    check(backend, f, forces)
    check(backend, f.sum(0), torch.zeros(3, dtype=torch.double))
    step = 1e-4
    energies = []
    for sign in (-1, 1):
        displaced = xyz.clone()
        displaced[1, 2] += sign*step
        energies.append(molecular_rhf([1, 1], displaced, shells=shells).energy)
    fd = (energies[0]-energies[1])/(2*step)
    assert abs(float(f[1, 2])-float(fd)) < (3e-5 if backend.dtype == torch.float32 else 1e-7)


def test_tree_force(backend):
    from benchmarks.perc_gpu import energy
    from tope.quantum.perc.gradients import device_tree_forces

    e, f = device_tree_forces([1, 1], [[0., 0., 0.], [0., 0., 1.4]], backend)
    step = 1e-4
    reference = (energy(1.4-step, None)-energy(1.4+step, None))/(2*step)
    assert abs(float(e)-energy(1.4, None)) < (1e-5 if backend.dtype == torch.float32 else 1e-10)
    assert abs(float(f[1, 2])-reference) < (3e-5 if backend.dtype == torch.float32 else 1e-7)
    check(backend, f.sum(0), torch.zeros(3, dtype=torch.double))


def test_h4_stationary_tree(backend):
    """Weak Schmidt channels previously lost ~9e-4 Ha on FP32 Metal."""
    from itertools import product
    from tope.quantum.perc.correlated import molecular_terms, ao_to_mo
    from tope.quantum.perc.integrals import molecular_integrals
    from tope.quantum.perc.gradients import device_tree_forces

    xyz = torch.tensor([[0., 0., i*1.5] for i in range(4)], dtype=torch.double)
    states = torch.tensor([s for s in product(range(2), repeat=8)
                           if sum(s[::2]) == sum(s[1::2]) == 2])

    def exact(displacement):
        coords = xyz.clone()
        coords[1, 2] += displacement
        mol = molecular_integrals([1]*4, coords)
        s, u = torch.linalg.eigh(mol.overlap)
        terms = molecular_terms(*ao_to_mo(mol.core, mol.eri, u*s.rsqrt()))
        # Independent 36-state spin projection, without SU(2) tree truncation.
        matrix = torch.ones(len(terms), len(states), len(states), dtype=torch.double)
        for bits, ops in zip(states.T, zip(*(term.operators for term in terms))):
            matrix *= torch.stack(ops)[:, bits[:, None], bits[None, :]]
        coeff = torch.tensor([term.coefficient for term in terms], dtype=torch.double)
        return torch.linalg.eigvalsh(torch.einsum("t,tij->ij", coeff, matrix))[0] + mol.constant

    e, f = device_tree_forces([1]*4, xyz, backend)
    check(backend, e, exact(0.))
    step = 1e-4
    reference = (exact(-step)-exact(step))/(2*step)
    assert abs(float(f[1, 2])-float(reference)) < (3e-5 if backend.dtype == torch.float32 else 1e-7)
    check(backend, f, -f.cpu().double().flip(0))
