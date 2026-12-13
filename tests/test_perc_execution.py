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
