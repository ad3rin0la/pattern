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
