import pytest
import torch
from tope.quantum.perc import vibronic as v
from tope.quantum.perc.vibration_response import VibrationResponse, KINETIC


@pytest.fixture(autouse=True)
def precision():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


@pytest.mark.parametrize("quantum", [False, True])
def test_geometry(quantum):
    m = torch.diag(torch.tensor([1.0, 2.0]))
    k = torch.tensor([[2.0, 0.1], [0.1, 1.0]])
    a = torch.tensor([[1.0, 0.6], [0.0, 1.2]])
    u = v.covariance(k, m, 0.2, quantum=quantum)
    transformed = v.covariance(a.T @ k @ a, a.T @ m @ a, 0.2, quantum=quantum)
    torch.testing.assert_close(a @ transformed @ a.T, u)
    if quantum:
        model = VibrationResponse(k, m.diag(), [1.0], [[0.0, 0.0]])
        w, b = model.modes()
        torch.testing.assert_close(u, (b * (KINETIC / w / torch.tanh(w / 0.4))) @ b.T)
    else:
        torch.testing.assert_close(k @ u, 0.2 * torch.eye(2))


def test_strain():
    b = v.strain(torch.tensor([[0.0, 0.0], [1.0, 0.0]]), torch.tensor([[0, 1]]))
    torch.testing.assert_close(b @ torch.ones(4), torch.zeros(1))
    u = v.covariance(b.T @ b, torch.eye(4), 1.0, chart=b.T)
    torch.testing.assert_close(b @ u @ b.T, torch.ones(1, 1))


def test_green():
    k = torch.eye(9) * 2
    k += torch.ones(9, 9) * 0.1
    apply = v.shifted_green(k, 0.2, leaf=2)
    torch.testing.assert_close(
        apply(torch.eye(9)), torch.linalg.inv(k + 0.2 * torch.eye(9))
    )


def test_moments():
    assert v.gaussian(torch.tensor([[2.0]]), {4: torch.ones(1, 1, 1, 1) * 24}) == 12
    assert v.cumulant(torch.tensor([[-1.0], [1.0]]), [0] * 4) == -2


def test_algebra():
    g = torch.tensor([[[0.0, 1.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]]])
    b = v.lie_basis(g)
    assert len(b) == 3

    def product(w):
        x = torch.eye(2)
        for i in w:
            x = x @ b[i]
        return x

    word = (2, 1, 0, 1)
    torch.testing.assert_close(
        product(word), sum(c * product(w) for w, c in v.normal_order(word, b).items())
    )


def test_implicit():
    b, x = v.implicit_response(
        torch.diag(torch.tensor([0.0, 2.0])), torch.ones(2), 0.01
    )
    assert b.shape == (2, 1)
    torch.testing.assert_close(x, torch.tensor([0.0, 0.5]))


def test_adaptation():
    model = VibrationResponse(
        torch.eye(2), torch.ones(2), [1.0, 2.0], [[0.1, 0.0], [0.0, 0.01]]
    )

    def run(**kw):
        return v.adaptive_step(
            model,
            0.2,
            torch.tensor([[1.0], [0.0]]),
            physical=1.0,
            generators=torch.eye(2)[None],
            weights={"rank": 0.2},
            limits={"vibrational": 1e-7},
            tail=0.01,
            **kw
        )

    a = run()
    assert a["rank"] == 1 and a["objective"] == pytest.approx(1.2)
    assert run(previous=a["basis"], link=torch.eye(2).flip(0))["rank"] == 2
    assert run(quantum=True)["residuals"]["vibrational"] == 0
    with pytest.raises(ValueError, match="budget"):
        run(trial=torch.eye(2))
    with pytest.raises(ValueError, match="budget"):
        run(quantum=True, trial=torch.eye(2))


def test_forces():
    r = torch.tensor(2.0, requires_grad=True)

    def energy(x):
        return v.covariance(x.reshape(1, 1), torch.eye(1), 0.5).sum()

    fd = (energy(r - 0.00001) - energy(r + 0.00001)) / 0.00002
    v.force_check(energy(r), r, fd, 1e-8)
    with pytest.raises(ValueError):
        v.force_check(energy(r), r, -fd, 1e-8)


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_batch(device):
    if (device == "mps" and not torch.backends.mps.is_available()) or (
        device == "cuda" and not torch.cuda.is_available()
    ):
        pytest.skip(device)
    g = torch.arange(24, dtype=torch.float32, device=device).reshape(2, 3, 4)
    torch.testing.assert_close(
        v.influence(g, torch.eye(4, dtype=g.dtype, device=device)),
        torch.stack([a @ a.T for a in g]),
    )


def test_projector_gradient():
    model = VibrationResponse(
        torch.eye(2), [1.0, 1.0], [1.0, 2.0], [[0.1, 0.0], [0.0, 0.01]]
    )

    def project(x):
        return v.adaptive_step(
            model,
            0.2,
            x,
            physical=x.sum(),
            generators=torch.eye(2)[None],
            weights={},
            limits={},
            tail=0.1,
        )["projector"]

    assert torch.autograd.gradcheck(
        project, (torch.tensor([[1.0], [0.3]], requires_grad=True),)
    )
