import numpy as np
import pytest

from tope.quantum.perc.ab_initio import ActiveHamiltonian
from tope.quantum.perc.ab_initio.joint import hamiltonian

TOL = (1e-8,) * 3


def test_hydrogen_scan():
    from tope.quantum.perc.integrals import molecular_integrals

    def model(r):
        return ActiveHamiltonian.from_native(
            molecular_integrals([1, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, r]])
        )

    def dense(a):
        return hamiltonian(a.h, a.v, 2)[0].toarray() + a.constant * np.eye(6)

    for r in (1.4, 3.0, 5.0):
        step = 1e-4
        plus, minus = dense(model(r + step)), dense(model(r - step))
        derivative = (plus - minus) / (2 * step)
        derivative = (derivative + derivative.T.conj()) / 2
        pair = np.eye(6)[:, [0, 2]] + np.eye(6)[:, [5, 3]] * [1, -1]
        a = model(r)
        result = a.adaptive_reference(
            {
                "pair": (pair, range(4), 2),
                "full": (np.eye(6), range(4), 6),
            },
            [derivative],
            tolerances=TOL,
        )
        assert result.trial.rank <= 2
        independent = -(np.linalg.eigvalsh(plus)[0] - np.linalg.eigvalsh(minus)[0]) / (
            2 * step
        )
        assert abs(independent - result.forces[0]) < 1e-7
        print(
            r,
            result.trial.name,
            result.trial.rank,
            result.energies[0],
            result.forces[0],
            result.trial.errors,
        )


def test_multistate_gauge_and_gap():
    a = ActiveHamiltonian(np.diag([0.0, 0.0, 2.0]), np.zeros((3,) * 4), 1)
    candidates = {"doublet": (np.eye(3)[:, :2], range(3), 2)}
    D = [np.diag([1.0, 3.0, 0.0])]
    with pytest.raises(ValueError, match="expand"):
        a.adaptive_reference(candidates, D, tolerances=TOL)
    old = np.eye(3)[:, [1, 0]] * 1j
    out = a.adaptive_reference(candidates, D, roots=2, previous=old, tolerances=TOL)
    np.testing.assert_allclose(out.forces, [-2.0])
    np.testing.assert_allclose(old @ out.link, out.states, atol=1e-12)
    assert out.trial.costs[-1] < 1e-20


@pytest.mark.parametrize("index", range(3))
def test_independent_gates(index):
    a = ActiveHamiltonian(np.diag([0.0, 1.0]), np.zeros((2,) * 4), 1)
    trial = {"mixed": (np.ones((2, 1)), range(2), 1)}
    tol = [10.0] * 3
    assert a.adaptive_reference(trial, [a.h], tolerances=tol)
    tol[index] = 1e-9
    assert a.adaptive_reference(trial, [a.h], tolerances=tol) is None
    with pytest.raises(ValueError):
        a.adaptive_reference(trial, [a.h * np.nan], tolerances=tol)


def test_interacting_order_choice():
    v = np.zeros((4,) * 4)
    v[0, 1, 2, 3] = v[2, 3, 0, 1] = 1.0
    v -= v.swapaxes(0, 1).copy()
    v -= v.swapaxes(2, 3).copy()
    a = ActiveHamiltonian(np.zeros((4, 4)), v, 2)
    out = a.adaptive_reference(
        {
            "full": (np.eye(6), range(4), 6),
            "pair": (np.eye(6)[:, [0, 5]], [0, 2, 1, 3], 2),
        },
        [np.eye(6)],
        tolerances=TOL,
    )
    assert out.trial.name == "pair"
    assert out.energies[0] == pytest.approx(-1.0)
