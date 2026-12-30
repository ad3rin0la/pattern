import numpy as np
import pytest
from scipy.sparse.linalg import aslinearoperator
from tope.quantum.connection_spectrum import (
    generator_metric, connection, low_modes, projector_jvp, certificate,
    ConnectionTree, Patch,
)


def chain(n):
    return connection(np.ones(n), 1, [
        (i, [(i+1, [[1]])], [[1]], [1]) for i in range(n-1)])


def test_covariance_quotient():
    g, f = generator_metric([1, 0], [[1, 0, 0, 0], [0, 1, 2, 1j]])
    assert f.shape == (4, 2)
    np.testing.assert_allclose(f.T @ g @ f, np.eye(2), atol=1e-12)
    assert not g[0].any()


def test_metric_grade_and_gauge():
    u = np.array([[0, 1j], [1, 0]])
    a = connection([4, 1], 2, [(0, [(1, u)], [[2]], [2])])
    d = np.hstack([np.eye(2), -2*u])
    np.testing.assert_allclose(a @ np.eye(4), d.conj().T @ d)
    w = np.diag([1j, -1])
    b = connection([4, 1], 2, [(0, [(1, w @ u)], [[2]], [2])])
    t = np.diag([1j, -1, 1, 1])
    np.testing.assert_allclose(b @ t, t @ (a @ np.eye(4)))
    with pytest.raises(ValueError):
        connection([1, 1], 2, [(0, [(1, 2*u)], [[1]], [1])])


def test_matrix_free():
    a = chain(24)
    e, v = low_modes(a, 4)
    np.testing.assert_allclose(e, np.linalg.eigvalsh(a @ np.eye(24))[:4], atol=1e-10)
    assert certificate(a, v, np.ones((24, 1)))['leakage'] < 1e-9


def test_cluster_response():
    h = np.diag([0., 0., 3.])
    d = np.array([[1, 0, 1j], [0, 0, 2], [-1j, 2, 0]])
    def projector(t):
        v = np.linalg.eigh(h+t*d)[1][:, :2]
        return v @ v.conj().T
    j = projector_jvp(*np.linalg.eigh(h), 2, d)
    np.testing.assert_allclose(j, (projector(1e-5)-projector(-1e-5))/2e-5, atol=1e-8)
    with pytest.raises(ValueError):
        projector_jvp(*np.linalg.eigh(h), 1, d)


def test_reference_and_tree():
    x = np.array([[1.], [0.]])
    swap = np.eye(2)[::-1]
    def supply(path, children):
        return Patch(aslinearoperator(np.diag([0., 1.])), 2, x,
                     swap if path else None)
    tree = ConnectionTree(1, supply, 1e-9)
    root, err = tree.update()
    assert err < 1e-9
    assert tree.measures[(0,)][1][0] == 1
    x[:] = swap @ x
    root, err = tree.update([(0,), (1,)])
    assert not len(tree.measures[(0,)][0])
    np.testing.assert_allclose(tree.expand(root.coefficients), np.vstack([x, x]), atol=1e-9)


def test_missed_source():
    a = chain(8)
    x = np.array([1., -1.]*4)[:, None]
    tree = ConnectionTree(0, lambda *_: Patch(a, 1, x), 1e-8)
    root, err = tree.update()
    assert err > 2
    assert certificate(a, root.basis, np.eye(8))['held_out'] > 2


def test_many_body_action_and_independent_energy_residual():
    # Three orbital doublets with an explicit connected three-site term.
    z = np.diag([1., -1.])
    x = np.eye(2)[::-1]
    h = np.kron(z, np.kron(z, z)) + .2*np.kron(x, np.eye(4))
    psi = np.ones((8, 1))/np.sqrt(8)
    probes = np.hstack([psi, h @ psi])
    a = chain(8)
    tree = ConnectionTree(0, lambda *_: Patch(a, 8, probes), 1e-9)
    root, err = tree.update()
    assert err < 1e-9
    assert certificate(a, root.basis, h @ h @ psi)['held_out'] < 1e-9
