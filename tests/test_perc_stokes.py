"""Local standalone tests (in Pattern, imports use the native module)."""
import numpy as np
import unittest
from scipy import sparse
from scipy.sparse.linalg import spsolve

try:
    from tope.quantum.perc.stokes import (
        SpaceTimeComplex, CochainTransfer, SharedChannels,
        conservative_flux, compressed_response, strip_green)
except ModuleNotFoundError as exc:
    if exc.name != "tope":
        raise
    from stokes import (SpaceTimeComplex, CochainTransfer, SharedChannels,
                        conservative_flux, compressed_response, strip_green)


def test_stokes_and_hierarchy():
    fine = SpaceTimeComplex(13, 17)
    d0, d1 = fine.differentials()
    assert (d1 @ d0).nnz == 0
    rng = np.random.default_rng(40)
    chain = rng.normal(size=fine.sizes[2])
    alpha = rng.normal(size=fine.sizes[1])
    assert np.allclose(chain @ (d1 @ alpha), (d1.T @ chain) @ alpha)
    transfer = CochainTransfer.build(fine, [0, 3, 4, 12], [0, 2, 7, 10, 16])
    assert max(transfer.defects().values()) < 1e-14
    # Independent coarse aggregation layers preserve the relation.
    second = CochainTransfer.build(transfer.coarse, [0, 3], [0, 2, 4])
    dc = second.coarse.differentials()
    assert np.allclose((second.P[2] @ transfer.P[2] @ d1).toarray(),
                       (dc[1] @ second.P[1] @ transfer.P[1]).toarray())
    # Total integrated source equals net external boundary flux.
    assert np.allclose(np.sum(d1 @ alpha), np.sum(dc[1] @
                      (second.P[1] @ transfer.P[1] @ alpha)))


def check_protected_and_source_conservation(complex_values):
    mesh = SpaceTimeComplex(7, 9)
    d0, d1 = mesh.differentials()
    rng = np.random.default_rng(19)
    potential = rng.normal(size=(mesh.sizes[0], 15))
    if complex_values:
        potential = potential+1j*rng.normal(size=potential.shape)
    protected = np.eye(15)[:, :2]
    channels = SharedChannels.fit([potential], protected, 0.8)
    assert channels.rank < 15
    assert channels.relative_tail <= 0.8+1e-14
    assert np.allclose(channels.basis.conj().T @ channels.basis,
                       np.eye(channels.rank))
    projected = channels.decode(channels.encode(potential))
    assert np.allclose(projected[:, :2], potential[:, :2])
    particular = rng.normal(size=(mesh.sizes[1], 15))
    j = conservative_flux(d0, potential, channels, particular)
    assert np.max(np.abs(d1 @ j-d1 @ particular)) < 1e-12


def check_screened_green_accuracy(degree):
    mesh = SpaceTimeComplex(8, 11)
    h = mesh.hodge(degree, shift=1)
    rng = np.random.default_rng(29)
    rhs = rng.normal(size=(h.size, 3))
    a = sparse.eye(h.size, format="csr")
    if h.prev is not None:
        a += h.prev@h.prev.T
    if h.next is not None:
        a += h.next.T@h.next
    exact = spsolve(a, rhs)
    result, cert = h.inverse(rhs, 1e-8)
    assert cert["operator_bound"] <= 1e-8
    assert np.linalg.norm(result-exact) <= cert["solution_error_bound"]+1e-12
    assert np.linalg.norm(result-exact) <= 1e-8*np.linalg.norm(rhs)


def test_compressed_response_certificate():
    mesh = SpaceTimeComplex(9, 13)
    h = mesh.hodge(2)
    rng = np.random.default_rng(2)
    rhs = rng.normal(size=(h.size, 24))*np.exp(-np.arange(24))
    channels = SharedChannels.fit([rhs], np.eye(24)[:, :1], 1e-4)
    approx, audit = compressed_response(h, rhs, channels, 1e-7)
    exact = spsolve(sparse.eye(h.size)+h.prev@h.prev.T, rhs)
    assert channels.rank < 24
    assert np.linalg.norm(approx-exact) <= audit["total_error_bound"]+1e-12


def check_strip_hierarchical_schur(nt):
    nx = 5
    mesh = SpaceTimeComplex(nx, nt)
    h = mesh.hodge(0, shift=0.7)
    rng = np.random.default_rng(3)
    rhs = rng.normal(size=(h.size, 4))
    rhs = rhs+1j*rng.normal(size=rhs.shape)
    u, depth = strip_green(nx, nt, 0.7, rhs)
    exact = spsolve(0.7*sparse.eye(h.size)+h.next.T@h.next, rhs)
    assert np.linalg.norm(u-exact) < 1e-10
    assert depth == int(np.ceil(np.log2(nt)))


def test_limits():
    with np.testing.assert_raises(ValueError):
        SpaceTimeComplex(5, 5).hodge(1, shift=0)
    # No truncation theorem for arbitrary equal-energy independent channels.
    b = SharedChannels.fit([np.eye(32)], np.zeros((32, 0)), 0.1)
    assert b.rank == 32


def test_adaptive_topology():
    try:
        from tope.quantum.perc.stokes import adaptive_transfer, ConservativeTensorComputer
    except ModuleNotFoundError as exc:
        if exc.name != "tope":
            raise
        from stokes import adaptive_transfer, ConservativeTensorComputer
    mesh = SpaceTimeComplex(65, 33)
    x = np.linspace(0, 1, mesh.nx)[:, None]
    t = np.linspace(0, 1, mesh.nt)[None, :]
    pulse = np.exp(-((x-0.45)/0.08)**2)*(0.2+t)
    field = np.stack([pulse, x+t], axis=-1).reshape(-1, 2)
    channels = SharedChannels.fit([field], np.eye(2), 0)
    engine = ConservativeTensorComputer(mesh, channels)
    transfer, error = engine.adapt(field, 0.025)
    assert error <= 0.025+1e-14
    assert transfer.coarse.nx < mesh.nx
    assert transfer.coarse.nt == 2
    assert max(transfer.defects().values()) < 1e-13
    assert np.max(np.abs(mesh.differentials()[1] @ engine.flux(field))) < 1e-13


def test_protected_and_source_conservation_false():
    check_protected_and_source_conservation(False)


def test_protected_and_source_conservation_true():
    check_protected_and_source_conservation(True)


def test_screened_green_accuracy_0():
    check_screened_green_accuracy(0)


def test_screened_green_accuracy_1():
    check_screened_green_accuracy(1)


def test_screened_green_accuracy_2():
    check_screened_green_accuracy(2)


def test_strip_hierarchical_schur_2():
    check_strip_hierarchical_schur(2)


def test_strip_hierarchical_schur_3():
    check_strip_hierarchical_schur(3)


def test_strip_hierarchical_schur_7():
    check_strip_hierarchical_schur(7)


def test_strip_hierarchical_schur_16():
    check_strip_hierarchical_schur(16)


def test_strip_hierarchical_schur_31():
    check_strip_hierarchical_schur(31)

def test_separator_rank_obstruction():
    # Off-diagonal temporal Green block rank is exactly spatial width.
    for width in (4, 8, 16):
        nt = 6
        mesh = SpaceTimeComplex(width, nt)
        a = mesh.hodge(0)
        right = np.arange(width*nt).reshape(width, nt)[:, nt//2:].ravel()
        left = np.arange(width*nt).reshape(width, nt)[:, :nt//2].ravel()
        rhs = np.eye(mesh.sizes[0])[:, right]
        response, _ = strip_green(width, nt, 1., rhs)
        assert np.linalg.matrix_rank(response[left], tol=1e-10) == width


if __name__ == "__main__":
    # The same tests are collected by pytest in an installed Pattern checkout.
    suite = unittest.TestSuite(unittest.FunctionTestCase(fn) for name, fn in
                               list(globals().items()) if name.startswith("test_"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
