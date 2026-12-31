import numpy as np
import pytest
from perc.quantum.intrinsic_spectrum import DenseSectorTree, ModeTree, Sector, modes, sector_modes


def test_reference_and_high_frequency():
    h = np.array([[1, 1j], [-1j, 1]])
    z = np.zeros_like(h)
    x = np.array([[1j], [1]])
    w, e, m = sector_modes(h, x, z, z, z, 1e-8)
    np.testing.assert_allclose(w.conj().T @ h @ w, np.diag(e), atol=1e-12)
    np.testing.assert_allclose(m.project(x), x)
    np.testing.assert_allclose(m.frequencies, [.5])


def test_units_and_domain():
    d = np.array([[1., 2.]])
    x = np.eye(2)
    a = modes(x, [d]*4, .01)
    b = modes(x, [d, 10*d, d, d], .01)
    np.testing.assert_allclose(sorted(a.frequencies), sorted(b.frequencies), atol=1e-8)
    with pytest.raises(ValueError):
        modes(x, [np.eye(3)]*4, .1)


def test_incremental_tree():
    calls = []
    blocks = {(i,j): np.diag([1., .01]) for i in range(2) for j in range(2)}

    def build(path, children):
        calls.append(path)
        x = np.vstack([c.coefficients for c in children]) if children else blocks[path]
        return modes(x, [np.zeros((1, len(x)))]*4, .02)

    tree = ModeTree(2, build)
    for changed in ([], [(1,0)]):
        calls.clear()
        if changed:
            blocks[1,0] *= 3
        root, error = tree.update(changed)
        assert len(calls) == (3 if changed else 7)
        residual = np.vstack(list(blocks.values())) - tree.expand(root.coefficients)
        np.testing.assert_allclose(np.linalg.norm(residual), error, atol=1e-12)
        assert root.basis.shape[1] == (2 if changed else 1)


def test_independent_channels_and_empty_parent():
    for n in (0, 8):
        result = modes(np.eye(n), [np.eye(n)]*4, .1)
        assert result.basis.shape == (n, n)


def test_dense_sector_updates():
    calls = []
    maps = [np.eye(2) for _ in range(3)]

    def supply(path, children):
        calls.append(path)
        if children:
            n = sum(c.basis.shape[1] for c in children)
            return Sector(np.eye(n), *([np.eye(n)] * 3))
        return Sector(np.diag([0., 2.]), *(maps if path == (0,) else [np.eye(2)] * 3), action=np.eye(2))

    tree = DenseSectorTree(1, supply, 1e-9)
    root, error = tree.update()
    assert error < 1e-10
    np.testing.assert_allclose(tree.expand(root.coefficients), np.vstack([np.eye(2)]*2),
                               atol=1e-12)
    calls.clear()
    assert tree.update()[0] is root
    assert not calls
    saved = tree.references[(1,)]
    maps[2] = np.array([[1., 1.]])
    tree.update([(0,)])
    assert calls == [(0,), ()]
    assert tree.references[(1,)] is saved
    calls.clear()
    tree.update([()])
    assert calls == [()]
    with pytest.raises(ValueError):
        tree.update([(2,)])
    empty = DenseSectorTree(1, supply, 3.)
    root, error = empty.update()
    assert root.basis.shape == (0, 0)
    assert error == pytest.approx(2.)
