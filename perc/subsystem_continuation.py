"""Dense reference routines for small, ordered tensor products."""
from itertools import combinations
from math import prod

import numpy as np

from .state_continuation import chord_weight, continue_state, lift, project


def purification(references, factor):
    """Contract (physical, reference[, ancilla]) with (reference, rank).

    Mixed references must share an aligned ancillary basis. Concatenating
    factor columns mixes independent components. Rows interfere coherently.
    """
    v, f = np.asarray(references), np.asarray(factor)
    if v.ndim not in (2, 3) or f.ndim != 2 or v.shape[1] != len(f):
        raise ValueError("Incompatible references and PSD factor")
    x = np.tensordot(v, f, axes=(1, 0)).reshape(len(v), -1)
    norm = np.linalg.norm(x)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid purification norm")
    return x / norm


def _axes(dims, keep):
    if (not dims or any(not isinstance(d, (int, np.integer)) or d < 1 for d in dims)
            or len(set(keep)) != len(keep) or not set(keep) <= set(range(len(dims)))):
        raise ValueError("Invalid tensor dimensions or subsystem indices")
    return tuple(i for i in range(len(dims)) if i not in keep)


def marginal(x, dims, keep):
    """Trace out complementary sites and ancilla, preserving requested order."""
    dims, keep = tuple(dims), tuple(keep)
    rest = _axes(dims, keep)
    x = np.asarray(x)
    if x.ndim != 2 or len(x) != prod(dims) or not np.isclose(np.linalg.norm(x), 1,
                                                               rtol=1e-10, atol=1e-12):
        raise ValueError("Expected normalized global purification")
    a = x.reshape(*dims, -1).transpose(keep + rest + (len(dims),))
    a = a.reshape(prod(dims[i] for i in keep), -1)
    return a @ a.conj().T


def audit(x, dims, cells):
    """Return maximum trace distances to witness and across pairwise overlaps."""
    witness = overlap = 0.
    def distance(a, b):
        return np.linalg.norm(a-b, ord='nuc') / 2

    for sites, rho in cells.items():
        target = marginal(x, dims, sites)
        if (rho.shape != target.shape or not np.isfinite(rho).all()
                or not np.allclose(rho, rho.conj().T, rtol=0, atol=1e-10)
                or abs(np.trace(rho)-1) > 1e-10 or np.linalg.eigvalsh(rho)[0] < -1e-10):
            raise ValueError("Invalid cell density")
        witness = max(witness, distance(target, rho))

    def reduce_cell(sites, common):
        shape = tuple(dims[i] for i in sites)
        order = tuple(sites.index(i) for i in common)
        axes = order + _axes(shape, order)
        n = prod(dims[i] for i in common)
        m = prod(shape) // n
        a = cells[sites].reshape(shape*2)
        a = a.transpose(axes + tuple(i+len(shape) for i in axes))
        return a.reshape(n, m, n, m).trace(axis1=1, axis2=3)

    for a, b in combinations(cells, 2):
        common = sorted(set(a) & set(b))
        if common:
            overlap = max(overlap, distance(reduce_cell(a, common), reduce_cell(b, common)))
    return witness, overlap


def spin_path(t):
    """Three interacting spins with rotating local field, in model units."""
    i = np.eye(2)
    x, y, z = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1,-1])
    def op(a, b, c):
        return np.kron(np.kron(a, b), c)
    return (sum(op(p,p,i) + .65*op(i,p,p) for p in (x,y,z))
            + t*op(z,i,i) + .45*op(x,i,i) + .3*op(i,i,y) - .2*op(i,z,i))


def mixed_benchmark():
    """Compare identical endpoint dictionaries on 39 unseen geometries."""
    dims = (2,)*3
    def local(v):
        rho = marginal(v[:, None], dims, (0,))
        return np.array([2*rho[1,0].real, 2*rho[1,0].imag, 2*rho[0,0].real-1])
    hs = [spin_path(t) for t in np.linspace(-1, 1, 41)]
    states = [np.linalg.eigh(h)[1][:, 0] for h in hs]
    refs = np.column_stack([states[0], states[-1]])
    a, b = map(local, refs.T)
    errors = []
    for j, h in enumerate(hs[1:-1], 1):
        t = j / 40
        p = chord_weight(a, b, t, True)
        predictions = [(1-t)*a+t*b, project(lift(a, 1-t)+lift(b, t)),
                       (1-p)*a+p*b, local(continue_state(refs, h.dot)[1])]
        errors.append(np.linalg.norm(predictions-local(states[j]), axis=1)/2)
    return dict(zip(('linear','gyro','geodesic','ritz'), np.mean(errors, axis=0)))


if __name__ == '__main__':
    print(mixed_benchmark())
