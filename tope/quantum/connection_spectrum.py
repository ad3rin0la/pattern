"""Discrete PERC connection geometry. All solver coordinates are mass whitened."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

from .intrinsic_spectrum import Modes, ModeTree


def generator_metric(state, actions, rtol=1e-10):
    """Return FS covariance and real quotient frame for columns G_a|psi>."""
    p = np.asarray(state, complex)
    a = np.asarray(actions, complex)
    norm = np.linalg.norm(p)
    if (p.ndim != 1 or a.ndim != 2 or len(a) != len(p) or not norm
            or not np.isfinite(norm) or not np.isfinite(a).all() or not 0 <= rtol < 1):
        raise ValueError("Invalid generator samples")
    p = p / norm
    t = (a - np.outer(p, p.conj() @ a)) / norm
    g = (t.conj().T @ t).real
    e, v = np.linalg.eigh(g)
    keep = e > max(rtol * e.max(initial=0), np.finfo(float).eps**2 * np.linalg.norm(a/norm)**2 * 100)
    return g, v[:, keep] / np.sqrt(e[keep])


def _unitary(u, d):
    u = np.asarray(u, complex)
    if u.shape != (d, d) or not np.allclose(u.conj().T @ u, np.eye(d), atol=1e-10, rtol=1e-10):
        raise ValueError("Invalid transport")
    return u


def connection(masses, width, patches):
    """L=M^-1/2 D* G^+ D M^-1/2. Each patch supplies an anchor, links
    (neighbor, neighbor-to-anchor unitary), quotient frame and positive grades.
    Grade k scales a directional difference by 1/k before metric contraction.
    Supply each stencil once. Masses are positive vertex quadrature weights.
    """
    m = np.asarray(masses, float)
    if m.ndim != 1 or not len(m) or not np.isfinite(m).all() or min(m) <= 0 or width < 1:
        raise ValueError("Invalid mass or fiber width")
    scale = np.sqrt(m[:, None])
    blocks = []
    for i, links, frame, grades in patches:
        links = [(j, _unitary(u, width)) for j, u in links]
        f = np.asarray(frame, float)
        k = np.asarray(grades, float)
        if (not 0 <= i < len(m) or any(not 0 <= j < len(m) for j, _ in links)
                or f.ndim != 2 or len(f) != len(links) or k.shape != (len(links),)
                or not np.isfinite(f).all() or not np.isfinite(k).all()
                or np.any(k < 1) or np.any(k != np.floor(k))):
            raise ValueError("Invalid graded stencil")
        if links:
            blocks.append((i, links, f / k[:, None]))

    def apply(x):
        z = x.reshape(-1, width) / scale
        y = np.zeros_like(z, dtype=complex)
        for i, links, f in blocks:
            delta = np.stack([z[i] - u @ z[j] for j, u in links])
            flux = m[i] * (f @ (f.T @ delta))
            y[i] += flux.sum(axis=0)
            for (j, u), b in zip(links, flux):
                y[j] -= u.conj().T @ b
        return (y / scale).ravel()

    n = len(m) * width
    return LinearOperator((n, n), matvec=apply, rmatvec=apply, dtype=complex)


def low_modes(op, count):
    """Explicit full spectrum only when requested. ARPACK needs two spare rows."""
    n = op.shape[0]
    if n == count == 0:
        return np.empty(0), np.empty((0, 0), complex)
    if count == n and n:
        return np.linalg.eigh(op @ np.eye(n))
    if not 0 < count < n - 1:
        raise ValueError("Use full spectrum or leave at least two spare rows")
    e, v = eigsh(op, k=count, which="SA")
    # Complex ARPACK may return nonorthogonal vectors at repeated eigenvalues.
    q = np.linalg.qr(v)[0]
    e, u = np.linalg.eigh(q.conj().T @ (op @ q))
    return e, q @ u


def projector_jvp(e, v, rank, delta, gap=1e-9):
    """Derivative of the lowest cluster in whitened coordinates, full local EVD."""
    if (v.shape != (len(e), len(e)) or not 0 < rank < len(e)
            or np.any(np.diff(e) < 0) or e[rank] - e[rank-1] <= max(0, gap)):
        raise ValueError("Require a complete spectrum and isolated cluster")
    a, b = v[:, :rank], v[:, rank:]
    cross = (b.conj().T @ (delta @ a)) / (e[None, :rank] - e[rank:, None])
    y = b @ cross @ a.conj().T
    return y + y.conj().T


def certificate(op, basis, probes):
    """Audit any retained subspace against independent whitened columns."""
    h = basis.conj().T
    y = op @ basis if basis.shape[1] else basis
    return dict(rank=basis.shape[1], dimension=len(basis),
                orthogonality=np.linalg.norm(h @ basis - np.eye(len(h))),
                leakage=np.linalg.norm(y - basis @ (h @ y)),
                held_out=np.linalg.norm(probes - basis @ (h @ probes)))


@dataclass
class Patch:
    operator: LinearOperator
    count: int
    action: np.ndarray | None = None
    transport: np.ndarray | None = None


class ConnectionTree(ModeTree):
    """Supply Patch(path, children) through a callback. Transport maps previous
    whitened coordinates into the new frame. Omit it to reset a changed node.
    """
    def __init__(self, depth, supply, epsilon):
        if not np.isfinite(epsilon) or epsilon < 0:
            raise ValueError("Invalid tolerance")
        self.references = {}
        self.measures = {}

        def solve(path, children):
            patch = supply(path, children)
            op = patch.operator
            x = np.vstack([c.coefficients for c in children]) if children else np.asarray(patch.action)
            if x.ndim != 2 or len(x) != op.shape[0] or not np.isfinite(x).all():
                raise ValueError("Expected finite aligned action columns")
            q = np.empty((len(x), 0), complex)
            if patch.transport is not None and path in self.references:
                old = self.references[path]
                if len(old) != len(x):
                    raise ValueError("Reset transport after a dimension change")
                inherited = _unitary(patch.transport, len(x)) @ old
                u, s, _ = np.linalg.svd(inherited.conj().T @ x, full_matrices=False)
                q = inherited @ u[:, s > epsilon]
            residual = x - q @ (q.conj().T @ x)
            if np.linalg.norm(residual) <= epsilon:
                e, v = np.empty(0), np.empty((len(x), 0), complex)
            else:
                e, v = low_modes(op, patch.count)
            power = np.sum(abs(v.conj().T @ residual)**2, axis=1)
            self.measures[path] = e, power
            for j in np.argsort(-power):
                if np.linalg.norm(residual) <= epsilon:
                    break
                b = v[:, j]
                for _ in range(2):
                    b = b - q @ (q.conj().T @ b)
                if np.linalg.norm(b) > 1e-12:
                    q = np.column_stack((q, b / np.linalg.norm(b)))
                    residual = x - q @ (q.conj().T @ x)
            # Diagonalize within the joint reference + correction space.
            if q.shape[1]:
                values, rot = np.linalg.eigh(q.conj().T @ (op @ q))
                q = q @ rot
            else:
                values = np.empty(0)
            self.references[path] = q.copy()
            c = q.conj().T @ x
            return Modes(q, c, np.sqrt(values.clip(min=0)), np.linalg.norm(x - q @ c))

        super().__init__(depth, solve)
