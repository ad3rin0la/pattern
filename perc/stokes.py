"""Conservative tensor cochains on oriented space-time interval products.

NumPy/SciPy reference backend; no dense Green matrices are constructed.
Fields have shape (cells, coefficient_channels). Shared coefficient bases
are independent of cochain degree; they are not orbital gauges.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy import sparse


def _maxabs(a):
    return float(np.max(np.abs(a.data), initial=0.0))


def interval(n):
    """Coboundary of an oriented path with n vertices."""
    if n < 2:
        raise ValueError("need at least two vertices")
    return sparse.diags([-np.ones(n-1), np.ones(n-1)], [0, 1],
                        shape=(n-1, n), format="csr")


@dataclass(frozen=True)
class SpaceTimeComplex:
    """Product of spatial/time paths, ordered (space, time).
    
    Degree 1 is dx edges followed by dt edges; degree 2 is dx wedge dt.
    """
    nx: int
    nt: int

    def __post_init__(self):
        if min(self.nx, self.nt) < 2:
            raise ValueError("need at least two vertices per axis")

    @property
    def sizes(self):
        return (self.nx*self.nt, (self.nx-1)*self.nt+self.nx*(self.nt-1),
                (self.nx-1)*(self.nt-1))

    def differentials(self):
        dx, dt = interval(self.nx), interval(self.nt)
        ix, it = sparse.eye(self.nx), sparse.eye(self.nt)
        d0 = sparse.vstack([sparse.kron(dx, it),
                            sparse.kron(ix, dt)], format="csr")
        d1 = sparse.hstack([-sparse.kron(sparse.eye(self.nx-1), dt),
                            sparse.kron(dx, sparse.eye(self.nt-1))], format="csr")
        return d0, d1

    def hodge(self, degree, shift=1.0):
        """Screened Euclidean Hodge Laplacian. shift must be positive."""
        if degree not in (0, 1, 2):
            raise ValueError("degree must be 0, 1 or 2")
        if not np.isfinite(shift) or shift <= 0:
            raise ValueError("positive finite screening required")
        ds = self.differentials()
        return ScreenedHodge(ds[degree-1] if degree else None,
                             ds[degree] if degree < 2 else None,
                             self.sizes[degree], shift)


def _path_transfer(n, knots):
    """Endpoint restriction, edge integration, linear Whitney prolongation."""
    knots = np.asarray(knots, dtype=int)
    if knots.ndim != 1 or len(knots) < 2 or knots[0] != 0 or knots[-1] != n-1:
        raise ValueError("knots must span the whole path")
    if np.any(np.diff(knots) <= 0):
        raise ValueError("knots must be strictly increasing")
    nc = len(knots)
    p0 = sparse.csr_matrix((np.ones(nc), (np.arange(nc), knots)),
                           shape=(nc, n))
    lengths = np.diff(knots)
    groups = np.repeat(np.arange(nc-1), lengths)
    p1 = sparse.csr_matrix((np.ones(n-1), (groups, np.arange(n-1))),
                           shape=(nc-1, n-1))
    i1 = sparse.diags(1.0/lengths[groups]) @ p1.T
    # Each fine vertex is a linear combination of two coarse vertices.
    j = np.minimum(np.searchsorted(knots, np.arange(n), side="right")-1, nc-2)
    t = (np.arange(n)-knots[j])/lengths[j]
    i0 = sparse.csr_matrix((np.r_[1-t, t],
                             (np.tile(np.arange(n), 2), np.r_[j, j+1])),
                            shape=(n, nc))
    return (p0, p1), (i0, i1.tocsr())


@dataclass(frozen=True)
class CochainTransfer:
    fine: SpaceTimeComplex
    coarse: SpaceTimeComplex
    P: tuple
    I: tuple

    @classmethod
    def build(cls, fine, x_knots, t_knots):
        px, ix = _path_transfer(fine.nx, x_knots)
        pt, it = _path_transfer(fine.nt, t_knots)

        def product(x, t):
            return (sparse.kron(x[0], t[0], format="csr"),
                    sparse.block_diag([sparse.kron(x[1], t[0]),
                                       sparse.kron(x[0], t[1])], format="csr"),
                    sparse.kron(x[1], t[1], format="csr"))

        return cls(fine, SpaceTimeComplex(len(x_knots), len(t_knots)),
                   product(px, pt), product(ix, it))

    def defects(self):
        df, dc = self.fine.differentials(), self.coarse.differentials()
        return {
            "restriction": max(_maxabs(self.P[k+1]@df[k]-dc[k]@self.P[k])
                               for k in (0, 1)),
            "prolongation": max(_maxabs(df[k]@self.I[k]-self.I[k+1]@dc[k])
                                for k in (0, 1)),
            "retraction": max(_maxabs(self.P[k]@self.I[k]-sparse.eye(
                self.coarse.sizes[k])) for k in (0, 1, 2)),
        }


@dataclass(frozen=True)
class SharedChannels:
    """Orthonormal shared coefficient basis with immutable protected span.

    fit is an offline dense snapshot calibration, not a matrix-free
    electronic discovery algorithm. The tolerance is a combined RMS tail
    relative to total snapshot norm (all degrees share one basis).
    """
    basis: np.ndarray
    protected_rank: int
    relative_tail: float

    @property
    def rank(self):
        return self.basis.shape[1]

    @classmethod
    def fit(cls, snapshots, protected, tolerance):
        if not np.isfinite(tolerance) or not 0 <= tolerance <= 1:
            raise ValueError("invalid tolerance")
        x = np.concatenate([np.asarray(a) for a in snapshots], axis=0)
        v = np.asarray(protected)
        if x.ndim != 2 or v.ndim != 2 or v.shape[0] != x.shape[1]:
            raise ValueError("incompatible coefficient dimensions")
        if not np.isfinite(x).all() or not np.isfinite(v).all():
            raise ValueError("nonfinite input")
        # Full Q gives an orthogonal complement even when protected span is empty.
        u, s, _ = np.linalg.svd(v, full_matrices=True)
        cutoff = np.finfo(s.dtype).eps * max(v.shape) * (s[0] if len(s) else 0)
        q = int(np.sum(s > cutoff))
        p, z = u[:, :q], u[:, q:]
        residual = x @ z.conj()
        _, s, vh = np.linalg.svd(residual, full_matrices=False)
        tails = np.r_[np.cumsum((s[::-1]**2))[::-1], 0]
        norm = np.linalg.norm(x)
        count = int(np.flatnonzero(tails <= (tolerance*norm)**2)[0])
        # Rows represent coefficient vectors without conjugation.
        b = np.concatenate([p, z @ vh[:count].T], axis=1)
        projected = (x @ b.conj()) @ b.T
        err = np.linalg.norm(x-projected)/norm if norm else 0.0
        return cls(b, q, float(err))

    def encode(self, field):
        return np.asarray(field) @ self.basis.conj()

    def decode(self, coefficients):
        return np.asarray(coefficients) @ self.basis.T


@dataclass(frozen=True)
class ScreenedHodge:
    """A = shift I + Dprev Dprev* + Dnext* Dnext, applied matrix-free."""
    prev: object
    next: object
    size: int
    shift: float

    def __post_init__(self):
        if self.size < 1 or not np.isfinite(self.shift) or self.shift <= 0:
            raise ValueError("invalid size or shift")
        if self.prev is not None and self.prev.shape[0] != self.size:
            raise ValueError("invalid previous differential")
        if self.next is not None and self.next.shape[1] != self.size:
            raise ValueError("invalid next differential")

    def apply(self, x):
        x = np.asarray(x)
        out = self.shift*x
        if self.prev is not None:
            out = out + self.prev @ (self.prev.conj().T @ x)
        if self.next is not None:
            out = out + self.next.conj().T @ (self.next @ x)
        return out

    @property
    def spectral_bounds(self):
        # ||D||_2^2 <= ||D||_1 ||D||_infty using sparse absolute sums.
        def bound(d):
            if d is None or not d.nnz:
                return 0.0
            a = abs(d)
            return float(np.max(np.asarray(a.sum(axis=0))) *
                         np.max(np.asarray(a.sum(axis=1))))
        return self.shift, self.shift+bound(self.prev)+bound(self.next)

    def inverse(self, rhs, tolerance):
        """Fixed polynomial inverse: ||A^-1-G_m||_2 <= tolerance.

        In exact arithmetic, m is independent of source and grid size when
        the spectral bounds are uniform. Residual gives an a posteriori bound.
        """
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("positive finite tolerance required")
        rhs = np.asarray(rhs)
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.size:
            raise ValueError("invalid right hand side")
        a, b = self.spectral_bounds
        omega = 2/(a+b)
        rho = (b-a)/(b+a)
        if tolerance >= 1/a:
            m = 0
        elif rho == 0:
            m = 1
        else:
            m = max(1, math.ceil((math.log(tolerance)+math.log(a))/math.log(rho)))
        x = np.zeros_like(rhs, dtype=np.result_type(rhs, float))
        for _ in range(m):
            x = x + omega*(rhs-self.apply(x))
        residual = np.linalg.norm(rhs-self.apply(x))
        return x, {"steps": m, "operator_bound": rho**m/a,
                   "solution_error_bound": float(residual/a),
                   "spectral_bounds": (a, b)}


def conservative_flux(d0, potential, channels, particular=None, *, decode=True):
    """j = j_part + D0 U c; D1 j = D1 j_part exactly algebraically.

    particular (if present) is kept in full coefficient space, never truncated.
    A harmonic closed flux can be included in particular. For truly factored
    output, omit particular and set decode=False.
    """
    c = d0 @ channels.encode(potential)
    if not decode:
        if particular is not None:
            raise ValueError("particular requires decoded output")
        return c
    result = channels.decode(c)
    if particular is not None:
        if np.shape(particular) != result.shape:
            raise ValueError("particular shape mismatch")
        result = result + particular
    return result


def compressed_response(operator, source, channels, tolerance, *, decode=True):
    """Solve a shared-basis tensor field; certify the source projection error.

    Returned error bound is for the decoded solution in Euclidean/Frobenius
    norm, even when decode=False. No claim for unseen source distributions.
    """
    c = channels.encode(source)
    y, audit = operator.inverse(c, tolerance)
    discarded = np.linalg.norm(source-channels.decode(c))
    a, _ = operator.spectral_bounds
    audit["source_tail"] = float(discarded)
    audit["total_error_bound"] = float(discarded/a + audit["solution_error_bound"])
    return (channels.decode(y) if decode else y), audit


def strip_green(nx, nt, shift, rhs):
    """Exact (up to roundoff) balanced Schur solve for a fixed-width strip.

    Solves screened degree-0 product Hodge; batches independent time slabs at
    each level of odd/even elimination. Complexity O(nt*nx^3 + nt*nx^2*c)
    and O(log nt) levels, c right-hand-side channels. Width is NOT bounded
    automatically for general spatial complexes. All blocks are real SPD.
    """
    if min(nx, nt) < 2 or not np.isfinite(shift) or shift <= 0:
        raise ValueError("invalid grid or shift")
    rhs = np.asarray(rhs)
    if rhs.ndim != 2 or rhs.shape[0] != nx*nt:
        raise ValueError("expected (nx*nt, channels)")
    # Product indexing is (x,t); internally reorder to (t,x,c).
    b = rhs.reshape(nx, nt, -1).transpose(1, 0, 2).copy()
    dx = interval(nx)
    spatial = (dx.T @ dx).toarray() + shift*np.eye(nx)
    diag = np.broadcast_to(spatial, (nt, nx, nx)).copy()
    count = np.full(nt, 2.0)
    count[[0, -1]] = 1
    diag += count[:, None, None]*np.eye(nx)
    upper = np.broadcast_to(-np.eye(nx), (nt-1, nx, nx)).copy()
    levels = []

    def transpose(a):
        return a.swapaxes(-1, -2)

    while len(diag) > 1:
        n = len(diag)
        odd, even = np.arange(1, n, 2), np.arange(0, n, 2)
        # All odd blocks independent. Store eliminated affine maps.
        left = np.linalg.solve(diag[odd], transpose(upper[odd-1]))
        y = np.linalg.solve(diag[odd], b[odd])
        right = np.zeros_like(left)
        has_right = odd+1 < n
        oright = odd[has_right]
        right[has_right] = np.linalg.solve(diag[oright], upper[oright])
        dnew, bnew = diag[even].copy(), b[even].copy()
        lidx = (odd-1)//2
        ridx = (oright+1)//2
        dnew[lidx] -= upper[odd-1] @ left
        bnew[lidx] -= upper[odd-1] @ y
        dnew[ridx] -= transpose(upper[oright]) @ right[has_right]
        bnew[ridx] -= transpose(upper[oright]) @ y[has_right]
        unew = -upper[oright-1] @ right[has_right]
        levels.append((n, odd, even, has_right, left, right, y))
        diag, upper, b = dnew, unew, bnew
    x = np.linalg.solve(diag, b)
    depth = len(levels)
    for n, odd, even, has_right, left, right, y in reversed(levels):
        expanded = np.empty((n, nx, rhs.shape[1]), dtype=x.dtype)
        expanded[even] = x
        expanded[odd] = y-left @ expanded[odd-1]
        expanded[odd[has_right]] -= right[has_right] @ expanded[odd[has_right]+1]
        x = expanded
    return x.transpose(1, 0, 2).reshape(nx*nt, -1), depth


def adaptive_transfer(mesh, vertex_coefficients, tolerance):
    """Select independently refined spatial/time knots from a degree-0 field.

    Each interval's interpolation error is checked in max vertex/channel-L2
    norm with a half-budget. Product interpolation is convex and therefore
    the final error is <= tolerance. Other degrees require separate audits.
    The search is offline and may perform O(N log N) work.
    """
    x = np.asarray(vertex_coefficients)
    if x.ndim != 2 or x.shape[0] != mesh.sizes[0]:
        raise ValueError("need vertex by channel coefficients")
    if not np.isfinite(x).all() or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid field or tolerance")
    grid = x.reshape(mesh.nx, mesh.nt, x.shape[1])

    def choose(v):
        accepted = {0, len(v)-1}
        pending = [(0, len(v)-1)]
        while pending:
            lo, hi = pending.pop()
            if hi-lo < 2:
                continue
            weight = np.arange(hi-lo+1)[:, None, None]/(hi-lo)
            interpolant = (1-weight)*v[lo]+weight*v[hi]
            defect = np.max(np.linalg.norm(v[lo:hi+1]-interpolant, axis=-1))
            if defect > tolerance/2:
                mid = (lo+hi)//2
                accepted.add(mid)
                pending.extend([(lo, mid), (mid, hi)])
        return sorted(accepted)

    transfer = CochainTransfer.build(mesh, choose(grid), choose(grid.swapaxes(0, 1)))
    err = np.max(np.linalg.norm(x-transfer.I[0]@(transfer.P[0]@x), axis=1))
    return transfer, float(err)


@dataclass(frozen=True)
class ConservativeTensorComputer:
    """Share one certified representation between reference/learned/memory clients.

    The supplied basis is a calibration object (not differentiated through).
    Coefficients can be predicted or reused by the clients; the physics
    operator and consistent topology, not the predictor, enforce conservation.
    """
    mesh: SpaceTimeComplex
    channels: SharedChannels

    def response(self, degree, source, tolerance, shift=1.0, *, decode=True):
        return compressed_response(self.mesh.hodge(degree, shift), source,
                                   self.channels, tolerance, decode=decode)

    def flux(self, potential, particular=None, *, decode=True):
        d0, _ = self.mesh.differentials()
        return conservative_flux(d0, potential, self.channels, particular,
                                 decode=decode)

    def adapt(self, potential, tolerance):
        return adaptive_transfer(self.mesh, self.channels.encode(potential),
                                 tolerance)
