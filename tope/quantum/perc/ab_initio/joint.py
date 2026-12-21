"""Small active-space reference: fixed-number fermions, selected CI, orbital search,
exact all-order reduced-density cumulants and certified tangent response.
Convention H=sum h[p,q] a†p aq + 1/4 sum v[p,q,r,s] a†p a†q as ar.
"""

import itertools as it
import numpy as np
from scipy.linalg import null_space, expm
from scipy.sparse import coo_matrix
from .adaptive_solver import solve, block_problem


def bits(n, k):
    return [sum(1 << i for i in c) for c in it.combinations(range(n), k)]


def op(b, annih, create):
    sign = 1
    for p, add in [(p, False) for p in annih] + [(p, True) for p in create]:
        if bool(b & (1 << p)) == add:
            return None, 0
        sign *= (-1) ** bin(b & ((1 << p) - 1)).count("1")
        b ^= 1 << p
    return b, sign


def hamiltonian(h, v, k):
    n = len(h)
    ds = bits(n, k)
    index = {b: i for i, b in enumerate(ds)}
    rows = []
    cols = []
    vals = []
    terms = [((q,), (p,), h[p, q]) for p, q in zip(*np.nonzero(h))]
    terms += [((r, s), (q, p), v[p, q, r, s] / 4) for p, q, r, s in zip(*np.nonzero(v))]
    for j, b in enumerate(ds):
        for a, c, w in terms:
            d, z = op(b, a, c)
            if z:
                rows.append(index[d])
                cols.append(j)
                vals.append(z * w)
    H = coo_matrix((vals, (rows, cols)), shape=(len(ds), len(ds))).tocsr()
    if np.linalg.norm((H - H.getH()).data) > 1e-9:
        raise ValueError("non-Hermitian Hamiltonian")
    return H, ds


def rotate(h, v, U):
    return U.conj().T @ h @ U, np.einsum(
        "pa,qb,pqrs,rc,sd->abcd", U.conj(), U.conj(), v, U, U, optimize=True
    )


def selected(H, tol, max_det, seed=None):
    d = H.shape[0]
    S = list(seed) if seed is not None else [int(np.argmin(H.diagonal().real))]
    while True:
        E, V = np.linalg.eigh(H[S, :][:, S].toarray())
        x = np.zeros(d, dtype=complex)
        x[S] = V[:, 0]
        r = H @ x - E[0] * x
        if np.linalg.norm(r) <= tol or len(S) >= min(d, max_det):
            return float(E[0]), x, S, float(np.linalg.norm(r))
        r[S] = 0
        S.append(int(np.argmax(abs(r))))


def rdm(psi, ds, n, k):
    cs = list(it.combinations(range(n), k))
    lower = {b: i for i, b in enumerate(bits(n, bin(ds[0]).count("1") - k))}
    X = np.zeros((len(lower), len(cs)), complex)
    for j, c in enumerate(cs):
        for a, b in zip(psi, ds):
            d, z = op(b, c, ())
            if z:
                X[lower[d], j] += z * a
    return X.conj().T @ X, X


def partitions(t):
    if not t:
        yield ()
        return
    a, *rest = t
    for p in partitions(rest):
        yield ((a,),) + p
        for i in range(len(p)):
            yield p[:i] + ((a,) + p[i],) + p[i + 1 :]


def parity(seq):
    return (-1) ** sum(a > b for i, a in enumerate(seq) for b in seq[i + 1 :])


def cumulants(psi, ds, n, dx=None):
    """All particle orders through electron count; derivative in direction dx.
    Exterior moment-partition convention in sorted tuple basis; exponential cost."""
    m = bin(ds[0]).count("1")
    L = {}
    DL = {}
    lookup = {}
    for k in range(1, m + 1):
        cs = list(it.combinations(range(n), k))
        lookup[k] = {c: i for i, c in enumerate(cs)}
        R, X = rdm(psi, ds, n, k)
        D = np.zeros_like(R)
        if dx is not None:
            _, Y = rdm(dx, ds, n, k)
            D = Y.conj().T @ X + X.conj().T @ Y
        for i, a in enumerate(cs):
            for j, b in enumerate(cs):
                for p in partitions(a):
                    if len(p) == 1:
                        continue
                    # ordered blocks on left, all matching ordered partitions on right
                    for q0 in partitions(b):
                        if len(q0) != len(p):
                            continue
                        for q in it.permutations(q0):
                            if tuple(map(len, p)) != tuple(map(len, q)):
                                continue
                            s = parity(sum(p, ())) * parity(sum(q, ()))
                            vals = []
                            ders = []
                            for u, w in zip(p, q):
                                z = len(u)
                                ix = lookup[z][u]
                                iy = lookup[z][w]
                                vals.append(L[z][ix, iy])
                                ders.append(DL[z][ix, iy])
                            R[i, j] -= s * np.prod(vals)
                            D[i, j] -= s * sum(
                                d * np.prod(vals[:l] + vals[l + 1 :])
                                for l, d in enumerate(ders)
                            )
        L[k] = R
        DL[k] = D
    return L, DL


def merge_preconditioner(A, target=0.8, max_block=None):
    n = len(A)
    groups = [[i] for i in range(n)]
    history = []
    max_block = n if max_block is None else max_block
    while True:
        D = [A[np.ix_(g, g)] for g in groups]
        edges = {
            (i, j): A[np.ix_(g, f)]
            for i, g in enumerate(groups)
            for j, f in enumerate(groups)
            if i < j
        }
        S = []
        for d in D:
            w, u = np.linalg.eigh(d)
            if min(w) <= 0:
                raise ValueError("response not positive definite")
            S.append((u * w**-0.5) @ u.conj().T)
        scores = {
            ij: np.linalg.norm(S[ij[0]] @ a @ S[ij[1]], 2) for ij, a in edges.items()
        }
        row = np.zeros(len(groups))
        for (i, j), s in scores.items():
            row[i] += s
            row[j] += s
        rho = max(row, default=0)
        history.append((len(groups), float(rho)))
        if rho <= target:
            return groups, D, edges, history
        eligible = [
            ij for ij in scores if len(groups[ij[0]]) + len(groups[ij[1]]) <= max_block
        ]
        if not eligible:
            raise ValueError("block budget prevents contraction target")
        i, j = max(eligible, key=scores.get)
        groups[i] += groups[j]
        del groups[j]


def joint(h, v, k, perturbation, det_budget=16, sweeps=3, tol=1e-8, max_block=None):
    """Alternating orbital/selected-CI optimization, then exact-state tangent response.
    Response uses full small-space spectrum to certify ground-state isolation; refuses
    to label a truncated state as exact. Real and imaginary orbital rotations searched.
    """
    n = len(h)
    U = np.eye(n, dtype=complex)
    history = []

    def evaluate(U):
        a, b = rotate(h, v, U)
        H, ds = hamiltonian(a, b, k)
        E, x, S, r = selected(H, tol, det_budget)
        return E, x, S, r, H, ds

    current = evaluate(U)
    for sweep in range(sweeps):
        for p, q in it.combinations(range(n), 2):
            best = current
            bestU = U
            for step in (0.2, -0.2, 0.2j, -0.2j):
                K = np.zeros((n, n), complex)
                K[p, q] = step / (sweep + 1)
                K[q, p] = -K[p, q].conjugate()
                trial = U @ expm(K)
                out = evaluate(trial)
                if out[0] < best[0] - 1e-12:
                    best, bestU = out, trial
            current, U = best, bestU
        history.append((current[0], current[3], len(current[2])))
    E, x, S, r, H, ds = current
    ev, V = np.linalg.eigh(H.toarray())
    gap = ev[1] - ev[0] if len(ev) > 1 else 0
    if gap <= tol:
        raise ValueError("isolated ground state required")
    # exact reference refinement, explicitly separate from selected-CI optimization
    psi = V[:, 0]
    E0 = ev[0]
    Z = null_space(psi.conj()[None, :])
    A = Z.conj().T @ (H @ Z) - E0 * np.eye(Z.shape[1])
    A = (A + A.conj().T) / 2
    hp = U.conj().T @ perturbation @ U
    W, _ = hamiltonian(hp, np.zeros_like(v), k)
    b = -Z.conj().T @ (W @ psi)
    groups, D, edges, merges = merge_preconditioner(A, max_block=max_block)
    order = np.concatenate(groups)
    L, src, rho, recover = block_problem(D, edges, b[order])
    result = solve(L, src, rho, tolerance=tol * np.sqrt(gap) * 0.1)
    y = np.zeros_like(b)
    y[order] = recover(result.response)
    dx = Z @ y
    residual = np.linalg.norm(A @ y - b)
    bound = residual / gap
    C, dC = cumulants(psi, ds, n, dx)
    return dict(
        energy=E0,
        selected_energy=E,
        selected_residual=r,
        orbital=U,
        orbital_history=history,
        groups=groups,
        merges=merges,
        rho=rho,
        response=dx,
        response_bound=bound,
        accepted=bound <= tol,
        generators=result.basis.shape[1],
        cumulants=C,
        cumulant_response=dC,
        psi=psi,
        determinants=ds,
    )
