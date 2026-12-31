"""Matrix-free adaptive response solver. Bounds assume exact arithmetic and valid supplied norm bounds."""

from dataclasses import dataclass
import numpy as np


@dataclass
class Result:
    response: np.ndarray
    basis: np.ndarray
    bound: float
    accepted: bool
    history: list
    rho: float


def solve(action, b, rho, tolerance=1e-8, max_rank=None, inherited=None, sectors=None):
    """Solve x=b+Lx. rho must be a proven upper bound on ||L||_2.
    Sector labels optionally split enrichment vectors; no symmetry assumption is needed for residual certification.
    """
    b = np.asarray(b)
    n = b.size
    if (
        b.ndim != 1
        or not np.all(np.isfinite(b))
        or not 0 <= rho < 1
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("invalid source, tolerance or contraction bound")
    limit = n if max_rank is None else min(n, int(max_rank))
    if limit < 0:
        raise ValueError("negative rank limit")
    labels = None if sectors is None else np.asarray(sectors)
    if labels is not None and labels.shape != (n,):
        raise ValueError("invalid sectors")
    Q = np.empty((n, 0), dtype=np.result_type(b, complex))
    LQ = Q.copy()
    history = []

    def apply(v):
        y = np.asarray(action(v))
        if y.shape != (n,) or not np.all(np.isfinite(y)):
            raise ValueError("invalid operator action")
        return y

    def add(v):
        nonlocal Q, LQ
        parts = (
            [v]
            if labels is None
            else [np.where(labels == s, v, 0) for s in np.unique(labels)]
        )
        for w in parts:
            if Q.shape[1] >= limit:
                break
            w = w - Q @ (Q.conj().T @ w)
            w = w - Q @ (Q.conj().T @ w)
            norm = np.linalg.norm(w)
            if norm <= np.finfo(float).eps * max(1, np.linalg.norm(v)) * n:
                continue
            w = w / norm
            Q = np.column_stack((Q, w))
            LQ = np.column_stack((LQ, apply(w)))

    if inherited is not None:
        V = np.asarray(inherited)
        if V.ndim != 2 or V.shape[0] != n:
            raise ValueError("invalid inherited basis")
        for v in V.T:
            add(v)
    while True:
        H = Q.conj().T @ LQ
        c = Q.conj().T @ b
        y = np.linalg.solve(np.eye(len(c)) - H, c) if len(c) else c
        x = Q @ y
        r = b + apply(x) - x
        bound = float(np.linalg.norm(r) / (1 - rho))
        delta = float(np.linalg.norm(b - Q @ c))
        eta = float(np.linalg.norm(LQ - Q @ H, 2)) if len(c) else 0.0
        history.append(
            dict(
                rank=len(c),
                bound=bound,
                source_defect=delta,
                closure_defect=eta,
                closure_bound=delta / (1 - rho)
                + eta * np.linalg.norm(b) / (1 - rho) ** 2,
            )
        )
        if bound <= tolerance or len(c) >= limit:
            break
        add(r)
        if Q.shape[1] == len(c):
            break
    return Result(x, Q, bound, bound <= tolerance, history, rho)


def block_problem(diagonal, edges, b):
    """SPD block preconditioner for Ax=b. edges maps (i,j), i<j, to Aij.
    Returns matrix-free fixed point in energy coordinates, source, certified row-sum bound, recovery map.
    """
    D = [np.asarray(a) for a in diagonal]
    sizes = [len(a) for a in D]
    cuts = np.cumsum([0] + sizes)
    slices = [slice(a, z) for a, z in zip(cuts[:-1], cuts[1:])]
    S = []
    for a in D:
        if not np.allclose(a, a.conj().T):
            raise ValueError("non-Hermitian block")
        d, u = np.linalg.eigh(a)
        if np.min(d) <= 0:
            raise ValueError("nonpositive block")
        S.append((u * d ** (-0.5)) @ u.conj().T)
    links = {}
    rows = np.zeros(len(D))
    for (i, j), a in edges.items():
        if not 0 <= i < j < len(D):
            raise ValueError("invalid edge")
        k = S[i] @ a @ S[j]
        links[i, j] = k
        rows[i] += np.linalg.norm(k, 2)
        rows[j] += np.linalg.norm(k, 2)

    def recover(x):
        return np.concatenate([s @ x[t] for s, t in zip(S, slices)])

    def action(x):
        y = np.zeros(len(x), dtype=np.result_type(x, *S, *links.values()))
        for (i, j), k in links.items():
            y[slices[i]] -= k @ x[slices[j]]
            y[slices[j]] -= k.conj().T @ x[slices[i]]
        return y

    return action, recover(np.asarray(b)), float(max(rows)), recover


def connected_covariance(ab, a, b):
    """Second connected moment from consistently ordered supplied expectation values."""
    return np.asarray(ab) - np.outer(a, b)


def choose(candidates, tolerance=1e-8, max_rank=None):
    """Search supplied orbital/hierarchy/preconditioner candidates in a common norm.
    Each candidate is (name, action, source, rho). No global optimality claim.
    """
    results = []
    for name, action, b, rho in candidates:
        if not 0 <= rho < 1:
            continue
        results.append((name, solve(action, b, rho, tolerance, max_rank)))
    if not results:
        raise ValueError("no certified contractive candidate")
    return (
        min(
            results,
            key=lambda p: (
                not p[1].accepted,
                p[1].basis.shape[1] if p[1].accepted else p[1].bound,
                p[1].bound,
            ),
        ),
        results,
    )
