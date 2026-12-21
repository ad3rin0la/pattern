"""Dense reference certificate for C = B + L C in a weighted Hilbert norm.
Bounds are mathematical in exact arithmetic; floating point diagnostics are not interval certificates.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Certificate:
    rho: float
    source_defect: float
    leakage: float
    source_norm: float
    degree: int
    bound: float
    residual_bound: float
    accepted: bool
    response: np.ndarray


def certify(L, B, basis, tolerance=1e-6, degree=None, metric=None):
    """basis columns span the retained space; metric is SPD or None.
    Reject noncontractive maps; use exact dense spectral norms (numerically evaluated).
    """
    L, B, V = map(np.asarray, (L, B, basis))
    n = B.size
    if (
        B.shape != (n,)
        or L.shape != (n, n)
        or V.ndim != 2
        or V.shape[0] != n
        or V.shape[1] == 0
    ):
        raise ValueError("incompatible dimensions or empty basis")
    if (
        not np.isfinite(tolerance)
        or tolerance <= 0
        or not all(np.all(np.isfinite(x)) for x in (L, B, V))
    ):
        raise ValueError("finite inputs and positive tolerance required")
    if degree is not None and (not isinstance(degree, (int, np.integer)) or degree < 0):
        raise ValueError("degree must be a nonnegative integer")
    W = np.eye(n) if metric is None else np.asarray(metric)
    if (
        W.shape != (n, n)
        or not np.all(np.isfinite(W))
        or not np.allclose(W, W.conj().T)
    ):
        raise ValueError("metric must be Hermitian positive definite")
    S = np.linalg.cholesky(W).conj().T
    A = np.linalg.solve(S.T, (S @ L).T).T
    b = S @ B
    u, s, _ = np.linalg.svd(S @ V, full_matrices=False)
    if s[0] == 0:
        raise ValueError("zero basis")
    Q = u[:, s > np.finfo(s.dtype).eps * max(V.shape) * s[0]]
    rho = float(np.linalg.norm(A, 2))
    if rho >= 1:
        raise ValueError(f"contraction not established: rho={rho}")
    c = Q.conj().T @ b
    H = Q.conj().T @ A @ Q
    delta = float(np.linalg.norm(b - Q @ c))
    AQ = A @ Q
    eta = float(np.linalg.norm(AQ - Q @ H, 2))
    bn = float(np.linalg.norm(b))
    gap = 1 - rho
    floor = delta / gap + eta * bn / gap**2
    if degree is None:
        budget = tolerance - floor
        if budget <= 0 or rho == 0 or bn == 0:
            degree = 0
        else:
            degree = max(
                0,
                int(np.ceil((np.log(budget) + np.log(gap) - np.log(bn)) / np.log(rho)))
                - 1,
            )
    term = c.copy()
    y = term.copy()
    for _ in range(degree):
        term = H @ term
        y += term
    x = Q @ y
    bound = floor + bn * rho ** (degree + 1) / gap
    residual = float(np.linalg.norm(b + A @ x - x)) / gap
    return Certificate(
        rho,
        delta,
        eta,
        bn,
        degree,
        bound,
        residual,
        min(bound, residual) <= tolerance,
        np.linalg.solve(S, x),
    )
