"""Dense, fixed-number oracle for adaptive correlated reference selection."""

from dataclasses import dataclass

import numpy as np

from .joint import hamiltonian


@dataclass(frozen=True)
class Trial:
    name: str
    rank: int
    costs: tuple
    errors: tuple
    objective: float
    feasible: bool


@dataclass(frozen=True)
class Selection:
    trial: Trial
    energies: np.ndarray
    forces: np.ndarray
    states: np.ndarray
    frame: np.ndarray
    link: np.ndarray
    history: tuple


def _matrix(x, rows):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[0] != rows or not np.isfinite(x).all():
        raise ValueError("invalid determinant frame")
    return x


def _storage(states, bits, order, cutoff):
    # Joint Schmidt ranks, with the manifold index on the right.
    # Fermionic swaps contribute a sign for each occupied inversion.
    inversions = [(p, q) for i, p in enumerate(order) for q in order[i + 1 :] if p > q]
    signs = [(-1) ** sum((b >> p) & (b >> q) & 1 for p, q in inversions) for b in bits]
    states = np.asarray(signs)[:, None] * states
    left = np.zeros(len(bits), dtype=int)
    total = 0
    for i, orbital in enumerate(order[:-1]):
        left += np.array([(b >> orbital) & 1 for b in bits]) << i
        right = [tuple((b >> p) & 1 for p in order[i + 1 :]) for b in bits]
        _, a = np.unique(left, return_inverse=True)
        _, b = np.unique(right, axis=0, return_inverse=True)
        block = np.zeros((a.max() + 1, b.max() + 1, states.shape[1]), complex)
        block[a.ravel(), b.ravel()] = states
        s = np.linalg.svd(block.reshape(len(block), -1), compute_uv=False)
        total += np.count_nonzero(s > cutoff * s[0])
    return int(total)


def select(
    model,
    candidates,
    derivatives,
    *,
    tolerances,
    weights=(1, 1, 1, 1),
    roots=1,
    previous=None,
    cutoff=1e-10,
    gap_floor=1e-10
):
    """Search (seed columns, orbital permutation, maximum dimension) by name.

    Derivatives are full determinant Hamiltonian derivatives including offsets.
    Previous states must already be expressed in the current determinant basis.
    Return None if no trial passes. Never write temporal memory here.
    """
    w, tol = np.asarray(weights, float), np.asarray(tolerances, float)
    if (
        w.shape != (4,)
        or tol.shape != (3,)
        or not np.any(w > 0)
        or not np.isfinite(w).all()
        or not np.isfinite(tol).all()
        or np.any(w < 0)
        or np.any(tol < 0)
        or not 0 < cutoff < 1
        or not 0 < gap_floor < np.inf
    ):
        raise ValueError("invalid policy")
    H, bits = hamiltonian(model.h, model.v, model.electrons)
    H = H.toarray()
    d = len(bits)
    D = np.asarray(derivatives)
    if (
        D.ndim != 3
        or not len(D)
        or D.shape[1:] != (d, d)
        or not np.isfinite(D).all()
        or not np.allclose(D, D.conj().transpose(0, 2, 1), atol=1e-12, rtol=0)
        or not np.isfinite(H).all()
        or not np.isfinite(model.constant)
    ):
        raise ValueError("expected finite Hamiltonian and Hermitian derivatives")
    if not isinstance(roots, int) or not 0 < roots < d:
        raise ValueError("need an external sector")
    e, U = np.linalg.eigh(H)
    gap = e[roots] - e[roots - 1]
    if gap <= gap_floor:
        raise ValueError("expand the target manifold")
    exact, outside = U[:, :roots], U[:, roots:]

    def forces(X):
        return -np.trace(X.conj().T @ D @ X, axis1=1, axis2=2).real / roots

    target = forces(exact)
    old = np.empty((d, 0)) if previous is None else _matrix(previous, d)
    if previous is not None and (
        old.shape[1] != roots
        or not np.allclose(old.conj().T @ old, np.eye(roots), atol=1e-10, rtol=0)
    ):
        raise ValueError("invalid temporal manifold")
    response = outside @ (
        (outside.conj().T @ D @ exact) / (e[:roots] - e[roots:, None])
    )
    history, best = [], None
    for name, (seed, order, budget) in candidates.items():
        if sorted(order) != list(range(len(model.h))) or not isinstance(budget, int):
            raise ValueError("invalid orbital order or budget")
        seed = _matrix(seed, d)
        if not np.linalg.norm(seed):
            raise ValueError("empty seed")
        blocks = [old, seed, H @ seed, *(D @ seed), *response]
        # Normalize whole blocks to retain invariance under seed gauge rotations.
        joint = np.hstack([x / np.linalg.norm(x) for x in blocks if np.linalg.norm(x)])
        Q, s, _ = np.linalg.svd(joint, full_matrices=False)
        limit = min(budget, int(np.count_nonzero(s > cutoff * s[0])))
        for r in range(roots, limit + 1):
            B = Q[:, :r]
            values, Y = np.linalg.eigh(B.conj().T @ H @ B)
            X = B @ Y[:, :roots]
            E = values[:roots]
            F = forces(X)
            residual = np.linalg.norm(H @ X - X * E, 2)
            errors = (max(abs(E - e[:roots])), np.linalg.norm(F - target), residual)
            overlap = old.conj().T @ X
            novelty = (
                np.linalg.norm(X - old @ overlap) ** 2 / roots if old.size else 0.0
            )
            leakage = np.linalg.norm(joint - B @ (B.conj().T @ joint))
            costs = (
                r + leakage,
                _storage(X, bits, order, cutoff),
                residual / gap,
                novelty,
            )
            score = float(w @ costs)
            feasible = bool(np.isfinite(score) and np.all(errors <= tol))
            trial = Trial(name, r, costs, errors, score, feasible)
            history.append(trial)
            if feasible and (best is None or score < best[0].objective):
                best = (trial, E + model.constant, F, X, B, overlap)
    return Selection(*best, tuple(history)) if best is not None else None
