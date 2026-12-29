"""Local real vibronic charts. Thermal energy and excitation energies in eV."""

import math
from functools import lru_cache
from itertools import combinations
import torch
from .vibration_response import KINETIC


def eye(x):
    return torch.eye(x.shape[-1], device=x.device, dtype=x.dtype)


def symmetric(x):
    if (
        x.ndim != 2
        or x.is_complex()
        or not torch.isfinite(x).all()
        or not torch.allclose(x, x.T)
    ):
        raise ValueError("expected finite real symmetric chart")
    return (x + x.T) / 2


def covariance(k, metric, kt, *, quantum=False, chart=None):
    """Contravariant covariance on supplied full-column displacement chart.
    Remove rigid modes explicitly. Never drop a soft internal mode by threshold.
    """
    if not math.isfinite(kt) or kt < 0 or (not quantum and kt == 0):
        raise ValueError("invalid thermal energy")
    k = symmetric(k)
    metric = symmetric(metric)
    c = eye(k) if chart is None else chart
    l = torch.linalg.cholesky(c.T @ metric @ c)
    b = torch.linalg.solve_triangular(l, c.T, upper=False).T
    d = b.T @ k @ b
    if quantum:
        w, v = torch.linalg.eigh(d)
        if (w <= 0).any():
            raise ValueError("nonpositive vibration")
        energy = (2 * KINETIC * w).sqrt()
        u = KINETIC / energy
        if kt:
            u = u / torch.tanh(energy / (2 * kt))
        root = (b @ v) * u.sqrt()
    else:
        root = (
            math.sqrt(kt)
            * torch.linalg.solve_triangular(
                torch.linalg.cholesky(d), b.T, upper=False
            ).T
        )
    return root @ root.T


def strain(x, bonds):
    """Bond length Jacobian in flattened Cartesian coordinates."""
    i, j = bonds.T
    r = x[i] - x[j]
    lengths = r.norm(dim=-1, keepdim=True)
    if (lengths == 0).any():
        raise ValueError("zero bond")
    incidence = x.new_zeros((len(i), len(x)))
    incidence.scatter_(1, i[:, None], 1.0)
    incidence.scatter_(1, j[:, None], -1.0)
    return (incidence[:, :, None] * (r / lengths)[:, None, :]).flatten(1)


def shifted_green(k, shift, leaf=32, tol=1e-8):
    """HODLR apply for SPD K+sI. Dense setup, absolute Frobenius budget."""
    if leaf < 1 or tol < 0 or shift < 0:
        raise ValueError("invalid Green parameters")
    l = torch.linalg.cholesky(symmetric(k) + shift * eye(k))
    n = len(k)
    blocks = []

    def build(i, j):
        m = j - i
        mid = j if m <= leaf else (i + j) // 2
        rhs = k.new_zeros(n, mid - i)
        rhs[i:mid].fill_diagonal_(1)
        columns = torch.cholesky_solve(rhs, l)
        if mid == j:
            blocks.append((i, j, j, columns[i:j], None))
            return
        u, s, v = torch.linalg.svd(columns[mid:j], full_matrices=False)
        r = int((s > tol / math.sqrt(2 * n * len(s))).sum())
        blocks.append((i, mid, j, (u[:, :r] * s[:r]).clone(), v[:r].clone()))
        build(i, mid)
        build(mid, j)

    build(0, n)

    def apply(x):
        y = torch.zeros_like(x)
        for i, h, j, a, b in blocks:
            if b is None:
                y[i:j] += a @ x[i:j]
            else:
                y[h:j] += a @ (b @ x[i:h])
                y[i:h] += b.T @ (a.T @ x[h:j])
        return y

    return apply


def influence(g, u):
    """Batched electronic response Gram (..., channels, coordinates)."""
    return (g @ u) @ g.mH


def gaussian(u, derivatives):
    """Even symmetric derivative tensors keyed by order, coordinate axes first."""
    result = 0
    for order, t in derivatives.items():
        if order < 0 or order % 2:
            raise ValueError("even order required")
        for j in range(1, order // 2 + 1):
            t = torch.tensordot(u, t, dims=2) / (2 * j)
        result = result + t
    return result


def cumulant(samples, indices):
    """Connected empirical cumulant for a selected cluster, repeated indices allowed."""

    @lru_cache(None)
    def moment(ids):
        return samples[:, ids].prod(1).mean()

    @lru_cache(None)
    def connected(ids):
        total = moment(ids)
        for size in range(len(ids) - 1):
            for subset in combinations(range(1, len(ids)), size):
                rest = tuple(ids[i] for i in range(1, len(ids)) if i not in subset)
                total = total - connected(
                    (ids[0],) + tuple(ids[i] for i in subset)
                ) * moment(rest)
        return total

    if not indices or not len(samples):
        raise ValueError("empty sample or cluster")
    return connected(tuple(indices))


def lie_basis(g, tol=1e-9):
    """Numerical commutator closure with reorthogonalization."""
    if tol <= 0:
        raise ValueError("positive tolerance required")
    basis = []
    todo = list(g)
    while todo and len(basis) < g[0].numel():
        a = todo.pop()
        for _ in range(2):
            for b in basis:
                a = a - (a * b).sum() * b
        if a.norm() > tol:
            a = a / a.norm()
            todo.extend(a @ b - b @ a for b in basis)
            basis.append(a)
    if not basis:
        return g[:0]
    return torch.stack(basis)


def normal_order(word, basis, tol=1e-8):
    """Ordered real Lie monomials with structure coefficients from lie_basis."""

    @lru_cache(None)
    def expand(w):
        for i, (a, b) in enumerate(zip(w, w[1:])):
            if a <= b:
                continue
            left, right = w[:i], w[i + 2 :]
            out = expand(left + (b, a) + right).copy()
            comm = basis[a] @ basis[b] - basis[b] @ basis[a]
            coeff = (basis * comm).sum((-2, -1))
            if (comm - (coeff[:, None, None] * basis).sum(0)).norm() > tol:
                raise ValueError("module not closed")
            for j, c in enumerate(coeff):
                if c != 0:
                    for key, value in expand(left + (j,) + right).items():
                        out[key] = out.get(key, 0) + c * value
            return out
        return {w: 1.0}

    return expand(tuple(word))


def implicit_response(h, rhs, threshold):
    """Return explicit resonant columns and complementary solution Hx=rhs."""
    if threshold < 0:
        raise ValueError("negative threshold")
    w, v = torch.linalg.eigh(symmetric(h))
    keep = w.abs() > threshold
    q = v[:, keep]
    return v[:, ~keep], (q / w[keep]) @ (q.T @ rhs)


def shared_objective(physical, residuals, rank, work, weights, limits):
    terms = {**residuals, "rank": rank, "work": work}
    if any(
        not math.isfinite(v) or v < 0 for v in (*weights.values(), *limits.values())
    ):
        raise ValueError("invalid weight or limit")
    for name, t in terms.items():
        if not math.isfinite(float(torch.as_tensor(t).detach())) or t < 0:
            raise ValueError(name)
    for name, limit in limits.items():
        if terms[name] > limit:
            raise ValueError(f"{name} budget exceeded")
    return physical + sum(
        w * (terms[k] ** 2 if k in residuals else terms[k]) for k, w in weights.items()
    )


def adaptive_step(
    response,
    kt,
    actions,
    *,
    physical,
    generators,
    weights,
    limits,
    tail,
    quantum=False,
    chart=None,
    trial=None,
    previous=None,
    link=None,
    resonant=None,
    extra=None,
    work=None,
):
    """Compress electronic-channel actions. previous is an orthonormal basis.
    extra supplies measured electronic, force and cumulant error norms.
    """
    if tail < 0 or not math.isfinite(tail):
        raise ValueError("invalid tail")
    k = response.frozen - response.weights.T @ response.weights
    m = response.masses.diag()
    c = eye(k) if chart is None else chart
    ref = covariance(k, m, kt, quantum=quantum, chart=c)
    u = ref if trial is None else symmetric(trial)
    if trial is not None and torch.linalg.eigvalsh(u).min() < -1e-10:
        raise ValueError("indefinite covariance")
    if quantum:
        l = torch.linalg.cholesky(m)
        vib = (l.T @ (u - ref) @ l).norm()
    else:
        b = torch.linalg.solve_triangular(
            torch.linalg.cholesky(c.T @ m @ c), c.T, upper=False
        ).T
        vib = (b.T @ k @ u @ m @ b - kt * eye(b)).norm() + (
            u - b @ (b.T @ m @ u)
        ).norm()
    g = response.couplings
    gram = actions @ actions.T + influence(g, u)
    identity = eye(gram)

    def error(p):
        q = identity - p
        sq = (q @ gram @ q.T).trace()
        return sq.sqrt() if sq.detach() > 0 else sq * 0

    fixed = []
    if resonant is not None:
        fixed.append(resonant)
    if previous is not None:
        inherited = previous if link is None else link @ previous
        if not torch.allclose(inherited.T @ inherited, eye(inherited), atol=1e-7):
            raise ValueError("non-isometric transport")
        temporal = error(inherited @ inherited.T)
        fixed.append(inherited)
    else:
        temporal = gram.new_zeros(())
    basis = gram[:, :0]
    if fixed:
        v, s, _ = torch.linalg.svd(torch.cat(fixed, 1), full_matrices=False)
        basis = v[:, s > 1e-7]
    q = identity - basis @ basis.T
    w, v = torch.linalg.eigh(symmetric(q @ gram @ q))
    count = int((w.clamp_min(0).cumsum(0) > tail**2).sum())
    if count:
        basis = torch.linalg.qr(torch.cat((basis, v[:, -count:]), 1)).Q
    p = basis @ basis.T
    rank = basis.size(1)
    leakage = torch.linalg.matrix_norm((identity - p) @ generators @ p, ord=2).max()
    residuals = dict(
        extra or {},
        vibrational=vib,
        closure=leakage,
        temporal=temporal,
        vibronic=error(p),
    )
    if work is None:
        work = len(g) ** 3 + rank * actions.numel()
    loss = shared_objective(physical, residuals, rank, work, weights, limits)
    return dict(
        covariance=u,
        basis=basis,
        projector=p,
        residuals=residuals,
        objective=loss,
        rank=rank,
    )


def force_check(energy, coordinates, reference, limit):
    """Differentiate scalar model energy and enforce independent force budget."""
    force = -torch.autograd.grad(energy, coordinates, create_graph=True)[0]
    if force.shape != reference.shape:
        raise ValueError("force shape mismatch")
    residual = (force - reference).norm()
    shared_objective(energy, {"force": residual}, 0, 0, {}, {"force": limit})
    return force, residual
