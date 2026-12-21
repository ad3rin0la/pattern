"""Small tensor-native reference: no determinant enumeration in solver."""

import numpy as np


def product(vectors):
    return [np.asarray(v, complex).reshape(1, -1, 1) for v in vectors]


def inner(a, b):
    e = np.ones((1, 1), complex)
    for x, y in zip(a, b):
        e = np.einsum("ab,api,bpj->ij", e, x.conj(), y, optimize=True)
    return e.item()


def scale(a, c):
    return [a[0] * c] + [x.copy() for x in a[1:]]


def add(a, b):
    if len(a) == 1:
        return [a[0] + b[0]]
    out = [np.concatenate((a[0], b[0]), axis=2)]
    for x, y in zip(a[1:-1], b[1:-1]):
        z = np.zeros(
            (x.shape[0] + y.shape[0], x.shape[1], x.shape[2] + y.shape[2]), complex
        )
        z[: x.shape[0], :, : x.shape[2]] = x
        z[x.shape[0] :, :, x.shape[2] :] = y
        out.append(z)
    return out + [np.concatenate((a[-1], b[-1]), axis=0)]


def compress(a, cap):
    a = [x.copy() for x in a]
    err = 0.0
    for i in range(len(a) - 1, 0, -1):
        l, p, r = a[i].shape
        q, t = np.linalg.qr(a[i].reshape(l, p * r).T)
        a[i] = q.T.reshape(q.shape[1], p, r)
        a[i - 1] = np.einsum("apb,bc->apc", a[i - 1], t.T)
    for i in range(len(a) - 1):
        l, p, r = a[i].shape
        u, s, v = np.linalg.svd(a[i].reshape(l * p, r), full_matrices=False)
        k = min(cap, len(s))
        err += np.linalg.norm(s[k:])
        a[i] = u[:, :k].reshape(l, p, k)
        a[i + 1] = np.einsum("ab,bpc->apc", s[:k, None] * v[:k], a[i + 1])
    return a, err


def apply(mpo, a):
    out = []
    for w, x in zip(mpo, a):
        z = np.einsum("abpq,iqj->aipbj", w, x, optimize=True)
        out.append(
            z.reshape(w.shape[0] * x.shape[0], w.shape[2], w.shape[1] * x.shape[2])
        )
    return out


def norm(a):
    # QR avoids catastrophic cancellation in overlaps of nearly equal states.
    r = np.ones((1, 1), complex)
    for x in a:
        z = np.einsum("ij,jpk->ipk", r, x)
        r = np.linalg.qr(z.reshape(-1, x.shape[-1]), mode="r")
    return float(np.linalg.norm(r))


def response(mpo, b, rho, tol=1e-8, cap=8, maxcap=128, steps=200, initial=None):
    if not 0 <= rho < 1:
        raise ValueError("requires externally justified norm bound")
    x = scale(b, 0) if initial is None else initial
    history = []
    for _ in range(steps):
        raw = add(b, apply(mpo, x))
        y, loss = compress(raw, cap)
        # residual of current iterate, bounded using truncation and step norm
        step = norm(add(y, scale(x, -1)))
        bound = (rho * step + loss) / (1 - rho)
        history.append((cap, bound, loss))
        x = y
        if bound <= tol:
            return x, history, True
        if loss > (1 - rho) * tol / 4 and cap < maxcap:
            cap = min(2 * cap, maxcap)
    return x, history, False


I = np.eye(2)
Z = np.diag([1.0, -1.0])
C = np.array([[0.0, 1.0], [0.0, 0.0]])


def jw(n, i, dagger=False):
    return [Z if j < i else (C.T if dagger else C) if j == i else I for j in range(n)]


def term(n, ops):
    a = [I.copy() for _ in range(n)]
    for i, d in ops:
        a = [x @ y for x, y in zip(a, jw(n, i, d))]
    return a


def expectation(a, ops, b=None):
    return inner(a, apply([x.reshape(1, 1, 2, 2) for x in ops], a if b is None else b))


def rdm(a, p, q, tangent=None):
    ops = term(len(a), [(i, True) for i in p] + [(i, False) for i in reversed(q)])
    if tangent is None:
        return expectation(a, ops)
    return expectation(tangent, ops, a) + expectation(a, ops, tangent)


def cumulant2(a, p, q, tangent=None):
    i, j = p
    k, l = q
    g = lambda x, y: rdm(a, [x], [y])
    d = lambda x, y: rdm(a, [x], [y], tangent)
    if tangent is None:
        return rdm(a, p, q) - g(i, k) * g(j, l) + g(i, l) * g(j, k)
    return (
        rdm(a, p, q, tangent)
        - d(i, k) * g(j, l)
        - g(i, k) * d(j, l)
        + d(i, l) * g(j, k)
        + g(i, l) * d(j, k)
    )


def sum_mpo(terms):
    # terms: list of (coefficient, local operator list); exact direct sum MPO
    n = len(terms[0][1])
    m = len(terms)
    if n == 1:
        return [sum(c * a[0] for c, a in terms).reshape(1, 1, 2, 2)]
    out = [np.stack([c * a[0] for c, a in terms]).reshape(1, m, 2, 2)]
    for i in range(1, n - 1):
        w = np.zeros((m, m, 2, 2), complex)
        for j, (_, a) in enumerate(terms):
            w[j, j] = a[i]
        out.append(w)
    return out + [np.stack([a[-1] for _, a in terms]).reshape(m, 1, 2, 2)]


def ground(mpo, initial, step, cap=8, maxcap=128, tol=1e-7, steps=500):
    """Imaginary-time polynomial iteration; residual is eigenstate diagnostic, not ground proof."""
    x = scale(initial, 1 / norm(initial))
    history = []
    for _ in range(steps):
        hx = apply(mpo, x)
        e = inner(x, hx).real
        r = add(hx, scale(x, -e))
        res = norm(r)
        history.append((e, res, cap))
        if res <= tol:
            return x, history, True
        y, loss = compress(add(x, scale(r, -step)), cap)
        if loss > step * tol / 4 and cap < maxcap:
            cap = min(maxcap, 2 * cap)
        x = scale(y, 1 / norm(y))
    return x, history, False
