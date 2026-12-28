"""Reference predictors in a common orthonormal basis. Run this file for the
four-site Hubbard benchmark. Energy units are the nearest-neighbor hopping.
"""
import numpy as np


def chord_weight(a, b, t, geodesic=False):
    """Second vertex weight in the Klein ball, optionally at constant speed."""
    a, b = np.atleast_1d(a, b)
    if a.shape != b.shape or a.ndim != 1 or not 0 <= t <= 1:
        raise ValueError("Expected matching vectors and t in [0,1]")
    radii = np.linalg.norm([a, b], axis=1)
    if not np.all(radii < 1):
        raise ValueError("Mixed states must lie inside the open ball")
    g, h = 1 / np.sqrt(1 - radii**2)
    u, v = 1 - t, t
    if geodesic:
        d = np.arccosh(max(1., g*h*(1 - a @ b)))
        if d > 1e-8:
            u, v = np.sinh(u*d), np.sinh(v*d)
    return v*h / (u*g + v*h)


def align(previous, current):
    """Choose the phase giving real positive overlap."""
    s = np.vdot(previous, current)
    if abs(s) < 1e-14:
        raise ValueError("Overlap too small for phase alignment")
    return current * (s.conjugate() / abs(s))


def _hermitian(matrix):
    a = np.asarray(matrix)
    if (a.ndim != 2 or not a.size or a.shape[0] != a.shape[1]
            or not np.isfinite(a).all()
            or not np.allclose(a, a.conj().T, atol=1e-11, rtol=1e-10)):
        raise ValueError("Expected a finite Hermitian matrix")
    return (a + a.conj().T) / 2


def generalized_ground(h, g, rtol=1e-12):
    """Lowest energy and unit G-norm column factor on retained Gram support.

    H and G must come from the same references. rtol acts on Gram eigenvalues.
    """
    h, g = _hermitian(h), _hermitian(g)
    if h.shape != g.shape or not 0 <= rtol < 1:
        raise ValueError("Incompatible matrices or invalid cutoff")
    d, u = np.linalg.eigh(g)
    if d[-1] <= 0 or d[0] < -1e-12 * d[-1]:
        raise ValueError("Expected a nonzero PSD metric")
    keep = d > rtol * d[-1]
    x = u[:, keep] / np.sqrt(d[keep])
    e, v = np.linalg.eigh(x.conj().T @ h @ x)
    return e[0], x @ v[:, :1]


def factor_energy(f, h, g):
    """Energy and Wirtinger derivative dE/dF* for W = F F† and Gram metric G.

    Each column is a coherent expansion. Concatenate columns to add independent
    contributions in a shared reference frame. G must be a physical Gram matrix.
    """
    h, g = _hermitian(h), _hermitian(g)
    f = np.asarray(f)
    if f.ndim != 2 or h.shape != g.shape or len(f) != len(g):
        raise ValueError("Incompatible factor or metric")
    hf, gf = h @ f, g @ f
    z = np.vdot(f, gf).real
    if not np.isfinite(z) or z <= 0:
        raise ValueError("Invalid physical trace")
    e = np.vdot(f, hf).real / z
    return e, (hf - e * gf) / z


def lift(r, mass=1.):
    """Add these mixed-state messages in a common frame before projection."""
    r = np.atleast_1d(r)
    if (r.ndim != 1 or not np.isrealobj(r) or not np.linalg.norm(r) < 1
            or not np.isfinite(mass) or mass <= 0):
        raise ValueError("Expected an interior vector and positive finite mass")
    return mass * np.r_[1., r] / np.sqrt(1 - r @ r)


def project(message):
    """Recover a Bloch coordinate from a nonzero future causal message."""
    x = np.asarray(message)
    if (x.ndim != 1 or x.size < 2 or not np.isrealobj(x)
            or not np.isfinite(x).all() or x[0] <= 0
            or np.linalg.norm(x[1:]) > x[0] * (1 + 1e-14)):
        raise ValueError("Invalid causal message")
    return x[1:] / x[0]


def boost(message, u):
    """Linear filter up to a common scalar. Preserves additive aggregation."""
    project(message)
    x = np.asarray(message)
    a = lift(u)
    if a.shape != x.shape:
        raise ValueError("Filter dimension mismatch")
    dot = a[1:] @ x[1:]
    return np.r_[a[0]*x[0] + dot, x[1:] + a[1:]*(x[0] + dot/(1 + a[0]))]


def continue_state(columns, apply_h, rtol=1e-10):
    """Lowest Ritz pair and full residual norm. apply_h accepts column blocks."""
    if not 0 <= rtol < 1:
        raise ValueError("Invalid relative singular-value cutoff")
    q, s, _ = np.linalg.svd(columns, full_matrices=False)
    if not s.size or s[0] == 0:
        raise ValueError("Empty reference span")
    q = q[:, s > rtol*s[0]]
    hq = apply_h(q)
    projected = q.conj().T @ hq
    e, factor = generalized_ground(projected, q.conj().T @ q)
    c = factor[:, 0]
    state = q @ c
    return e, state, np.linalg.norm(hq @ c - e*state)


def hubbard_chain():
    """Four-site half-filled Hubbard model and end-bias operator."""
    basis = [i for i in range(256) if bin(i % 16).count("1") ==
             bin(i >> 4).count("1") == 2]
    base = np.diag([4. * bin((x >> 4) & x).count("1") for x in basis])
    bias = np.diag([3*sum(((x >> i) & 1) - ((x >> (i+3)) & 1)
                          for i in (0, 4)) for x in basis])
    for j, x in enumerate(basis):
        for i in (0, 1, 2, 4, 5, 6):
            if ((x >> i) & 3) in (1, 2):
                base[j, basis.index(x ^ (3 << i))] = -1
    return base, bias, basis


def benchmark():
    """Compare held-out interpolation and causal one-step predictions.

    Exact previous states reset the history at each step. The mixed-state
    coordinate is twice the first spin-orbital occupation minus one.
    """
    base, bias, basis = hubbard_chain()
    nodes = [-100, -50, 20, 100]
    states = {}
    results = {}

    def bloch(v):
        return 2 * (abs(v)**2 @ (np.asarray(basis) % 2)) - 1

    for i in range(-100, 101):
        v = np.linalg.eigh(base + (i/100)*bias)[1][:, 0]
        states[i] = align(states[i-1], v) if states else v

    for i, v in states.items():
        h = base + (i/100)*bias

        def score(name, trial):
            w = trial / np.linalg.norm(trial)
            results.setdefault(name, []).append(
                [w @ h @ w - v @ h @ v, 1 - abs(w @ v)**2])

        if i >= -98:
            x, y = states[i-2], states[i-1]
            score("past/previous", y)
            score("past/linear", 2*y-x)
            score("past/ritz", continue_state(np.column_stack((x, y)), h.dot)[1])
        if i in nodes:
            continue
        j = np.searchsorted(nodes, i)
        left, right = nodes[j-1:j+1]
        x, y = states[left], states[right]
        t = (i-left)/(right-left)
        score("between/linear", (1-t)*x+t*y)
        score("between/ritz", continue_state(np.column_stack((x, y)), h.dot)[1])
        for name, p in [
            ("probability", t),
            ("gyro", chord_weight(bloch(x), bloch(y), t)),
            ("geodesic", chord_weight(bloch(x), bloch(y), t, True)),
        ]:
            score("between/"+name, np.sqrt(1-p)*x + np.sqrt(p)*y)
    return {name: (len(rows), *np.mean(rows, axis=0)) for name, rows in results.items()}


if __name__ == "__main__":
    print("method count mean_energy_error mean_infidelity")
    for key, (count, error, infidelity) in benchmark().items():
        print(f"{key} {count} {error:.9g} {infidelity:.9g}")
