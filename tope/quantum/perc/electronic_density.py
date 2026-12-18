"""Matrix-free two-particle densities in an ordered spin-orbital frame."""
from dataclasses import dataclass
from itertools import combinations
import torch
from .electron_nuclear import TensorTrain, inner


def _parts(z):
    return (z.real, z.imag if z.is_complex() else torch.zeros_like(z))


@dataclass(frozen=True)
class ElectronicDensity:
    """Normalized EN state and gamma. Pair elements use <p† q† s r>."""
    gamma: torch.Tensor
    state: TensorTrain
    sites: tuple
    weight: torch.Tensor
    probes: tuple

    def _pair(self, p, q):
        return _remove(_remove(self.state, self.sites, p), self.sites, q)

    def element(self, p, q, r, s, *, connected=False):
        """One exact entry, retaining gradients and complex phase."""
        if any(i < 0 or i >= len(self.sites) for i in (p, q, r, s)):
            raise IndexError('orbital outside active space')
        g = self.gamma
        if p == q or r == s:
            return g[0, 0] * 0
        value = inner(self._pair(p, q), self._pair(r, s)) / self.weight
        if connected:
            value = value - g[p, r]*g[q, s] + g[p, s]*g[q, r]
        return value

    def pair_action(self, weights, *, connected=False):
        """Apply Gamma or lambda to weights[r,s] for r<s, returning a skew matrix.

        The lower triangle and diagonal of weights are ignored. No conjugation
        of the input. Decompose by rows without numerical rank truncation.
        """
        m = len(self.sites)
        if weights.shape != (m, m):
            raise ValueError('expected square orbital weights')
        return self.factor_action(torch.eye(m, device=weights.device,
                                            dtype=weights.dtype)[:-1],
                                  weights.triu(1)[:-1], connected=connected)

    def factor_action(self, left, right, *, connected=False):
        """Apply to sum_k left[k] wedge right[k] in O(K M²) train overlaps."""
        m = len(self.sites)
        if left.ndim != 2 or left.shape != right.shape or left.shape[1] != m:
            raise ValueError('expected matching K by M factors')
        dtype = torch.promote_types(self.gamma.dtype, torch.promote_types(left.dtype, right.dtype))
        g = self.gamma.to(dtype)
        if not torch.isfinite(left).all() or not torch.isfinite(right).all():
            raise ValueError('nonfinite pair weights')
        state = TensorTrain(tuple(a.to(dtype) for a in self.state.cores))
        i, j = torch.triu_indices(m, m, 1, device=g.device)
        out = g*0
        if m == 1 or not len(left):
            return out + (left.to(g).sum()+right.to(g).sum())*0
        for u, v in zip(left.to(g), right.to(g)):
            ket = _linear_remove(_linear_remove(state, self.sites, u), self.sites, v)
            values = torch.stack([
                inner(_remove(_remove(state, self.sites, p), self.sites, q), ket)
                for p, q in combinations(range(m), 2)]) / self.weight
            if connected:
                a, b = g @ u, g @ v
                values = values - a[i]*b[j] + b[i]*a[j]
            out = out.index_put((i, j), values, accumulate=True)
        return out - out.T

    def entries(self):
        """Stream independent complex entries of Gamma and lambda."""
        g = self.gamma
        pairs = list(combinations(range(len(self.sites)), 2))
        for i, (p, q) in enumerate(pairs):
            left = self._pair(p, q)
            for j in range(i, len(pairs)):
                r, s = pairs[j]
                right = left if j == i else self._pair(r, s)
                value = inner(left, right) / self.weight
                yield (p, q, r, s), value, value - g[p, r]*g[q, s] + g[p, s]*g[q, r]

    @property
    def Gamma(self):
        """Explicit dense compatibility export only."""
        m = len(self.sites)
        out = (self.gamma[0, 0]*0).expand(m, m, m, m).clone()
        for (p, q, r, s), v, _ in self.entries():
            for a, b, c, d, z in ((p, q, r, s, v), (r, s, p, q, v.conj())):
                out[a,b,c,d] = out[b,a,d,c] = z
                out[b,a,c,d] = out[a,b,d,c] = -z
        return out

    @property
    def cumulant(self):
        direct = torch.einsum('pr,qs->pqrs', self.gamma, self.gamma)
        return self.Gamma - direct + direct.transpose(2, 3)

    def probe_values(self):
        """Distinct real/imaginary slots, never pooled across probes."""
        values = []
        for idx in self.probes:
            if len(idx) == 2:
                values.extend(_parts(self.gamma[idx]))
            else:
                v = self.element(*idx)
                p, q, r, s = idx
                g = self.gamma
                values.extend(_parts(v))
                values.extend(_parts(v - g[p,r]*g[q,s] + g[p,s]*g[q,r]))
        return torch.stack(values) if values else self.gamma.real.new_empty(0)

    def features(self):
        """Population plus two complex projections. With explicit probes,
        only selected pair channels contribute. Otherwise project all pairs.
        """
        g = self.gamma
        m = len(self.sites)
        pop = g.diagonal().real
        w = torch.arange(1, m+1, dtype=pop.dtype, device=g.device) / m
        one = (g - g.diagonal().diag()) @ w.to(g.dtype)
        pair = [g[0, 0]*0 for _ in range(m)]
        if self.probes:
            for idx in self.probes:
                if len(idx) == 4:
                    pair[idx[0]] = pair[idx[0]] + self.element(*idx, connected=True)
        else:
            # Contract the ket pair against u wedge v once. Each bra
            # pair needs one overlap, including all ket pairs coherently.
            u, v = w.to(g.dtype), w.square().to(g.dtype)
            projected = self.factor_action(u[None], v[None])
            gu, gv = g @ u, g @ v
            direct = torch.outer(gu, gv) - torch.outer(gv, gu)
            pair = (2*projected - direct).triu(1) @ u
            return torch.stack((pop, *_parts(one), *_parts(pair)), dim=1)
        return torch.stack((pop, *_parts(one), *_parts(torch.stack(pair))), dim=1)


def _remove(x, sites, p):
    cores = list(x.cores)
    for i in sites[:p]:
        a = cores[i]
        cores[i] = torch.stack((a[:, 0], -a[:, 1]), 1)
    a = cores[sites[p]][:, 1]
    cores[sites[p]] = torch.stack((a, torch.zeros_like(a)), 1)
    return TensorTrain(tuple(cores))


def electronic_density(state: TensorTrain, orbital_sites, *, probes=()):
    """List every binary electronic site in train order. Other modes are
    spectators. Keep the input train immutable while using the result.
    """
    sites = tuple(orbital_sites)
    if (not sites or sites != tuple(sorted(set(sites))) or
            any(i < 0 or i >= len(state.cores) or state.shape[i] != 2 for i in sites)):
        raise ValueError('expected ordered distinct binary electronic sites')
    probes = tuple(tuple(idx) for idx in probes)
    if any(len(idx) not in (2, 4) or any(not isinstance(i, int) or
           not 0 <= i < len(sites) for i in idx) for idx in probes):
        raise ValueError('invalid orbital probe')
    weight = inner(state, state).real
    if not torch.isfinite(weight) or weight <= 0:
        raise ValueError('invalid state norm')
    singles = [_remove(state, sites, p) for p in range(len(sites))]
    gamma = torch.stack([torch.stack([inner(x, y) for y in singles])
                         for x in singles]) / weight
    return ElectronicDensity(gamma, state, sites, weight, probes)


def _linear_remove(state, sites, weights):
    """Apply sum_i weights[i] a_i with a two-state Jordan-Wigner MPO."""
    positions = {site: p for p, site in enumerate(sites)}
    cores = []
    for i, a in enumerate(state.cores):
        zero = torch.zeros_like(a)
        parity, action = a, zero
        if i in positions:
            parity = torch.stack((a[:, 0], -a[:, 1]), 1)
            action = weights[positions[i]] * torch.stack((a[:, 1], zero[:, 1]), 1)
        # Paths propagate parity until exactly one annihilation, then identity.
        top = torch.cat((parity, action), 2)
        bottom = torch.cat((zero, a), 2)
        core = top if i == 0 else torch.cat((top, bottom), 0)
        if i == len(state.cores)-1:
            core = core[:, :, a.shape[2]:]
        cores.append(core)
    return TensorTrain(tuple(cores))


def electronic_distance2(x, y, sites):
    """Squared Hilbert-Schmidt distance between normalized electronic states.

    Trace out spectators via a two-copy swap. No determinant expansion.
    """
    sites = set(sites)
    if x.shape != y.shape or not sites or not sites <= set(range(len(x.cores))):
        raise ValueError('incompatible electronic charts')
    dtype = torch.promote_types(x.cores[0].dtype, y.cores[0].dtype)
    device = x.cores[0].device
    def convert(t):
        return TensorTrain(tuple(a.to(device=device, dtype=dtype) for a in t.cores))
    x, y = convert(x), convert(y)
    nx, ny = inner(x, x).real, inner(y, y).real
    if not torch.isfinite(nx*ny) or nx <= 0 or ny <= 0:
        raise ValueError('invalid train norm')
    if len(sites) == len(x.cores):
        return (2 - 2*inner(x, y).abs().square()/(nx*ny)).clamp_min(0)

    def swap(a, b):
        env = nx.new_ones((1,)*4, dtype=dtype)
        for i, (u, v) in enumerate(zip(a.cores, b.cores)):
            pattern = ('abcd,api,bqj,cqk,dpl->ijkl' if i in sites else
                       'abcd,api,bpj,cqk,dql->ijkl')
            env = torch.einsum(pattern, env, u, u.conj(), v, v.conj())
        return env.squeeze().real

    return (swap(x, x)/nx.square() + swap(y, y)/ny.square()
            - 2*swap(x, y)/(nx*ny)).clamp_min(0)


class ElectronicAtlas:
    """Growing, ordered electronic references for a single orbital chart."""

    def __init__(self, sites, tolerance2=1e-10):
        self.sites = tuple(sites)
        if not 0 <= tolerance2 < float('inf'):
            raise ValueError('invalid squared distance tolerance')
        self.tolerance2 = tolerance2
        self._states = []

    def __len__(self):
        return len(self._states)

    def distances(self, state):
        """Evaluate against the current chart without adding a reference."""
        values = [electronic_distance2(state, ref, self.sites) for ref in self._states]
        if not values:
            return state.cores[0].real.new_empty(0)
        result = torch.stack(values)
        if not torch.isfinite(result).all():
            raise ValueError('nonfinite electronic distance')
        return result

    @torch.no_grad()
    def observe(self, state):
        """Return nearest slot and the complete, possibly extended distance row."""
        row = self.distances(state)
        if len(row) and row.min() <= self.tolerance2:
            return int(row.argmin()), row
        if not len(row):
            electronic_distance2(state, state, self.sites)
        self._states.append(TensorTrain(tuple(a.detach().clone() for a in state.cores)))
        return len(self)-1, torch.cat((row, row.new_zeros(1)))
