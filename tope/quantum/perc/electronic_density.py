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
        only selected pair channels contribute, avoiding a full pair sweep.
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
            for (p, q, r, s), value, connected in self.entries():
                # Canonical pair orientation avoids cancelling imaginary parts
                # when multiple orbitals belong to the same atom.
                pair[p] = pair[p] + (value + connected)*w[q]*w[r]*w[s]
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
