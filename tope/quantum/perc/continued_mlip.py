"""Small neutral H/He corrections in the lowest absolute spin-projection sector."""
from functools import lru_cache
from itertools import combinations

import numpy as np
import torch

from .angular import load_angular
from .integrals import molecular_integrals
from .mlip import BOHR_PER_ANGSTROM, EV_PER_HARTREE, PERCMLIP
from .state_continuation import continue_state


@lru_cache(maxsize=5)
def _excitations(z):
    # Spin-summed excitation matrices from benchmarks/perc_angular/angular_reference.
    n = len(z)
    ms = sum(z) % 2
    basis=[a+b for a in combinations(range(n),(sum(z)+ms)//2)
           for b in combinations(range(n,2*n),(sum(z)-ms)//2)]
    E=np.zeros((n,n,len(basis),len(basis)))
    for j,occ in enumerate(basis):
        for k,q in enumerate(occ):
            rest=occ[:k]+occ[k+1:]
            for p in range(n):
                t=p+n*(q//n)
                if t not in rest:
                    i=basis.index(tuple(sorted(rest+(t,))))
                    E[p,q%n,i,j]+=(-1)**(k+sum(v<t for v in rest))
    return E


def _sector(z, x):
    ints = molecular_integrals(z, x * BOHR_PER_ANGSTROM)
    w, u = np.linalg.eigh(ints.overlap.numpy())
    if w.min() < 1e-9:
        raise ValueError("ill-conditioned orbital frame")
    # Symmetric orthogonalization keeps orbital labels continuous across steps.
    c = (u / np.sqrt(w)) @ u.T
    h = c.T @ ints.core.numpy() @ c
    g = np.einsum("abcd,ap,bq,cr,ds->pqrs", ints.eri.numpy(), c,c,c,c, optimize=True)
    E = _excitations(z)
    H=np.einsum("pq,pqij->ij",h-.5*np.einsum("pqqs->ps",g),E)
    H+=.5*np.einsum("pqrs,pqik,rskj->ij",g,E,E,optimize=True)
    return (H + H.T) / 2, float(ints.constant)


class ContinuedFCI:
    """Reuse the numerical force stencil. Keep one instance per trajectory."""

    def __init__(self, step=1e-4):
        if not 0 < step < 1:
            raise ValueError("invalid difference step")
        self.step = step
        self.full_solves = self.reused = 0
        self.anchor = None
        self.species = None

    def ground(self, h):
        if self.anchor is not None:
            previous, second, v = self.anchor
            # Weyl gives a lower bound on the current second eigenvalue.
            lower = second - np.linalg.norm(h - previous)
            columns = [v]
            for _ in range(min(5, len(h)-1)):
                e, state, residual = continue_state(np.column_stack(columns), h.dot)
                gap = lower - e
                # Temple bound in Hartree. Reject even exact excited states.
                if gap > 1e-10 and residual**2 <= 1e-13 * gap:
                    self.reused += 1
                    return e
                if gap <= 0 or residual < 1e-14:
                    break
                columns.append((h @ state - e*state) / residual)
        values, vectors = np.linalg.eigh(h)
        self.full_solves += 1
        self.anchor = (h.copy(), values[1], vectors[:, 0]) if len(h)>1 else None
        return values[0]

    def __call__(self, z, r):
        # Translation invariance determines the first force without extra solves.
        x = r.detach().cpu().double()
        energy = self.energy(z, x)
        forces = torch.empty_like(x)
        for i in range(1, len(x)):
            for axis in range(3):
                delta = torch.zeros_like(x)
                delta[i, axis] = self.step
                forces[i, axis] = (
                    self.energy(z, x - delta) - self.energy(z, x + delta)
                ) / (2 * self.step)
        forces[0] = -forces[1:].sum(0)
        return r.new_tensor(energy), forces.to(r)

    def energy(self, z, r):
        species = _species(z)
        if self.species != species:
            self.species, self.anchor = species, None
        h, constant = _sector(species, r.detach().cpu().double().numpy())
        return (self.ground(h) + constant) * EV_PER_HARTREE


def _species(z):
    species = tuple(z.tolist())
    if z.dtype != torch.long or tuple(sorted(species)) not in _FAMILIES:
        raise ValueError("expected neutral H2, H3, H4, HHe or He2")
    return species


_FAMILIES = {(1,1): "hh", (1,2): "heh", (2,2): "hehe",
             (1,1,1): "bend", (1,1,1,1): "skew"}


def continued_angular(directory, *, start, stop):
    """Blend over calibrated committee energy radius in eV per atom."""
    if not 0 <= start < stop < np.inf:
        raise ValueError("expected finite 0 <= start < stop")
    committee = load_angular(directory)

    def score(z, x):
        family = _FAMILIES[tuple(sorted(_species(z)))]
        if x.dtype != torch.double or z.device != x.device or x.device.type != "cpu":
            raise ValueError("expected CPU float64 positions and CPU atomic numbers")
        energies = torch.stack([m(z[None], x[None])[0] for m in committee.members])
        radius = committee.calibration[family] * (energies.std()/len(z) + .01)
        return (radius - start) / (stop - start)

    return PERCMLIP(committee, reference=ContinuedFCI(), score=score)
