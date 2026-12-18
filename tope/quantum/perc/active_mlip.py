"""Closed-shell frontier active spaces in eV and angstrom."""
import torch
from .integrals import molecular_integrals
from .electronic import rhf
from .correlated import ao_to_mo, molecular_terms, sector_dmrg
from .mlip import BOHR_PER_ANGSTROM, EV_PER_HARTREE


def active_integrals(z, x, pairs=1, backend="python"):
    ints = molecular_integrals(z, x*BOHR_PER_ANGSTROM, backend=backend)
    n = ints.electrons
    core, end = n//2 - pairs, n//2 + pairs
    if n % 2 or pairs < 1 or core < 0 or end > len(ints.core):
        raise ValueError("need a closed shell and enough frontier orbitals")
    scf = rhf(ints.core, ints.eri, ints.overlap, n)
    eps = scf.orbital_energies
    for i in (core, end):
        if 0 < i < len(eps) and eps[i]-eps[i-1] < 1e-6:
            raise ValueError("degenerate active-space boundary")
    c = scf.orbitals[:, :end]
    c = c * c[c.abs().argmax(0), torch.arange(end)].sign()
    h, g = ao_to_mo(ints.core, ints.eri, c)
    frozen = 2*g[:, :, :core, :core].diagonal(dim1=2, dim2=3).sum(-1)
    frozen -= g[:, :core, :core, :].diagonal(dim1=1, dim2=2).sum(-1)
    offset = ints.constant + (2*h + frozen)[:core,:core].trace()
    return (h+frozen)[core:,core:], g[core:,core:,core:,core:], offset


class ActiveDMRG:
    """One cache per trajectory. Rebuild at large steps and audit periodically."""
    def __init__(self, pairs=1, bond_dim=32, sweeps=8, backend="python", audit=20):
        if min(pairs, bond_dim, audit)<1 or sweeps<2:
            raise ValueError("invalid active solver controls")
        self.pairs, self.backend, self.audit = pairs, backend, audit
        self.options = dict(bond_dim=bond_dim, sweeps=sweeps)
        self.cache = {}
        self.last = None
        self.warm = self.cold = 0

    def energy(self, z, x):
        if x.dtype != torch.double or x.device.type != "cpu" or z.dtype != torch.long:
            raise ValueError("expected float64 CPU coordinates and integer species")
        key = tuple(z.tolist())
        h,g,offset = active_integrals(key, x.detach(), self.pairs, self.backend)
        terms = molecular_terms(h,g)
        occ = [1,1]*self.pairs + [0,0]*self.pairs
        if (self.last is None or key != self.last[0] or
                (x-self.last[1]).abs().max() > .05 or
                (self.warm+self.cold) % self.audit == 0):
            self.cache.clear()
        for attempt in range(2):
            warm = bool(self.cache)
            self.warm += int(warm)
            self.cold += int(not warm)
            e, _, hist = sector_dmrg(terms, occ, restart=self.cache, **self.options)
            if torch.isfinite(e) and abs(hist[-1]-hist[-2]) < 1e-9:
                self.last = key, x.detach().clone()
                return float((e+offset)*EV_PER_HARTREE)
            self.cache.clear()
            if not warm:
                break
        raise RuntimeError("active DMRG failed to converge")

    def __call__(self, z, x):
        e = self.energy(z,x)
        f = torch.zeros_like(x)
        for i in range(1,len(x)):
            for k in range(3):
                dx = torch.zeros_like(x)
                dx[i,k] = 1e-4
                f[i,k] = (self.energy(z,x-dx)-self.energy(z,x+dx))/2e-4
        f[0] = -f[1:].sum(0)
        return x.new_tensor(e), f
