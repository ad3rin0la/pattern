"""Small full-capacity MPS labels with analytic stationary forces."""
import torch

from ..gyro_dnc import GyroMemory
from .correlated import ao_to_mo, molecular_terms, reduced_density_matrices, sector_dmrg
from .device_gaussian import device_integrals
from .gradients import _lowdin_first_order
from .mlip import BOHR_PER_ANGSTROM, EV_PER_HARTREE, PERCEN


class MemoryDMRG(PERCEN):
    """Trajectory-local spatial MPS cache, independent of dense state slots.

    Neutral STO-3G, fixed ordered atoms, twice spin projection ms, CPU double.
    Cache hits seed a fresh variational solve, never interpolate labels.
    """
    def __init__(self, memory, ms=0, *, capacity=8, sweeps=8, bond_dim=32):
        if (not isinstance(ms, int) or ms < 0 or capacity < 1 or sweeps < 2
                or bond_dim < 1):
            raise ValueError("Invalid sector or solver options")
        self.memory, self.ms = memory, ms
        self.keys = GyroMemory(capacity, len(memory.basis.centers), init_radius=0.).double()
        self.options = dict(sweeps=sweeps, bond_dim=bond_dim, tolerance=1e-10)
        self.slots = {}
        self.clock = self.hits = 0
        self.last_slot = None

    @torch.no_grad()
    def _read(self, z, x):
        pos = x.to(self.memory.basis.centers)
        b = self.memory.features(self.memory.physical(pos)).cpu().double()
        key = self.keys.ball.expmap0(b)
        query = self.keys.ball.expmap0(self.memory.reference.controller(b))
        scores = self.keys.read_weights(query, 1.)
        candidates = [i for i, entry in self.slots.items() if entry[0] == (z, self.ms)]
        slot = max(candidates, key=lambda i: float(scores[i]), default=None)
        return key, slot

    @torch.enable_grad()
    def __call__(self, z, r):
        if z.dtype != torch.long or z.ndim != 1 or not r.is_floating_point():
            raise ValueError("Expected integer atomic numbers and floating positions")
        atoms = tuple(z.tolist())
        x = r.detach().cpu().double().requires_grad_()
        mol = device_integrals(atoms, x*BOHR_PER_ANGSTROM, max_ao=4)
        m, n = len(mol.core), mol.electrons
        if (m < 2 or (n-self.ms)%2 or self.ms > min(n, 2*m-n)
                or self.options['bond_dim'] < 4**(m//2)):
            raise ValueError("Require compatible spin and untruncated MPS capacity")
        h, v = ao_to_mo(mol.core, mol.eri, _lowdin_first_order(mol.overlap, torch.linalg))
        occ = [int(i < (n+s*self.ms)//2) for i in range(m) for s in (1,-1)]
        key, slot = self._read(atoms, x)
        restart = {} if slot is None else dict(self.slots[slot][1])
        e, state, history = sector_dmrg(molecular_terms(h.detach(), v.detach()), occ,
                                        restart=restart, **self.options)
        if not abs(history[-1]-history[-2]) < self.options['tolerance']:
            raise RuntimeError("DMRG did not converge")
        # Gamma[P,R,Q,S] = <P+ R+ S Q>. Retain zero-integral channels.
        one, two = reduced_density_matrices(state)
        d = torch.einsum('paqa->pq', one.reshape(m,2,m,2))
        g = torch.einsum('parbqasb->pqrs', two.reshape(*([m,2]*4)))
        stationary = (h*d).sum() + .5*(v*g).sum()
        if not abs(float(stationary.detach())-float(e)) < 1e-8:
            raise RuntimeError("Inconsistent MPS and density matrix energies")
        total = (stationary + mol.constant)*EV_PER_HARTREE
        force = -torch.autograd.grad(total, x)[0]
        if not torch.isfinite(total) or not torch.isfinite(force).all():
            raise RuntimeError("Nonfinite correlated label")
        self.clock += 1
        self.last_slot = slot
        if slot is not None:
            self.hits += 1
            self.slots[slot] = (*self.slots[slot][:2], self.clock)
        target = (len(self.slots) if len(self.slots) < self.keys.n_slots else
                  min(self.slots, key=lambda i: self.slots[i][2]))
        self.keys.M[target].copy_(key)
        self.slots[target] = ((atoms, self.ms), restart, self.clock)
        return total.detach().to(r), force.to(r)
