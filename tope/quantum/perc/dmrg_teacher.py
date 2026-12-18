"""Small closed-shell CPU reference with fully re-solved numerical forces."""
import torch
from .mlip import PERCEN, BOHR_PER_ANGSTROM, EV_PER_HARTREE
from .integrals import molecular_integrals
from .electronic import rhf
from .correlated import ao_to_mo, molecular_terms, sector_dmrg


class DMRGTeacher(PERCEN):
    def __init__(self, bond_dim=32, sweeps=8, step=1e-4):
        if not 0 < step < 1 or sweeps < 2 or bond_dim < 1:
            raise ValueError("invalid DMRG controls")
        self.step, self.options = step, dict(bond_dim=bond_dim, sweeps=sweeps)

    def energy(self, z, r):
        ints = molecular_integrals(z.tolist(), r.detach().cpu().double().numpy()*BOHR_PER_ANGSTROM)
        n = ints.electrons
        if n % 2 or len(ints.core) < 2:
            raise ValueError("requires even electron count and at least two orbitals")
        ref = rhf(ints.core, ints.eri, ints.overlap, n, constant=ints.constant)
        h, eri = ao_to_mo(ints.core, ints.eri, ref.orbitals)
        occ = [1]*n + [0]*(2*len(h)-n)
        e, _, history = sector_dmrg(molecular_terms(h, eri), occ, **self.options)
        if not abs(history[-1]-history[-2]) < 1e-9:
            raise RuntimeError("DMRG sweep energy did not converge")
        return (float(e)+float(ints.constant))*EV_PER_HARTREE

    def __call__(self, z, r):
        x = r.detach().cpu().double()
        e = self.energy(z, x)
        forces = torch.empty_like(x)
        for i in range(len(x)):
            for j in range(3):
                d = torch.zeros_like(x)
                d[i,j] = self.step
                forces[i,j] = (self.energy(z, x-d)-self.energy(z, x+d))/(2*self.step)
        return r.new_tensor(e), forces.to(r)
