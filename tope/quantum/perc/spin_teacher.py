"""Fixed N_alpha-N_beta DMRG labels in orthogonalized AO basis."""
import torch
from tope.quantum.perc.dmrg_teacher import DMRGTeacher
from tope.quantum.perc.mlip import BOHR_PER_ANGSTROM, EV_PER_HARTREE
from tope.quantum.perc.integrals import molecular_integrals
from tope.quantum.perc.correlated import ao_to_mo, molecular_terms, sector_dmrg


class SpinTeacher(DMRGTeacher):
    def __init__(self, ms, **kwargs):
        super().__init__(**kwargs)
        self.ms = ms

    def energy(self, z, r):
        ints = molecular_integrals(z.tolist(), r.detach().cpu().double()*BOHR_PER_ANGSTROM)
        n = ints.electrons
        m = len(ints.core)
        if self.ms < 0 or (n-self.ms)%2 or self.ms > min(n,2*m-n):
            raise ValueError("invalid twice-Ms")
        w, u = torch.linalg.eigh(ints.overlap)
        h, eri = ao_to_mo(ints.core, ints.eri, (u/w.sqrt())@u.T)
        occ = [int(i<(n+s*self.ms)//2) for i in range(m) for s in (1,-1)]
        e, _, hist = sector_dmrg(molecular_terms(h, eri), occ, **self.options)
        if not abs(hist[-1]-hist[-2]) < 1e-9:
            raise RuntimeError("DMRG did not converge")
        return (float(e)+float(ints.constant))*EV_PER_HARTREE
