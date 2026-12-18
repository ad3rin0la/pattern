"""Nonperiodic memory-augmented PERCCCANN in eV and angstrom."""
import torch
from torch import nn

from .hyperspherical import casimir, _radial_coupling
from .mlip import PERCCCANN, PERCMLIP


class HyperangularBank(nn.Module):
    """Equal-weight Jacobi invariants and negative angular Laplacian.

    The pair identity R² = sum_{i<j} r_ij²/N² avoids constructing a Jacobi
    matrix per step. Zonal projection is deliberately incomplete.
    """

    def __init__(self, kmax):
        super().__init__()
        if not isinstance(kmax, int) or kmax < 2 or kmax % 2:
            raise ValueError("Expected positive even kmax")
        self.orders = tuple(range(2, kmax + 1, 2))

    def forward(self, s, n):
        radius2 = s.sum() / (n*n)
        if radius2 <= 0:
            raise ValueError("Undefined hyperangles at total coincidence")
        d = 3*(n-1)
        u = s/(2*n*radius2)
        harmonics = torch.stack([
            _radial_coupling(u, 1-u, 3, d-3, 0, 0, k//2).mean()
            if n > 2 else radius2*0 for k in self.orders])
        eigenvalues = s.new_tensor([casimir(d, k) for k in self.orders])
        return radius2.sqrt(), harmonics, harmonics * eigenvalues


class MemoryCCANN(PERCCCANN):
    """Native CCANN plus a species-conditioned, global operator residual.

    Move the model, atomic numbers and coordinates to the same device.
    Pass an explicit matched reference and invariant score to adaptive().
    """

    def __init__(self, memory, *, kmax=4, **options):
        super().__init__(**options)
        self.memory = memory
        self.angular = HyperangularBank(kmax)
        n = len(memory.basis.centers)
        self.species = nn.Embedding(119, n)
        self.spectral = nn.Linear(1 + kmax//2, n, bias=False)
        self.to(device=memory.basis.centers.device)
        if memory.basis.centers.dtype == torch.double:
            self.double()

    def residual(self, z, r):
        if len(z) == 1:
            return r.sum()*0
        s = self.memory.physical(r)
        i, j = torch.triu_indices(len(z), len(z), 1, device=z.device)
        atom = self.species(z)
        pair = 1 + (atom[i] + atom[j]).tanh()
        b = (pair * self.memory.basis(s)).mean(0)
        radius, _, lap = self.angular(s, len(z))
        context = self.spectral(torch.cat((radius.view(1), lap))).tanh()
        return self.memory._energy(b * (1 + context), len(z))

    def _pair_ccann(self, z, r):
        """Batch the default fidelity-zero pair plan without Python cell loops."""
        if (z.ndim != 1 or not len(z) or z.dtype != torch.long
                or r.shape != (len(z), 3) or ((z < 1) | (z > 118)).any()):
            raise ValueError("Invalid atomic numbers or coordinates")
        h = self.atoms(z) + self.fidelity.weight[0] + self.context.bias
        if len(z) == 1:
            return self.atomic(h).sum() + r.sum()*0
        ij = torch.triu_indices(len(z), len(z), 1, device=z.device)
        i, j = ij
        s = (r[i]-r[j]).square().sum(-1)
        t = ((s-self.r_on**2)/(self.r_off**2-self.r_on**2)).clamp(0, 1)
        w = (1-t**3*(10-15*t+6*t*t)).to(h.dtype)
        geo = self.geometry(torch.stack((s, s.square()), -1).to(h.dtype))
        v = (h[i]+h[j])*.5 + self.kinds.weight[0] + geo
        src = ij.T.reshape(-1)
        dst = torch.arange(len(s), device=z.device).repeat_interleave(2)
        maps = h.new_ones((len(src), 1, 1))
        v = v + self.up(h[:, None], src, dst, maps, v[:, None])[:, 0]
        h = h + self.down(v[:, None], dst, src, maps, h[:, None], weights=w[dst])[:, 0]
        experts = torch.cat([expert(v) for expert in self.experts], -1)
        return self.atomic(h).sum() + (w*(self.router(v).softmax(-1)*experts).sum(-1)).sum()

    def predict(self, z, r, *, training=False):
        return self.energy_forces(z, r, None, create_graph=training)

    def forward(self, z, positions, cells=None, **kwargs):
        if kwargs.get('cell') is not None:
            raise ValueError("Global memory requires nonperiodic coordinates")
        if cells is None:
            if kwargs:
                raise ValueError("Supply explicit cells for nondefault CCANN options")
            base = self._pair_ccann(z, positions)
        else:
            base = super().forward(z, positions, cells, **kwargs)
        return base + self.residual(z, positions)

    def correlated(self, score, *, ms=0, **options):
        """Use analytical full-capacity forces and trajectory-local DNC restarts."""
        from .memory_dmrg import MemoryDMRG
        return self.adaptive(score, reference=MemoryDMRG(self.memory, ms, **options))

    def adaptive(self, score, *, reference=None, ms=0, **solver):
        """Smooth total-energy replacement including the score derivative."""
        if reference is None:
            from .spin_teacher import SpinTeacher
            reference = SpinTeacher(ms, **solver)
        elif solver:
            raise ValueError("Set solver options on the custom reference")
        def teacher(z, r):
            energy, force = reference(z.cpu(), r.detach().cpu().double())
            return energy.to(r), force.to(r)
        return PERCMLIP(self, reference=teacher, score=score)
