"""Finite neutral TGPT prototype. Energies in eV, positions in angstrom."""
import math

import torch
from torch import nn

from .gyrosimplex import gyro_sum, project


class TGPT(nn.Module):
    """Shared atomic library with a scalar readout and optional two-state blocks.

    atoms maps Z to an isolated reference energy. All other parameters need
    calibration. Block labels are user-defined independent spin sectors.
    """

    def __init__(self, atoms, *, cutoff=4., sectors=1, radial_only=False, channels=10):
        super().__init__()
        if not atoms or any(type(k) is not int or k < 1 for k in atoms):
            raise ValueError("positive integer atomic numbers required")
        if not math.isfinite(cutoff) or cutoff <= 0 or sectors < 1:
            raise ValueError("invalid cutoff or sector count")
        keys = sorted(atoms)
        self.register_buffer("elements", torch.tensor(keys))
        self.register_buffer("reference", torch.tensor([atoms[k] for k in keys],
                                                       dtype=torch.double))
        if not self.reference.isfinite().all():
            raise ValueError("nonfinite atomic energy")
        if channels < 1:
            raise ValueError("positive radial channel count required")
        self.register_buffer("centers", torch.linspace(.5, 2.6, channels, dtype=torch.double))
        self.cutoff, self.radial_only = cutoff, radial_only
        self.library = nn.Parameter(torch.randn(len(keys), 6, dtype=torch.double)*.1)
        width = channels if radial_only else channels + 10
        self.readout = nn.Parameter(torch.zeros(width, dtype=torch.double))
        self.blocks = nn.Parameter(torch.zeros(sectors, 3, width, dtype=torch.double))

    def describe(self, z, x):
        if (z.ndim != 1 or z.dtype != torch.long or not len(z)
                or x.shape != (len(z), 3) or not x.isfinite().all()):
            raise ValueError("expected integer Z and finite N by 3 positions")
        match = z[:, None] == self.elements
        if not match.any(1).all():
            raise ValueError("missing atomic reference")
        ids = match.long().argmax(1)
        base = self.reference[ids].sum()
        n = len(z)
        eye = torch.eye(n, device=x.device, dtype=x.dtype)
        delta = x[None] - x[:, None]
        d = (delta.square().sum(-1) + eye).sqrt()
        if (d < 1e-6).any():
            raise ValueError("coincident nuclei")
        t = (d/self.cutoff).clamp(max=1)
        gate = (1-eye)*(1-t)**3*(1+3*t+6*t*t)
        radial = (gate[..., None]*torch.exp(-9*(d[..., None]-self.centers)**2)).sum((0, 1))/2
        if self.radial_only:
            return base, radial, {}
        a = self.library[ids]
        strength = torch.sigmoid(a[:, 0])
        w = gate*torch.exp(-d)*strength[:, None]*strength[None, :]
        degree = w.sum(1)
        order = w/(1 + degree[:, None] + degree[None, :] - 2*w)
        vertices = .5*a[:, 1:4].tanh()
        state = project(gyro_sum(vertices.expand(n, -1, -1), eye+order))
        vector = (order[..., None]*delta/d[..., None]).sum(1)
        # Elementary symmetric polynomials select distinct neighbor pairs/triples.
        p, p2, p3 = (order.pow(k).sum(1) for k in (1, 2, 3))
        tri = (p*p-p2)/2
        tetra = (p**3-3*p*p2+2*p3)/6
        # Minimize quadratic edge-transfer energy via its N-site dual.
        lap = torch.diag(degree)-w
        chi = a[:, 4] + degree*a[:, 5]
        q = torch.linalg.solve(eye+lap, -lap@chi)
        kernel = (1-eye)/(1+d*d).sqrt()
        field = ((kernel**3*q[None, :])[..., None]*delta).sum(1)
        extra = torch.stack((
            p.sum()/2, tri.sum(), tetra.sum(), vector.square().sum(),
            (state*p[:, None]).sum(), (state.square()*p[:, None]).sum(),
            .5*q@kernel@q, field.square().sum(),
            (torch.sinc(.25*d)*kernel.square()).sum()/2,
            (torch.sinc(.5*d)*kernel.square()).sum()/2))
        return base+.5*chi@q, torch.cat((radial, extra)), dict(
            charge=q, vector=vector, state=state, order=order, field=field)

    def forward(self, z, x, *, sector=None):
        base, features, _ = self.describe(z, x)
        e = base + self.readout@features
        if sector is None:
            return e
        if not 0 <= sector < len(self.blocks):
            raise ValueError("unknown sector")
        a, b, c = self.blocks[sector]@features
        return torch.stack((e+a, b, b, e+c)).reshape(2, 2)

    @torch.enable_grad()
    def predict(self, z, r, *, training=False):
        x = r if r.requires_grad else r.detach().requires_grad_(True)
        e = self(z, x)
        return e, -torch.autograd.grad(e, x, create_graph=training)[0]

    def loss(self, sample, force_weight=1.):
        z, x, energy, forces = sample
        e, f = self.predict(z, x, training=True)
        return ((e-energy)/len(z)).square()+force_weight*(f-forces).square().mean()
