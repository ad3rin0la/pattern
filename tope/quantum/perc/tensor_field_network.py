"""Primary learned nonlinear tensor-field potential; EN is offline reference.

Finite atomistic geometry, eV and angstrom. Real 0e + 1o channels; no ERIs,
RDM contractions, or reference solver calls on the evaluation path.
"""
from dataclasses import dataclass
from itertools import product
import math

import torch
from torch import nn
from .field_stationary import field_energy, stationary_field


def field_edges(positions, cutoff, max_neighbors):
    """Cell-list candidates with exact distance check; no dense NxN table.

    Topology is detached. The C2 cutoff in the energy makes insertion/removal
    of an edge at cutoff smooth. CPU discovery cost is reported separately;
    work is near-linear only for bounded occupancy of the bins.
    """
    xyz = positions.detach().cpu().double().tolist()
    bins = {}
    pairs = []
    degree = [0] * len(xyz)
    offsets = tuple(product((-1, 0, 1), repeat=3))
    checked = 0
    for j, p in enumerate(xyz):
        key = tuple(math.floor(x / cutoff) for x in p)
        for off in offsets:
            other = tuple(a + b for a, b in zip(key, off))
            for i in bins.get(other, ()):
                checked += 1
                if sum((a-b)**2 for a, b in zip(p, xyz[i])) < cutoff**2:
                    degree[i] += 1
                    degree[j] += 1
                    if max(degree[i], degree[j]) > max_neighbors:
                        raise ValueError('field neighbor budget exceeded; increase max_neighbors and revalidate model')
                    pairs.append((i, j))
        bins.setdefault(key, []).append(j)
    edges = torch.tensor(pairs, dtype=torch.long, device=positions.device).reshape(-1, 2)
    return edges, checked


@dataclass(frozen=True)
class TensorFieldConfig:
    channels: int = 8
    width: int = 32
    cutoff: float = 6.0
    max_neighbors: int = 128
    radial: int = 8
    coupling: float = 0.5
    nonlinearity: float = 1.0
    iterations: int = 80
    residual_tolerance: float = 1.e-6
    charge: int = 0
    spin: int = 0  # 2*M_S; a fixed supervised state, not a spin eigenstate solver.

    def __post_init__(self):
        if any(not isinstance(k, int) or k < 1 for k in (self.channels, self.width, self.max_neighbors, self.radial, self.iterations)):
            raise ValueError('positive integer dimensions required')
        if not isinstance(self.charge, int) or not isinstance(self.spin, int):
            raise ValueError('integer charge and spin projection required')
        if not all(math.isfinite(t) and t > 0 for t in (self.cutoff, self.residual_tolerance)):
            raise ValueError('invalid field cutoff or tolerance')
        if not all(math.isfinite(t) and t >= 0 for t in (self.coupling, self.nonlinearity)):
            raise ValueError('invalid field stability caps')


class TensorFieldNetwork(nn.Module):
    """Conservative implicit many-site energy with a shared fixed-width field.

    E = sum atomic offsets + min_F [ ||F||²/2 - J·F +
        sum_edges w_ij ||F_i-F_j||²/2 + sum_i,a lambda_a(sqrt(1+||F_ia||²)-1) ].
    The implementation differentiates the finite, deterministic iteration,
    not a detached approximate minimizer. The residual certifies only the
    stationary field error, not the error against an electronic Hamiltonian.
    """
    def __init__(self, config=None):
        super().__init__()
        self.config = cfg = config or TensorFieldConfig()
        g, h = cfg.channels, cfg.width
        self.embedding = nn.Embedding(119, h)
        self.atomic = nn.Embedding(119, 1)
        self.site_source = nn.Linear(h, g)
        # Symmetric species features and squared-distance radial channels.
        self.edge_source = nn.Sequential(nn.Linear(2*h + cfg.radial, h), nn.SiLU(), nn.Linear(h, 2*g+1))
        self.raw_strength = nn.Parameter(torch.zeros(g))
        self.register_buffer('radial_centers', torch.linspace(0, 1, cfg.radial))

    def _check(self, z, r, charge, spin):
        if (z.ndim != 1 or len(z) < 1 or z.dtype != torch.long or r.shape != (len(z), 3)
                or not r.is_floating_point() or not torch.isfinite(r).all()
                or ((z < 1) | (z > 118)).any() or z.device != r.device):
            raise ValueError('invalid molecular geometry')
        if (charge, spin) != (self.config.charge, self.config.spin):
            raise ValueError('checkpoint state convention does not match requested charge/spin')

    def field(self, z, r, *, charge=0, spin=0):
        self._check(z, r, charge, spin)
        cfg = self.config
        edges, checked = field_edges(r, cfg.cutoff, cfg.max_neighbors)
        i, j = edges.unbind(1)
        d = r[j] - r[i]
        d2 = (d*d).sum(-1)
        t = d2 / cfg.cutoff**2
        envelope = (1-t).clamp_min(0)**3
        radial = torch.exp(-cfg.radial * (t[:, None]-self.radial_centers.to(r))**2)
        site = self.embedding(z)
        edge = self.edge_source(torch.cat((site[i]+site[j], (site[i]-site[j]).square(), radial), -1))
        scalar, vector = edge[:, :cfg.channels], edge[:, cfg.channels:2*cfg.channels]
        # Source magnitudes are bounded per edge; the vector transforms as 1o.
        a = envelope[:, None]*torch.tanh(scalar) / cfg.max_neighbors
        direction = d / (d2[:, None] + 1.e-8)**0.5
        b = envelope[:, None, None]*torch.tanh(vector)[:, :, None]*direction[:, None, :] / cfg.max_neighbors
        base = self.site_source(site)
        zeros = r.new_zeros((len(z), cfg.channels, 3))
        source = torch.cat((base[..., None], zeros), -1)
        def scatter(k, x):
            return source.new_zeros(source.shape).index_add(0, k, x)
        source = source + scatter(i, torch.cat((a[..., None], b), -1)) + scatter(j, torch.cat((a[..., None], -b), -1))
        weight = cfg.coupling / cfg.max_neighbors * envelope * torch.sigmoid(edge[:, -1])
        strength = (cfg.nonlinearity * torch.sigmoid(self.raw_strength))[None, :, None]
        # max degree <= max_neighbors, so the graph Laplacian norm <= 2*coupling.
        lipschitz = 1 + cfg.nonlinearity + 2*cfg.coupling
        step = 1 / lipschitz
        f, residual = stationary_field(source, i, j, weight, strength, scatter, step=step, iterations=cfg.iterations)
        norm = torch.linalg.vector_norm(residual)
        if not torch.isfinite(norm) or norm.detach().item() > cfg.residual_tolerance:
            raise RuntimeError('stationary tensor field residual exceeds tolerance; increase iterations or use reference')
        energy = self.atomic(z).sum() + field_energy(f, source, i, j, weight, strength) + 0*r.sum()
        diagnostics = dict(field_residual=float(norm.detach()), stationary_energy_error_bound=float(norm.detach())**2/2,
                           contraction_bound=1-step, edges=len(edges), candidate_checks=checked,
                           field_elements=f.numel(), iterations=cfg.iterations, reference_calls=0)
        return energy, f, diagnostics

    def forward(self, z, r, *, charge=0, spin=0, diagnostics=False):
        energy, _, d = self.field(z, r, charge=charge, spin=spin)
        return (energy, d) if diagnostics else energy

    @torch.enable_grad()
    def energy_forces(self, z, r, *, charge=0, spin=0, create_graph=False):
        if not r.requires_grad:
            r = r.detach().requires_grad_(True)
        energy, _, d = self.field(z, r, charge=charge, spin=spin)
        force, = torch.autograd.grad(energy, r, create_graph=create_graph)
        return energy, -force, d

    def predict(self, z, r, *, training=False):
        e, f, _ = self.energy_forces(z, r, charge=self.config.charge, spin=self.config.spin, create_graph=training)
        return e, f

    def loss(self, sample, force_weight=1.):
        z, r, e, f = sample
        pred, force = self.predict(z, r, training=True)
        return ((pred-e)/len(z)).square() + force_weight*(force-f).square().mean()
