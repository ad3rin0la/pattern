"""Six-bank PERC operator memory. Device-aware float32 or float64, single species, fixed sector.

Learned reads mix only registered channels. Electronic discovery is explicit
and never mutates the energy surface. No pretrained physical weights.
"""
import torch
from torch import nn

from ..gyro_dnc import GyroMemory
from .reference_discovery import ReferenceDiscovery


class PhysicalBank(nn.Module):
    """Unordered pair projection enforces rigid motion and permutation symmetry."""

    def forward(self, xyz):
        if (xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2
                or xyz.dtype not in (torch.float32, torch.float64)
                or not torch.isfinite(xyz).all()):
            raise ValueError("Expected finite floating coordinates (N>=2, 3)")
        i, j = torch.triu_indices(len(xyz), len(xyz), offset=1, device=xyz.device)
        return (xyz[i] - xyz[j]).square().sum(-1)


class BasisBank(nn.Module):
    def __init__(self, centers, precision):
        super().__init__()
        c = torch.as_tensor(centers, dtype=torch.double).detach().clone()
        a = torch.as_tensor(precision, dtype=torch.double).detach().clone()
        if (c.ndim != 1 or len(c) < 2 or a.ndim or not torch.isfinite(c).all()
                or (c < 0).any() or not torch.isfinite(a) or a <= 0
                or c.unique().numel() != len(c)):
            raise ValueError("Need distinct nonnegative squared centers and positive precision")
        self.register_buffer('centers', c)
        self.register_buffer('precision', a)

    def forward(self, s):
        return torch.exp(-self.precision * (s[..., None] - self.centers).square())


class DifferentialBank(nn.Module):
    """Exact first and second radial operators in the squared-distance coordinate."""

    def forward(self, basis, s):
        b = basis(s)
        slope = -2 * basis.precision * (s[..., None] - basis.centers)
        return b, slope * b, (slope.square() - 2 * basis.precision) * b

    @staticmethod
    def hvp(energy, xyz, direction):
        if direction.shape != xyz.shape:
            raise ValueError("Direction must match coordinates")
        grad, = torch.autograd.grad(energy, xyz, create_graph=True)
        return torch.autograd.grad(grad, xyz, grad_outputs=direction)[0]


class AlgebraBank(nn.Module):
    """Only singleton and unique quadratic words are admissible."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer('indices', torch.triu_indices(width, width))

    def forward(self, b):
        i, j = self.indices
        return torch.cat((b, b[..., i] * b[..., j]), dim=-1)


class TensorBank(nn.Module):
    """Factorized slot-to-word map, contracted without forming its dense matrix."""

    def __init__(self, slots, rank, words):
        super().__init__()
        self.left = nn.Linear(slots, rank, bias=False)
        self.right = nn.Linear(rank, words, bias=False)

    def forward(self, reads):
        return self.right(self.left(reads))


class _HostReference(ReferenceDiscovery):
    """Keep NumPy continuation and complex128 states on CPU even on MPS."""

    def _apply(self, fn, recurse=True):
        # Parent device/dtype conversions must preserve the host dictionary.
        return self


class OperatorMemory(nn.Module):
    """Use one instance per electronic frame and sector. Keep geometry units fixed."""

    def __init__(self, centers, precision, dimension, rank=1, capacity=16):
        super().__init__()
        self.physical = PhysicalBank()
        self.basis = BasisBank(centers, precision)
        self.differential = DifferentialBank()
        n = len(self.basis.centers)
        if not 1 <= rank <= n:
            raise ValueError("Rank must lie between 1 and the basis size")
        self.algebra = AlgebraBank(n)
        self.tensor = TensorBank(n, rank, n + self.algebra.indices.shape[1])
        self.reference = _HostReference(n, dimension, capacity)
        self.controller = nn.Linear(n, n)
        self.keys = GyroMemory(n, n, init_radius=0.)
        self.double()
        self.keys.M.copy_(torch.eye(n, dtype=torch.double) * .4)

    def features(self, s):
        # Pool before composing products to include cross-pair correlations.
        return self.basis(s).mean(0)

    def forward(self, xyz):
        s = self.physical(xyz)
        b = self.features(s)
        return self._energy(b, len(s))

    def _energy(self, b, count):
        query = self.keys.ball.expmap0(self.controller(b))
        reads = self.keys.read_weights(query, 1.)
        return count * torch.dot(self.tensor(reads), self.algebra(b))

    def energy_forces(self, xyz, create_graph=False):
        """Retain the controller response, including for force-supervised training."""
        if not xyz.requires_grad:
            xyz = xyz.detach().requires_grad_()
        s = self.physical(xyz)
        values, slopes, _ = self.differential(self.basis, s)
        b = values.mean(0)
        energy = self._energy(b, len(s))
        response, = torch.autograd.grad(energy, b, create_graph=create_graph,
                                        retain_graph=True)
        radial = slopes @ response / len(s)
        grad, = torch.autograd.grad(s, xyz, grad_outputs=radial,
                                    create_graph=create_graph, retain_graph=True)
        return energy, -grad

    @torch.no_grad()
    def discover(self, xyz, apply_h, oracle, **options):
        """Pass invariant features to the existing residual-gated electronic solver."""
        features = self.features(self.physical(xyz))
        # The existing continuation solver uses NumPy and complex128 states.
        return self.reference.solve(features.cpu().double(),
                                    apply_h, oracle, **options)
