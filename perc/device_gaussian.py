"""Differentiable Cartesian Gaussian reference for small isolated molecules.

Lower triangular AO pairs, padded primitive contractions. Coulomb kernels
integrate Hermite derivatives of exp(-rho |P-Q|² u²) over the Boys interval.
The quadrature rule is fixed, so no pivot or grid selection is differentiated.
"""
from math import pi
import numpy as np
import torch

from .integrals import MolecularIntegrals, expand_shells, sto3g


class GaussianPairs:
    def __init__(self, aos, positions, block=64):
        self.n = len(aos)
        self.order = max(sum(a.angular) for a in aos)
        if self.order > 2 or block < 1:
            raise ValueError("device reference supports Cartesian s, p, d and positive blocks")
        self.block = min(block, 64)
        indices = [(i, j) for i in range(self.n) for j in range(i+1)]
        rows = []
        for i, j in indices:
            rows.append([(a, b, u*v) for a, u in zip(aos[i].exponents, aos[i].weights)
                         for b, v in zip(aos[j].exponents, aos[j].weights)])
        width = max(map(len, rows))
        a, b, self.weight = positions.new_tensor(
            [r + [(1., 1., 0.)]*(width-len(r)) for r in rows]).unbind(-1)
        self.p = a + b
        self.b = b
        self.angular = []
        centers = []
        for side in (0, 1):
            orbitals = [aos[pair[side]] for pair in indices]
            self.angular.append(positions.new_tensor([o.angular for o in orbitals])[:, None])
            centers.append(positions[[o.atom for o in orbitals]][:, None])
        x, y = centers
        self.center = (a[..., None]*x + b[..., None]*y)/self.p[..., None]
        self.delta = x-y
        self.shifts = (-b[..., None]*self.delta/self.p[..., None],
                       a[..., None]*self.delta/self.p[..., None])
        self.base = torch.exp(-(a*b/self.p)[..., None]*self.delta.square())
        self.e = self._hermite()
        nodes, weights = np.polynomial.legendre.leggauss(40)
        self.nodes = positions.new_tensor((nodes+1)/2)
        self.weights = positions.new_tensor(weights/2)
        ids = torch.arange(self.n, device=positions.device)
        i, j = ids[:, None], ids[None, :]
        hi = torch.maximum(i, j)
        self.index = hi*(hi+1)//2 + torch.minimum(i, j)

    def _hermite(self, shift=0):
        """Independent Cartesian Hermite expansions, optionally shift ket powers."""
        e = [self.base]
        zero = torch.zeros_like(self.base)
        for side in (0, 1):
            amount = shift if side else 0
            for step in range(max(0, self.order + amount)):
                active = self.angular[side] + amount > step
                padded = [zero, *e, zero, zero]
                e = [torch.where(active, padded[t]/(2*self.p[..., None])
                                 + self.shifts[side]*padded[t+1] + (t+1)*padded[t+2],
                                 padded[t+1]) for t in range(len(e)+1)]
        return e

    def _coulomb(self, rho, delta, left, right):
        # Rescale the integration interval for distant centers. The excluded
        # Gaussian tail begins at exp(-100) or smaller.
        t = rho * delta.square().sum(-1)
        scale = 10 / t.clamp_min(100).sqrt()
        u2 = (scale[..., None]*self.nodes).square()
        f = torch.exp(-t[..., None]*u2) * self.weights
        alpha = (-2*rho[..., None]*u2)[..., None]
        r = delta[..., None, :]
        previous, current = 0., torch.ones_like(r)
        total = 0.
        for k in range(len(left)+len(right)-1):
            coeff = sum(left[k-j]*right[j]*((-1)**j)
                        for j in range(max(0, k+1-len(left)), min(k+1, len(right))))
            total = total + coeff[..., None, :]*current
            previous, current = current, alpha*(r*current + k*previous)
        return scale*(f*total.prod(-1)).sum(-1)

    def one_body(self, positions, charges):
        e = self.e[0]
        prefactor = (pi/self.p)**1.5 * self.weight
        overlap = prefactor*e.prod(-1)
        ket = self.angular[1]
        kinetic = self.b*(2*ket.sum(-1)+3)*overlap
        raised = self._hermite(2)[0]
        lowered = self._hermite(-2)[0]
        change = 2*self.b[..., None].square()*raised + .5*ket*(ket-1)*lowered
        for k in range(3):
            kinetic = kinetic - prefactor*change[..., k]*e[..., (k+1)%3]*e[..., (k+2)%3]
        attraction = sum(-z*self.weight*(2*pi/self.p)*self._coulomb(
            self.p, self.center-x, self.e, [1.]) for z, x in zip(charges, positions))
        return tuple(v.sum(1)[self.index] for v in (overlap, kinetic, attraction))

    def metric(self, pivot=None):
        """Return just the diagonal or one column in packed pair coordinates."""
        parts = []
        for start in range(0, len(self.p), self.block):
            i = slice(start, start+self.block)
            j = i if pivot is None else slice(pivot, pivot+1)
            p, q = self.p[i, :, None], self.p[j, None, :]
            delta = self.center[i, :, None] - self.center[j, None, :]
            value = self._coulomb(p*q/(p+q), delta, [e[i, :, None] for e in self.e],
                                  [e[j, None, :] for e in self.e])
            w = self.weight[i, :, None]*self.weight[j, None, :]
            parts.append((2*pi**2.5*w*value/(p*q*(p+q).sqrt())).sum((1, 2)))
        return torch.cat(parts)


def device_integrals(atomic_numbers, positions, *, shells=None, charge=0, max_ao=10):
    """Dense differentiable integrals. Pass floating device coordinates in bohr."""
    z = tuple(atomic_numbers)
    if (not z or any(int(v) != v or v < 1 for v in z) or int(charge) != charge
            or positions.shape != (len(z), 3) or not torch.isfinite(positions).all()
            or positions.dtype not in (torch.float32, torch.float64)):
        raise ValueError("invalid nuclei or coordinates")
    aos = expand_shells(sto3g(z) if shells is None else shells)
    if not 0 < len(aos) <= max_ao or any(a.atom >= len(z) for a in aos):
        raise ValueError("invalid basis or dense device limit exceeded")
    constant = positions.new_zeros(())
    for i, x in enumerate(positions):
        for j in range(i):
            distance = torch.linalg.vector_norm(x-positions[j])
            if distance == 0:
                raise ValueError("coincident nuclei")
            constant = constant + z[i]*z[j]/distance
    pairs = GaussianPairs(aos, positions)
    s, t, v = pairs.one_body(positions, z)
    packed = torch.stack([pairs.metric(i) for i in range(len(pairs.p))], 1)
    idx = pairs.index
    eri = packed[idx[:, :, None, None], idx[None, None, :, :]]
    return MolecularIntegrals(s, t, v, eri, constant, aos, int(sum(z)-charge))
