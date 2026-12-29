"""Shared integral convention for the reference and tensor backends."""

from dataclasses import dataclass
from itertools import combinations
import numpy as np
from . import tensor
from .joint import joint, rotate


@dataclass
class ActiveHamiltonian:
    h: np.ndarray
    v: np.ndarray
    electrons: int
    constant: float = 0.0

    def __post_init__(self):
        self.h = np.asarray(self.h)
        self.v = np.asarray(self.v)
        n = len(self.h)
        if (
            self.h.shape != (n, n)
            or self.v.shape != (n,) * 4
            or not 0 < self.electrons < n
        ):
            raise ValueError("invalid active space")
        for x, y in [
            (self.h, self.h.T.conj()),
            (self.v, -self.v.swapaxes(0, 1)),
            (self.v, -self.v.swapaxes(2, 3)),
            (self.v, self.v.transpose(2, 3, 0, 1).conj()),
        ]:
            if not np.allclose(x, y, atol=1e-10, rtol=1e-10):
                raise ValueError("expected Hermitian h and antisymmetrized Hermitian v")

    @classmethod
    def from_native(cls, ints):
        """PERC dense real AO integrals to interleaved spin orbitals via symmetric orthogonalization."""
        s = np.asarray(ints.overlap)
        d, u = np.linalg.eigh(s)
        if min(d) < 1e-10:
            raise ValueError("linearly dependent AO basis")
        x = (u * d**-0.5) @ u.T
        h, g = rotate(
            np.asarray(ints.core), np.asarray(ints.eri).transpose(0, 2, 1, 3), x
        )
        return cls.from_orthogonal(h, g.transpose(0, 2, 1, 3), ints.electrons, float(ints.constant))

    @classmethod
    def from_orthogonal(cls, h, eri, electrons, constant=0.):
        """Spatial chemists' integrals in an orthonormal basis."""
        g = np.asarray(eri).transpose(0, 2, 1, 3)
        spin = np.eye(2)
        direct = np.einsum("ijkl,ac,bd->iajbkcld", g, spin, spin).reshape(
            (2 * len(h),) * 4
        )
        return cls(
            np.kron(h, spin),
            direct - direct.swapaxes(2, 3),
            electrons,
            constant,
        )

    def reference(self, perturbation, **options):
        out = joint(self.h, self.v, self.electrons, perturbation, **options)
        out["total_energy"] = out["energy"] + self.constant
        return out

    def strings(self, penalty=0.0):
        """Optional penalty times (N - electrons)^2 for unrestricted tensor sweeps."""
        if penalty < 0:
            raise ValueError("negative penalty")
        n = len(self.h)
        yield self.constant + penalty * self.electrons**2, ()
        for p, q in np.ndindex(n, n):
            c = self.h[p, q] + (penalty * (1 - 2 * self.electrons) if p == q else 0)
            if c:
                yield c, ((p, True), (q, False))
        for p, q in combinations(range(n), 2):
            for r, s in combinations(range(n), 2):
                c = self.v[p, q, r, s] + (2 * penalty if (p, q) == (r, s) else 0)
                if c:
                    yield c, ((p, True), (q, True), (s, False), (r, False))

    def mpo(self, penalty=0.0):
        return tensor.sum_mpo(
            [(c, tensor.term(len(self.h), ops)) for c, ops in self.strings(penalty)]
        )

    def dmrg(self, occupations, *, penalty, **options):
        """Use Pattern's two-site sweeps. Check particle number after optimization."""
        import torch
        from ..mps_solver import ProductTerm, fermion_string, two_site_dmrg

        if len(occupations) != len(self.h) or sum(occupations) != self.electrons:
            raise ValueError("wrong occupation sector")
        terms = [
            ProductTerm(c, fermion_string(len(self.h), ops, dtype=torch.complex128))
            for c, ops in self.strings(penalty)
        ]
        return two_site_dmrg(terms, occupations, **options)
