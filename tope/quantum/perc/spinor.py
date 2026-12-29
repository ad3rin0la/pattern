"""Local SU(2) coordinates for PERC's spin-free molecular active spaces.

Frames map common (up, down) spin components into local coordinates.
Links are pure gauge. Spatial ERIs and observable strings always use the
common frame. Only the geometry operations support autograd.
"""
from dataclasses import dataclass

import torch


def clifford(vector):
    """Euclidean Clifford multiplication by a real (..., 3) vector."""
    v = torch.as_tensor(vector)
    if v.is_complex() or v.shape[-1:] != (3,):
        raise ValueError("expected real three-vectors")
    x, y, z = v.double().unbind(-1)
    return torch.stack((z, x - 1j*y, x + 1j*y, -z), -1).reshape(*v.shape[:-1], 2, 2)


def spin_rotation(rotation_vector):
    """Spin lift of axis times angle in radians, regular at zero."""
    return torch.matrix_exp(-0.5j * clifford(rotation_vector))


@dataclass(frozen=True)
class SpinorBundle:
    frames: torch.Tensor

    def __post_init__(self):
        u = torch.as_tensor(self.frames, dtype=torch.complex128).clone()
        if u.ndim != 3 or u.shape[1:] != (2, 2) or not len(u):
            raise ValueError("one 2x2 frame per orbital required")
        eye = torch.eye(2, device=u.device, dtype=u.dtype)
        if not (torch.allclose(u.mH @ u, eye.expand_as(u), atol=1e-9, rtol=0)
                and torch.allclose(torch.linalg.det(u), eye.new_ones(len(u)), atol=1e-9, rtol=0)):
            raise ValueError("frames must belong to SU(2)")
        object.__setattr__(self, "frames", u)

    @classmethod
    def identity(cls, n):
        return cls(torch.eye(2).expand(n, 2, 2))

    @classmethod
    def from_links(cls, n, links):
        """Recover frames on each component from (i,j) -> U_ij.

        Fix a common spin basis at each root. Inconsistent loops cannot
        be removed by frame changes and must not enter the scalar solver.
        """
        graph = [[] for _ in range(n)]
        for (i, j), link in links.items():
            if not (0 <= i < n and 0 <= j < n):
                raise ValueError("invalid orbital index")
            u = torch.as_tensor(link, dtype=torch.complex128, device="cpu")
            if u.shape != (2, 2):
                raise ValueError("expected 2x2 link")
            graph[j].append((i, u))
            graph[i].append((j, u.mH))
        frames = [None] * n
        for root in range(n):
            if frames[root] is not None:
                continue
            frames[root] = torch.eye(2, dtype=torch.complex128)
            stack = [root]
            while stack:
                j = stack.pop()
                for i, u in graph[j]:
                    candidate = u @ frames[j]
                    if frames[i] is None:
                        frames[i] = candidate
                        stack.append(i)
                    elif not torch.allclose(candidate, frames[i], atol=1e-9, rtol=0):
                        raise ValueError("inconsistent spin holonomy")
        return cls(torch.stack(frames))

    def link(self, i, j):
        """Transport from j to i, including batched edge indices."""
        return self.frames[i] @ self.frames[j].mH

    def temporal(self, previous):
        """Frame change only, with fixed orbital correspondence."""
        if previous.frames.shape != self.frames.shape:
            raise ValueError("orbital count changed")
        return self.frames @ previous.frames.mH

    def laplacian(self, field, edges):
        """Unweighted covariant graph Laplacian, each undirected edge once."""
        u = self.frames
        x = torch.as_tensor(field, dtype=u.dtype, device=u.device)
        e = torch.as_tensor(edges, device=u.device)
        if x.shape != u.shape[:2] or e.ndim != 2 or e.shape[1] != 2 or e.dtype != torch.long:
            raise ValueError("expected (n,2) field and (m,2) integer edges")
        i, j = e.T
        link = self.link(i, j)
        d = x[i] - (link @ x[j, :, None]).squeeze(-1)
        reverse = (link.mH @ d[..., None]).squeeze(-1)
        return torch.zeros_like(x).index_add(0, i, d).index_add(0, j, -reverse)

    def local_blocks(self, spatial):
        u = self.frames
        h = torch.as_tensor(spatial, device=u.device, dtype=u.dtype)
        if h.shape != (len(u), len(u)):
            raise ValueError("spatial matrix must match orbital count")
        return h[..., None, None] * (u[:, None] @ u[None].mH)

    def spatial(self, blocks):
        """Recover real spin scalars, rejecting incompatible interactions."""
        u = self.frames
        b = torch.as_tensor(blocks, dtype=u.dtype, device=u.device)
        if b.shape != (len(u), len(u), 2, 2):
            raise ValueError("expected (n,n,2,2) local blocks")
        common = u[:, None].mH @ b @ u[None]
        h = common.diagonal(dim1=-2, dim2=-1).real.mean(-1)
        scalar = h[..., None, None] * torch.eye(2, device=u.device)
        if not (torch.isfinite(b).all()
                and torch.allclose(common, scalar.to(u.dtype), atol=1e-10, rtol=1e-10)
                and torch.allclose(h, h.T, atol=1e-10, rtol=1e-10)):
            raise ValueError("SU(2) DMRG requires real symmetric spin-free integrals")
        return (h + h.T) / 2


@dataclass(frozen=True)
class SpinorHamiltonian:
    bundle: SpinorBundle
    blocks: torch.Tensor
    eri: torch.Tensor

    @classmethod
    def from_spatial(cls, h, eri, bundle=None):
        bundle = SpinorBundle.identity(len(h)) if bundle is None else bundle
        return cls(bundle, bundle.local_blocks(h), eri)

    def terms(self):
        from .correlated import molecular_terms
        h = self.bundle.spatial(self.blocks)
        v = torch.as_tensor(self.eri)
        if v.is_complex() or not torch.isfinite(v).all():
            raise ValueError("expected real finite spatial ERIs")
        return molecular_terms(h.cpu(), torch.as_tensor(self.eri, device="cpu", dtype=torch.double))

    def solve(self, occupations, positions, *, twoS, **kwargs):
        """Return a common-frame tree result in the requested spin sector."""
        from .correlated import molecular_su2_dmrg
        return molecular_su2_dmrg(self, occupations, positions, twoS=twoS, **kwargs)
