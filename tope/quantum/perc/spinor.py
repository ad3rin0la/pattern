"""Local SU(2) coordinates for PERC's spin-free molecular active spaces.

Frames map common (up, down) spin components into local coordinates.
Links are pure gauge. Spatial ERIs and observable strings always use the
common frame. Geometry operations preserve autograd. Variational solvers may detach inputs.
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
    def identity(cls, n, *, device=None):
        return cls(torch.eye(2, device=device).expand(n, 2, 2))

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
    eri: object

    @classmethod
    def from_spatial(cls, h, eri, bundle=None):
        if bundle is None:
            bundle = SpinorBundle.identity(len(h), device=h.device if torch.is_tensor(h) else None)
        return cls(bundle, bundle.local_blocks(h), eri)

    def integrals(self):
        """Real common-frame tensors, retaining the autograd graph."""
        h = self.bundle.spatial(self.blocks)
        from .compression.cholesky import ERIFactors
        if isinstance(self.eri, ERIFactors):
            if self.eri.n != len(h):
                raise ValueError("factor dimensions must match spinor orbitals")
            if self.eri.packed.dtype != h.dtype or self.eri.packed.device != h.device:
                raise ValueError("use double precision factors on the frame device")
            return h, self.eri
        v = torch.as_tensor(self.eri)
        if v.is_complex() or not torch.isfinite(v).all():
            raise ValueError("expected real finite spatial ERIs")
        n = len(h)
        if v.shape != (n,) * 4:
            raise ValueError("ERI dimensions must match spinor orbitals")
        return h, torch.as_tensor(self.eri, device=h.device, dtype=torch.double)

    def terms(self):
        from .correlated import molecular_terms
        h, v = self.integrals()
        if not isinstance(v, torch.Tensor):
            raise TypeError("use columns, charge_mpo, factor_mpo or scf with packed factors")
        return molecular_terms(h.cpu(), v.cpu())

    def factor_mpo(self, **options):
        """Return both MPO and diagnostics so truncation errors stay visible."""
        from .compression.mpo import factorized_molecular_mpo
        h, v = self.integrals()
        if isinstance(v, torch.Tensor):
            raise TypeError("factor_mpo requires ERIFactors")
        return factorized_molecular_mpo(h, v, **options)

    def columns(self):
        """Packed spatial pair columns for direct and complementary engines."""
        from .compression.direct_integrals import IntegralColumns
        h, v = self.integrals()
        if not isinstance(v, torch.Tensor):
            packed = v.packed.detach().cpu()
            return IntegralColumns(h.detach().cpu(), packed.square().sum(1),
                                   lambda i: packed @ packed[i])
        if not all(torch.allclose(v, w, atol=1e-10, rtol=1e-10)
                   for w in (v.transpose(0, 1), v.permute(2, 3, 0, 1))):
            raise ValueError("packed columns require eightfold spatial ERI symmetry")
        return IntegralColumns.dense(h.detach().cpu(), v.detach().cpu())

    def charge_mpo(self, **options):
        from .correlation_field import molecular_operator
        from .density_fitted_blocks import density_fitted_charge_mpo
        h, v = self.integrals()
        core = h.detach().cpu().numpy()
        if not isinstance(v, torch.Tensor):
            return density_fitted_charge_mpo(core, v.matrices().detach().cpu().numpy(), **options)
        return molecular_operator(core, v.detach().cpu().numpy(), **options)

    def active(self, electrons, constant=0.):
        """Antisymmetrized spin-orbital input for ab initio reference and tensor paths."""
        from .ab_initio.model import ActiveHamiltonian
        h, v = self.integrals()
        if not isinstance(v, torch.Tensor):
            raise TypeError("active requires dense spatial ERIs")
        return ActiveHamiltonian.from_orthogonal(
            h.detach().cpu().numpy(), v.detach().cpu().numpy(), electrons, constant)

    def scf(self, electrons, *, grid=None, **options):
        """Closed-shell RHF or RKS in the same orthonormal orbital basis."""
        from .electronic import rhf
        from .dft import rks
        h, v = self.integrals()
        overlap = torch.eye(len(h), dtype=h.dtype, device=h.device)
        if grid is None:
            return rhf(h, v, overlap, electrons, **options)
        ao, weights = grid
        return rks(h, v, overlap, electrons, ao, weights, **options)

    def solve(self, occupations, positions, *, twoS, **kwargs):
        """Return a common-frame tree result in the requested spin sector."""
        from .correlated import molecular_su2_dmrg
        return molecular_su2_dmrg(self, occupations, positions, twoS=twoS, **kwargs)


def integral_source(source):
    return source.columns() if isinstance(source, SpinorHamiltonian) else source


def molecular_input(terms, occupations, positions=None):
    if not isinstance(terms, SpinorHamiltonian):
        return terms
    n = len(terms.bundle.frames)
    if len(occupations) != 2*n or (positions is not None and len(positions) != n):
        raise ValueError("spinor orbital count mismatch")
    return terms.terms()


def tree_input(hamiltonian, sites, positions):
    if not isinstance(hamiltonian, SpinorHamiltonian):
        return hamiltonian
    from .compression.spin_tree import orbital_site
    from .compression.su2_dmrg import group_spinorbital_terms
    if any(site != orbital_site() for site in sites):
        raise ValueError("spinor Hamiltonian requires fermionic spatial orbital sites")
    if len(sites) != len(hamiltonian.bundle.frames) or len(positions) != len(sites):
        raise ValueError("spinor orbital count mismatch")
    return group_spinorbital_terms(hamiltonian.terms())
