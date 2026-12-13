"""Native integral-driven closed-shell SCF, no external quantum solver.

All inputs in atomic units; ERIs in spatial chemists' notation (pq|rs).
Native molecular integral generation is available in .integrals. Analytic
nuclear derivatives, open-shell methods and periodic embedding are separate work. This is a molecular RHF reference path.
"""
from dataclasses import dataclass
import torch
from torch import Tensor
from .compression.cholesky import coulomb_exchange


@dataclass(frozen=True)
class SCFResult:
    energy: Tensor
    density: Tensor
    orbitals: Tensor
    orbital_energies: Tensor
    residual: Tensor
    iterations: int


def rhf(h: Tensor, eri: Tensor, overlap: Tensor, electrons: int, *,
        constant=0., initial_density=None, max_iter=200, tolerance=1e-9,
        damping=0.5, core_correction=None, execution=None):
    """Solve RHF with symmetric orthogonalization and damped density iteration.

    core_correction is a real symmetric one-electron operator; it must not
    double count the baseline. No analytic nuclear forces are implied.
    """
    n = h.shape[0]
    if (h.shape != (n,n) or overlap.shape != (n,n) or
            eri.shape != (n,n,n,n) or not 0 < electrons <= 2*n or electrons % 2):
        raise ValueError("invalid integrals or closed-shell electron count")
    if not 0 <= damping < 1 or max_iter < 1 or tolerance <= 0:
        raise ValueError("invalid SCF controls")
    if any(x.is_complex() for x in (h, eri, overlap)):
        raise ValueError("this reference solver supports real integrals only")
    if core_correction is not None:
        if core_correction.shape != h.shape:
            raise ValueError("invalid core correction")
        h = h + core_correction
    if not torch.allclose(h,h.T) or not torch.allclose(overlap,overlap.T):
        raise ValueError("expected symmetric core and overlap")
    eigh = torch.linalg.eigh if execution is None else execution.eigh
    s,u = eigh(overlap)
    if torch.any(s <= 1e-10):
        raise ValueError("overlap must be positive definite")
    x = (u * s.rsqrt()) @ u.T
    def diagonalize(f):
        eps,c = eigh(x.T @ f @ x)
        c = x @ c
        occ = c[:, :electrons//2]
        return eps,c,2*occ@occ.T
    def fock(p):
        j,k=coulomb_exchange(eri,p)
        return h+j-.5*k
    p = diagonalize(h)[2] if initial_density is None else initial_density
    for step in range(1,max_iter+1):
        f = fock(p)
        eps,c,new = diagonalize(f)
        residual = torch.linalg.norm(x.T @ (f@p@overlap-overlap@p@f) @ x)
        if torch.linalg.norm(new-p) <= tolerance and residual <= tolerance:
            energy = torch.as_tensor(constant, dtype=h.dtype, device=h.device) + .5*(new*(h+fock(new))).sum()
            return SCFResult(energy,new,c,eps,residual,step)
        p = damping*p + (1-damping)*new
    raise RuntimeError("native RHF failed to converge")


def point_charge_nuclear_energy(positions, nuclear_charges, mm_positions, mm_charges):
    """QM-nuclear/MM-charge energy only, not electronic embedding integrals."""
    r = torch.cdist(positions,mm_positions)
    if torch.any(r == 0):
        raise ValueError("coincident point charges")
    return (nuclear_charges[:,None]*mm_charges[None,:]/r).sum()
