"""Many-body closed-shell SCF in atomic units."""
from dataclasses import dataclass
import torch
from torch import Tensor
from .manybody_hf import ManyBodyInteraction, require_interaction


@dataclass(frozen=True)
class SCFResult:
    energy: Tensor
    density: Tensor
    orbitals: Tensor
    orbital_energies: Tensor
    residual: Tensor
    iterations: int


def _grassmann_step(current, target, overlap, damping):
    """Align occupied frames by metric Procrustes, then retract by Cholesky QR."""
    if damping == 0:
        return target
    u, singular, vh = torch.linalg.svd(target.T @ overlap @ current)
    # At the cut locus there is no unique shortest rotation.
    if singular.min() < 1e-8:
        return target
    aligned = target @ (u @ vh)
    trial = damping * current + (1 - damping) * aligned
    lower = torch.linalg.cholesky(trial.T @ overlap @ trial)
    return torch.linalg.solve_triangular(lower, trial.T, upper=False).T


def rhf(h: Tensor, eri: ManyBodyInteraction, overlap: Tensor, electrons: int, *,
        constant=0., initial_density=None, max_iter=200, tolerance=1e-9,
        damping=0.5, core_correction=None, execution=None, update="geometric",
        incidence=None, controller=None):
    """Solve RHF with metric Grassmann updates or legacy update="density".

    Geometric damping interpolates aligned occupied frames. A supplied
    density is projected onto its leading natural orbitals in the S metric.

    core_correction is a real symmetric one-electron operator; it must not
    double count the baseline. No analytic nuclear forces are implied.
    """
    if update not in ("geometric", "density"):
        raise ValueError("unknown RHF update")
    if update == "density" and (incidence is not None or controller is not None):
        raise ValueError("geometric controls require geometric update")
    require_interaction(eri)
    n = h.shape[0]
    if (h.shape != (n,n) or overlap.shape != (n,n) or
            eri.n != n or not 0 < electrons <= 2*n or electrons % 2):
        raise ValueError("invalid integrals or closed-shell electron count")
    if not 0 <= damping < 1 or max_iter < 1 or tolerance <= 0:
        raise ValueError("invalid SCF controls")
    if any(x.is_complex() for x in (h, overlap)):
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
    root = overlap @ x
    def fock(p):
        return h + eri.field(p, root)
    rank = electrons // 2
    if initial_density is None:
        _, c, p = diagonalize(h)
        frame = c[:, :rank]
    elif update == "density":
        p = initial_density
    else:
        if initial_density.shape != h.shape or not torch.allclose(initial_density, initial_density.T):
            raise ValueError("expected symmetric initial density")
        root = overlap @ x
        _, natural = eigh(root.T @ initial_density @ root)
        frame = x @ natural[:, -rank:]
        p = 2 * frame @ frame.T
    for step in range(1,max_iter+1):
        f = fock(p)
        eps,c,new = diagonalize(f)
        residual = torch.linalg.norm(x.T @ (f@p@overlap-overlap@p@f) @ x)
        if torch.linalg.norm(new-p) <= tolerance and residual <= tolerance:
            energy = torch.as_tensor(constant, dtype=h.dtype, device=h.device) + (new*h).sum() + eri.energy(new, root)
            return SCFResult(energy,new,c,eps,residual,step)
        if update == "geometric":
            from .geometric import green_step
            rate = damping if controller is None else controller.damping(
                residual, torch.linalg.norm(new-p), step)
            if incidence is None:
                frame = _grassmann_step(frame, c[:, :rank], overlap, rate)
            else:
                frame = green_step(frame, c[:, :rank], overlap, x, incidence, rate)
            p = 2 * frame @ frame.T
        else:
            p = damping*p + (1-damping)*new
    raise RuntimeError("native RHF failed to converge")


def point_charge_nuclear_energy(positions, nuclear_charges, mm_positions, mm_charges):
    """QM-nuclear/MM-charge energy only, not electronic embedding integrals."""
    r = torch.cdist(positions,mm_positions)
    if torch.any(r == 0):
        raise ValueError("coincident point charges")
    return (nuclear_charges[:,None]*mm_charges[None,:]/r).sum()
