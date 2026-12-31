"""Shared linear vibronic response in eV, Angstrom, proton masses and fs.
Real time-reversal symmetric excitation channels, fixed equilibrium chart.
Not a new physical string or an independent dynamics solver.
"""
import math
import torch

HBAR = 0.6582119569
KINETIC = 0.002074981


class VibrationResponse:
    """Frozen Hessian minus retarded electronic relaxation, in mass-weighted coordinates.

    gaps: excitation energies (eV); couplings: <n|dH/dQ|0> (eV/A), real.
    frozen: eV/A^2; masses: proton masses per independent Cartesian coordinate.
    A positive frozen Hessian is not sufficient for stability of the relaxed model.
    """
    def __init__(self, frozen, masses, gaps, couplings):
        self.frozen, self.masses, self.gaps, self.couplings = (
            torch.as_tensor(a, dtype=torch.float64) for a in (frozen, masses, gaps, couplings))
        n = self.masses.numel()
        if (self.masses.shape != (n,) or self.gaps.ndim != 1 or self.frozen.shape != (n,n)
                or self.couplings.shape != (self.gaps.numel(),n) or n == 0
                or any(not torch.isfinite(a).all() for a in (self.frozen,self.masses,self.gaps,self.couplings))
                or (self.masses <= 0).any() or (self.gaps <= 0).any()
                or not torch.allclose(self.frozen,self.frozen.T,atol=1e-12,rtol=1e-12)):
            raise ValueError('invalid real response chart')
        self.weights = self.couplings * torch.sqrt(2/self.gaps)[:,None]
        self.invroot = self.masses.rsqrt()

    def action(self, q, omega=0., eta=0.):
        """Physical stiffness action, omega in rad/fs, eta in eV; no dense correction."""
        if eta < 0 or not math.isfinite(omega) or not math.isfinite(eta):
            raise ValueError('invalid frequency/broadening')
        if omega == 0 and eta == 0:
            return self.frozen @ q - self.weights.T @ (self.weights @ q)
        z = complex(HBAR*omega,eta)
        den = self.gaps.square()-z*z
        if (den.abs() == 0).any(): raise ValueError('response pole; supply positive eta')
        g = self.weights.to(torch.complex128); q = q.to(torch.complex128)
        return self.frozen.to(q.dtype) @ q - g.T @ ((self.gaps.square()/den)*(g @ q))

    def dynamical(self):
        """Mass-weighted matrix in eV^2 (vibrational quantum squared)."""
        return 2*KINETIC*self.invroot[:,None]*(self.frozen-self.weights.T@self.weights)*self.invroot[None,:]

    def modes(self, tolerance=1e-10, *, frozen=False):
        """Return stable positive vibrational quanta (eV), Cartesian mode columns."""
        matrix = (2*KINETIC*self.invroot[:,None]*self.frozen*self.invroot[None,:]
                  if frozen else self.dynamical())
        val, vec = torch.linalg.eigh(matrix)
        if (val < -tolerance).any(): raise ValueError('unstable relaxed chart')
        keep = val > tolerance
        return val[keep].sqrt(), self.invroot[:,None]*vec[:,keep]

    def compressed_static(self, budget):
        """SVD of weighted coupling, absolute error bound in quantum^2 (eV^2).
        Returns retained factor F with correction F.T@F in mass-weighted units.
        """
        if not math.isfinite(budget) or budget < 0: raise ValueError('invalid budget')
        a = math.sqrt(2*KINETIC)*self.weights*self.invroot[None,:]
        _,s,vh = torch.linalg.svd(a,full_matrices=False)
        r = int((s.square()>budget).sum())
        return s[:r,None]*vh[:r], float(s[r].square()) if r<len(s) else 0.

    def modal_couplings(self, mode_vectors):
        """Project electronic force matrix elements onto supplied Cartesian modes."""
        return self.couplings @ mode_vectors

    def site_force_features(self, q, indices, nsites, width):
        """Scatter static restoring forces into explicit (site, feature) channels."""
        if len(indices) != self.masses.numel() or nsites < 1 or width < 1:
            raise ValueError('invalid site feature map')
        if any(not (0 <= i < nsites and 0 <= j < width) for i,j in indices):
            raise ValueError('invalid site feature index')
        f = -self.action(q)
        index = torch.tensor([i*width+j for i,j in indices],device=f.device)
        return f.new_zeros(nsites*width).scatter_add(0,index,f).reshape(nsites,width)
