"""Stream spin-summed density MPOs directly through purification cores."""
from dataclasses import dataclass
import math
import torch

from .compression.direct_integrals import one_body_channels, pivoted_columns


def overlap(a, b):
    """Frobenius product of physical-by-ancilla factors."""
    env = a[0].new_ones(1, 1)
    for x, y in zip(a, b, strict=True):
        env = torch.einsum('ij,ipr,jps->rs', env, x.conj(), y)
    return env.trace()


def _add(a, b, scale):
    b = (b[0]*scale, *b[1:])
    if len(a) == 1:
        return (a[0]+b[0],)
    out = [torch.cat((a[0], b[0]), 2)]
    for x, y in zip(a[1:-1], b[1:-1]):
        z = x.new_zeros(x.size(0)+y.size(0), 4, x.size(2)+y.size(2))
        z[:x.size(0), :, :x.size(2)] = x
        z[x.size(0):, :, x.size(2):] = y
        out.append(z)
    return (*out, torch.cat((a[-1], b[-1]), 0))


def _round(cores, cap):
    # Keep the absolute scale including zero actions. QR makes each discarded
    # singular tail a global Frobenius loss, including the open ancilla.
    a = list(cores)
    loss = a[0].real.new_zeros(())
    for i in range(len(a)-1):
        q, r = torch.linalg.qr(a[i].flatten(0, 1), mode='reduced')
        a[i] = q.reshape(a[i].size(0), 4, -1)
        a[i+1] = (r @ a[i+1].flatten(1)).reshape(r.size(0), 4, -1)
    for i in range(len(a)-1, 0, -1):
        x = a[i]
        if x.size(0) <= cap:
            q, r = torch.linalg.qr(x.flatten(1).mH, mode='reduced')
            a[i] = q.mH.reshape(-1, 4, x.size(2))
            a[i-1] = a[i-1] @ r.mH
        else:
            u, s, vh = torch.linalg.svd(x.flatten(1), full_matrices=False)
            loss += s[cap:].square().sum()
            a[i] = vh[:cap].reshape(-1, 4, x.size(2))
            a[i-1] = a[i-1] @ (u[:, :cap]*s[:cap])
    return tuple(a), loss.sqrt()


def _apply(w, a, cap):
    cores = []
    for op, x in zip(w, a, strict=True):
        y = torch.einsum('abpq,iqj->aipbj', op.to(x), x)
        cores.append(y.reshape(op.size(0)*x.size(0), 4, -1))
    return _round(cores, cap)


@dataclass
class ElectronicAction:
    cores: tuple
    energy: torch.Tensor
    residual: torch.Tensor
    rounding_bound: torch.Tensor
    pair_remainder: float
    bond: int


class ElectronicOperator:
    """Real spatial integrals. Physical order is empty, beta, alpha, double.

    Build once on CPU. Local contractions follow the input state device.
    The error bound covers state truncations for the factorized Hamiltonian.
    The maximum residual pair diagonal is reported separately.
    """
    def __init__(self, source, *, tol=1e-12, max_rank=None):
        f = pivoted_columns(source, tol=tol, max_rank=max_rank)
        if not f.converged:
            raise ValueError('Unconverged integral factorization')
        h = f.h.clone()
        self.n = len(h)
        self.constant = float(f.constant)
        if not math.isfinite(self.constant):
            raise ValueError("Invalid energy constant")
        self.pair_remainder = f.residual_diagonal_max
        self.channels = []
        for l in f.factors:
            h -= .5*(l @ l)
            # Each spatial eigenmode admits two spins.
            bound = 2*float(torch.linalg.eigvalsh(l).abs().sum())
            self.channels.append((l, bound))
        self.one = one_body_channels(h).cores

    def apply_adaptive(self, state, *, bond, max_bond, atol, shift=0.):
        """Require absolute truncation error <= atol or raise at the rank cap."""
        if not isinstance(max_bond, int) or max_bond < bond or not math.isfinite(atol) or atol < 0:
            raise ValueError('Invalid adaptive controls')
        while True:
            action = self.apply(state, bond=bond, shift=shift)
            if action.rounding_bound <= atol:
                return action
            if bond == max_bond:
                raise RuntimeError('Hamiltonian action exceeded rounding budget')
            bond = min(2*bond, max_bond)

    @torch.no_grad()
    def apply(self, state, *, bond, shift=0.):
        """Return unnormalized (H-shift)X, unshifted energy and residual norm.

        Residual is computed on the rounded output by direct TT subtraction.
        Intermediate MPO products have virtual widths up to MPO width * bond.
        """
        x = state.cores
        if (len(x) != self.n or not isinstance(bond, int) or bond < 1
                or not math.isfinite(shift) or x[0].size(0) != 1
                or any(t.ndim != 3 or t.size(1) != 4 for t in x)
                or x[0].dtype not in (torch.float64, torch.complex128)):
            raise ValueError('Expected float64 or complex128 spatial-orbital cores')
        norm2 = overlap(x, x).real
        if not torch.isfinite(norm2) or norm2 <= 0:
            raise ValueError('Invalid state norm')
        y, err = _apply(self.one, x, bond)
        if self.constant != shift:
            y, loss = _round(_add(y, x, self.constant-shift), bond)
            err += loss
        for l, bound in self.channels:
            w = one_body_channels(l).cores
            first, e1 = _apply(w, x, bond)
            second, e2 = _apply(w, first, bond)
            y, loss = _round(_add(y, second, .5), bond)
            err += .5*(bound*e1 + e2) + loss
        rayleigh = overlap(x, y).real/norm2
        # Left QR on the difference avoids cancellation in <H²>-<H>².
        diff = list(_add(y, x, -rayleigh))
        for i in range(len(diff)-1):
            r = torch.linalg.qr(diff[i].flatten(0,1), mode='r').R
            diff[i+1] = (r @ diff[i+1].flatten(1)).reshape(len(r), 4, -1)
        return ElectronicAction(y, rayleigh+shift, diff[-1].norm()/norm2.sqrt(),
                                err, self.pair_remainder, bond)
