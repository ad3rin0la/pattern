"""Block reference discovery across small aligned Hermitian fragment problems."""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class Spectrum:
    energies: torch.Tensor
    states: torch.Tensor
    residuals: torch.Tensor
    basis: torch.Tensor
    batches: tuple
    projected: tuple = ()


@torch.no_grad()
def discover(h, seeds, *, tol=1e-7, width=4, rounds=3, capacity=12,
             ceiling=None, refresh=False, screen_ceiling=None):
    """Projected Ritz screening, independent residual pivots, batched enrichment.
    Seed columns are shared within one orbital frame and symmetry sector.
    Supply independent energy ceilings or refresh to detect wrong eigenstates.
    """
    if (h.ndim != 3 or min(h.shape) < 1 or h.size(1) != h.size(2)
            or seeds.ndim != 2 or seeds.size(0) != h.size(1) or not seeds.numel()
            or min(width,capacity) < 1 or rounds < 0 or not 0 < tol < float('inf')
            or not h.isfinite().all() or not seeds.isfinite().all()
            or not torch.allclose(h,h.mH)):
        raise ValueError("invalid aligned Hamiltonians or reference")
    def orth(x):
        q,s,_ = torch.linalg.svd(x,full_matrices=False)
        return q[:,s>s[0]*torch.finfo(s.dtype).eps*max(x.shape)]
    q = orth(seeds)
    if not q.size(1):
        raise ValueError("empty span")
    pending = torch.arange(len(h),device=h.device)
    states = h.new_empty(h.shape[:2])
    cap = torch.as_tensor(float('inf') if ceiling is None else ceiling,
                          device=h.device,dtype=h.real.dtype).expand(len(h))
    screen = cap if screen_ceiling is None else torch.minimum(cap, screen_ceiling)
    batches = []
    projected = []
    for step in range(rounds+1):
        if not refresh:
            projected.append((len(pending), q.size(1)))
            a = h[pending]
            _,c = torch.linalg.eigh(q.mH @ a @ q)
            v = q @ c[:,:,:1]
            hv = a @ v
            e = (v.mH @ hv).real
            r = hv-e*v
            ok = (r.flatten(1).norm(dim=1)<=tol) & (e.flatten()<=screen[pending])
            states[pending[ok]] = v[ok,:,0]
            pending = pending[~ok]
            residual = r[~ok,:,0].T
        if not len(pending):
            break
        select = torch.ones_like(pending,dtype=torch.bool)
        if not refresh and step < rounds:
            select.zero_()
            for _ in range(min(width,len(pending))):
                norms = residual.norm(dim=0).masked_fill(select,-1.)
                j = norms.argmax()
                if norms[j] <= tol:
                    break
                select[j] = True
                d = residual[:,j:j+1]/norms[j]
                residual = residual-d@(d.mH@residual)
            if not select.any():
                select.fill_(True)
        ids = pending[select]
        _,vectors = torch.linalg.eigh(h[ids])
        states[ids] = vectors[:,:,0]
        batches.append(ids)
        q = orth(torch.cat((states[ids].T,q),1))[:,:capacity]
        pending = pending[~select]
        if not len(pending):
            break
    v = states.unsqueeze(-1)
    hv = h @ v
    energy = (v.mH @ hv).real
    error = (hv-energy*v).flatten(1).norm(dim=1)
    if not ((error <= tol) & (energy.flatten()<=cap)).all():
        raise ArithmeticError("fragment failed independent acceptance")
    return Spectrum(energy.flatten(),states,error,q,tuple(batches),tuple(projected))
