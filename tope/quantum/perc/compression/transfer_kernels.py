"""Fixed-chart real transfer kernels for PERC SU(2) product environments."""
import torch


def transfer(left, right, core):
    """L[t,a,b] R[t,c,d] C[a,c,e] C[b,d,f] -> M[t,e,f].

    Three staged batched matrix products, without a Kronecker operator.
    Supports rectangular bond dimensions and arbitrary (including
    nonsymmetric) real input messages; no symmetry assumption.
    """
    a,c,e = core.shape
    t = left.shape[0]
    x = (left.transpose(1,2) @ core.reshape(a,c*e)).reshape(t,a,c,e)
    y = (right.transpose(1,2) @ x.transpose(1,2).reshape(t,c,a*e))
    y = y.reshape(t,c,a,e).transpose(1,2).reshape(t,a*c,e)
    return y.transpose(1,2) @ core.reshape(a*c,e)


def product_local_matrix(left, right, outside, basis, weights):
    """One graphable assembly/reduction/projection region per term chunk.

    Uses native PyTorch contractions, not a custom fused CUDA kernel.
    The coefficient axis is reduced before the final basis projection.
    """
    p = basis.shape[-1]
    v = torch.einsum("tab,tcd,tef,bdfq,t->aceq",
                     left,right,outside,basis,weights)
    return basis.reshape(-1,p).T @ v.reshape(-1,p)


def static_ritz(metric, h, old, threshold=1e-8):
    """Fixed-size generalized Ritz solve, with deferred device audit flags.

    Discarded metric eigenvectors are excluded by a diagonal penalty above
    the retained matrix spectral radius. No boolean indexing or host scalar
    reads. Eigensolver calls themselves may still synchronize on CUDA.
    Returns (accepted_or_old, valid). Caller MUST inspect valid before
    accepting a sweep. No gradients through the variational optimization.
    """
    finite = torch.isfinite(metric).all() & torch.isfinite(h).all()
    hermitian = ((h-h.T).abs() <= threshold + threshold*h.T.abs()).all()
    # Prevent invalid data from reaching the backend eigensolver.
    m = torch.where(finite, metric, torch.eye(len(old),device=old.device,dtype=old.dtype))
    h = torch.where(finite, h, torch.zeros_like(h))
    scale = m.diagonal().clamp_min(1e-24).rsqrt()
    normalized = scale[:,None]*m*scale
    ev,u = torch.linalg.eigh((normalized+normalized.T)*.5)
    keep = ev > (ev[-1]*1e-12).clamp_min(1e-16)
    q = scale[:,None]*u*torch.where(keep,ev.clamp_min(1e-16).rsqrt(),0.)
    a = q.T @ ((h+h.T)*.5) @ q
    penalty = a.abs().sum(dim=1).amax() + 1.
    a = a + torch.diag((~keep).to(a.dtype)*penalty)
    _,v = torch.linalg.eigh(a)
    candidate = q @ v[:,0]
    dc,do = candidate @ m @ candidate, old @ m @ old
    ec = (candidate @ h @ candidate)/dc.clamp_min(1e-300)
    eo = (old @ h @ old)/do.clamp_min(1e-300)
    valid = (finite & hermitian & keep.any() & (dc>0) & (do>0) &
             torch.isfinite(ec) & torch.isfinite(eo))
    return torch.where(valid & (ec<=eo),candidate,old),valid
