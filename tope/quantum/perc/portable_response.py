"""Batched real, strictly diagonally dominant SPD response for CPU/CUDA/MPS.
Uses pivoted Gram-Schmidt and independent CG recurrences in a matrix kernel.
"""
import math
import torch
from .parallel_innovation import Response


def _cg(a, b, tol, steps):
    x = torch.zeros_like(b)
    r = p = b
    rr = r.square().sum(1, keepdim=True)
    for _ in range(steps):
        live = rr > tol**2
        if not live.any():
            break
        ap = a @ p
        denom = (p * ap).sum(1, keepdim=True)
        alpha = torch.where(live, rr / denom, 0.)
        x = x + alpha * p
        r = r - alpha * ap
        new = r.square().sum(1, keepdim=True)
        p = r + torch.where(live, new / rr, 0.) * p
        rr = new
    return x


@torch.no_grad()
def portable_correct(a, rhs, seed, *, tol=1e-5, limit=8, steps=16):
    if (rhs.ndim != 3 or min(rhs.shape) < 1 or rhs.shape != seed.shape
            or a.shape != (*rhs.shape[:2], rhs.size(1)) or limit < 1 or steps < 1
            or not math.isfinite(tol) or tol <= 0 or not rhs.is_floating_point()
            or not all(t.isfinite().all() for t in (a, rhs, seed))
            or not torch.allclose(a, a.mT)
            or not (2*a.diagonal(dim1=1, dim2=2) > a.abs().sum(2)).all()):
        raise ValueError("expected finite symmetric positive diagonally dominant groups")
    original = residual = rhs - a @ seed
    ranks = torch.zeros(len(a), device=a.device, dtype=torch.long)
    basis = []
    for _ in range(min(limit, *rhs.shape[1:])):
        norms = residual.square().sum(1)
        peak, pivot = norms.max(1)
        active = peak > (.5*tol)**2
        if not active.any():
            break
        v = residual.gather(2, pivot[:, None, None].expand(-1, rhs.size(1), 1))
        for q in basis:
            v = v - q @ (q.mT @ v)
        q = torch.where(active[:, None, None], v/v.norm(dim=1, keepdim=True), 0.)
        basis.append(q)
        ranks += active.long()
        residual = residual - q @ (q.mT @ residual)
    x = seed.clone()
    if basis:
        q = torch.cat(basis, 2)
        x += _cg(a, q, tol*.1, steps) @ (q.mT @ original)
    rem = rhs - a @ x
    failed = rem.norm(dim=1) > tol
    if failed.any():
        # Pack failures by group, padding only to the largest failure count.
        width = int(failed.sum(1).max())
        ids = failed.float().argsort(1, descending=True)[:, :width]
        ids = ids[:, None].expand(-1, rhs.size(1), -1)
        packed = (rem * failed[:, None]).gather(2, ids)
        x.scatter_add_(2, ids, _cg(a, packed, tol*.25, max(steps, 2*a.size(1))))
    err = (rhs-a@x).norm(dim=1)
    if not err.isfinite().all() or (err > tol).any():
        raise ArithmeticError("CG failed the physical residual check")
    return Response(x, ranks, failed, err)
