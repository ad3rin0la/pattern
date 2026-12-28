"""Grouped real SPD electronic response. Columns share a frame and operator
within a group only. Use a positive shift or remove Hodge zero modes first.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch
from torch import nn


def segmented(values, target, size):
    return values.new_zeros((size,) + values.shape[1:]).index_add(0, target, values)


class Generator(nn.Module):
    """Rank-aware sparse cell attention, equal-size Transformer blocks, content
    memory and a shared sinusoidal/Gaussian CPPN. Caller owns memory epochs.
    """
    def __init__(self, features, dimension, width=32, heads=4, ranks=5):
        super().__init__()
        self.embed = nn.Linear(features, width)
        self.rank = nn.Embedding(ranks, width)
        self.attend = nn.MultiheadAttention(width, heads, batch_first=True)
        self.context = nn.Linear(3*width, width)
        self.output = nn.Linear(2*width, dimension)

    def forward(self, features, ranks, edges, blocks, memory):
        # blocks partitions all cells exactly once; edges are directed.
        x = self.embed(features) + self.rank(ranks)
        if not torch.equal(blocks.flatten().sort().values, torch.arange(len(x), device=x.device)):
            raise ValueError("blocks must partition cells")
        src, dst = edges
        scale = x.size(-1)**-.5
        logits = (x[src]*x[dst]).sum(-1)*scale
        peak = logits.new_full((len(x),), -torch.inf).scatter_reduce(0, dst, logits, 'amax')
        w = (logits-peak[dst]).exp()
        alpha = w / segmented(w, dst, len(x))[dst]
        x = x + segmented(alpha[:, None]*x[src], dst, len(x))
        q = x[blocks]
        y = self.attend(q, q, q, need_weights=False)[0]
        local = segmented(y.flatten(0, 1), blocks.flatten(), len(x))
        if memory.ndim == 3:
            scores = (scale*x[:, None] @ memory.mT).softmax(-1)
            read = (scores @ memory).squeeze(1)
        else:
            read = (scale*x @ memory.T).softmax(-1) @ memory
        z = self.context(torch.cat((x, local, read), -1))
        return self.output(torch.cat((z.sin(), (-z.square()).exp()), -1)), z

    @staticmethod
    @torch.no_grad()
    def write(memory, slots, validated):
        """One atomic epoch. Concurrent proposals to the same slot are averaged."""
        sums = segmented(validated, slots, len(memory))
        counts = segmented(validated.new_ones(len(slots)), slots, len(memory))[:, None]
        return torch.where(counts > 0, sums/counts.clamp_min(1), memory)


def block_green(a, b, coarse, steps):
    """Two-level Galerkin solve in span(P,B,AB,...). P has full column rank."""
    if coarse is None:
        coarse = b[:, :, :0]
    elif coarse.shape[-1]:
        coarse = torch.linalg.qr(coarse, mode='reduced').Q
    # Orthogonalize the growing block Krylov space via rank-revealing SVD.
    blocks = [coarse]
    v = b
    for _ in range(steps):
        blocks.append(v)
        if sum(t.size(-1) for t in blocks) >= a.size(-1):
            break
        v = a @ v
        v = v / v.norm(dim=1, keepdim=True).clamp_min(torch.finfo(v.dtype).tiny)
    u, s, _ = torch.linalg.svd(torch.cat(blocks, -1), full_matrices=False)
    active = s > s[:, :1]*torch.finfo(s.dtype).eps*a.size(-1)
    q = u * active[:, None]
    small = q.mT @ a @ q + torch.diag_embed((~active).to(a.dtype))
    return q @ torch.linalg.solve(small, q.mT @ b)


@dataclass
class Response:
    state: torch.Tensor
    ranks: torch.Tensor
    fallback: torch.Tensor
    residual: torch.Tensor


@torch.no_grad()
def correct(a, rhs, seed, *, tol=1e-7, limit=8, steps=3, coarse=None):
    """A[G,D,D], RHS and generated seed[G,D,N]. Absolute column tolerance.
    No gradient through rank choices. Use stationary_energy for derivatives.
    """
    if (rhs.ndim != 3 or rhs.shape != seed.shape or min(rhs.shape) < 1
            or a.shape != (*rhs.shape[:2], rhs.size(1)) or a.is_complex()
            or not 0 < tol < float('inf') or limit < 1 or steps < 1
            or not all(t.isfinite().all() for t in (a, rhs, seed))
            or not torch.allclose(a, a.mT)):
        raise ValueError("invalid real SPD response inputs")
    # Avoid a full factorization when diagonal dominance certifies positivity.
    diag = a.diagonal(dim1=-2, dim2=-1)
    dominant = (2*diag > a.abs().sum(-1)).all(-1)
    factor = torch.linalg.cholesky(a[~dominant]) if (~dominant).any() else None
    residual = rhs - a @ seed
    u, s, vt = torch.linalg.svd(residual, full_matrices=False)
    # Retain enough directions for a global Frobenius tail <= tol per group.
    tail = s.square().flip(-1).cumsum(-1).flip(-1)
    ranks = (tail > tol**2).sum(-1).clamp_max(limit)
    x = seed.clone()
    for k in ranks.unique().tolist():
        if k:
            idx = ranks == k
            response = block_green(a[idx], u[idx, :, :k],
                                   None if coarse is None else coarse[idx], steps)
            x[idx] += response @ (s[idx, :k, None]*vt[idx, :k])
    err = (rhs - a @ x).norm(dim=1)
    failed = (err > tol) | ~err.isfinite()
    # Pack only failed columns per group, reusing each factorization.
    offsets = (~dominant).long().cumsum(0)-1
    for g in failed.any(-1).nonzero().flatten().tolist():
        mask = failed[g]
        chol = torch.linalg.cholesky(a[g]) if dominant[g] else factor[offsets[g]]
        x[g][:, mask] = torch.cholesky_solve(rhs[g][:, mask], chol)
    err = (rhs - a @ x).norm(dim=1)
    if not err.isfinite().all() or (err > tol).any():
        raise ArithmeticError("response failed residual audit")
    return Response(x, ranks, failed, err)


def stationary_energy(a, rhs, x):
    """Quadratic response energy reduced over coordinates, regions and groups."""
    return (x * (.5*(a @ x)-rhs)).sum(1).sum(1).sum()


def forces(energy, local_positions, atom_ids, n_atoms):
    """Differentiate local coordinate copies, summing overlapping atom forces."""
    grad, = torch.autograd.grad(energy, local_positions)
    return segmented(-grad.reshape(-1, 3), atom_ids.flatten(), n_atoms)


def fragments(jobs, workers=2):
    """Independent CPU PERC sector-DMRG jobs (terms, occupations, options)."""
    from .correlated import sector_dmrg

    def solve(job):
        terms, occ, options = job
        return sector_dmrg(terms, occ, **options)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(solve, jobs))


def parallel_step(model, features, ranks, edges, blocks, memory, slots,
                  a, rhs, positions, atom_ids, n_atoms, **controls):
    """Cells in group-major order. Build A and RHS from positions before calling.
    Only publish the returned memory after external physical acceptance.
    """
    guess, latent = model(features, ranks, edges, blocks, memory)
    if guess.shape != (rhs.size(0)*rhs.size(2), rhs.size(1)):
        raise ValueError("expected one generator output per column")
    seed = guess.reshape(rhs.size(0), rhs.size(2), rhs.size(1)).mT
    result = correct(a, rhs, seed, **controls)
    energy = stationary_energy(a, rhs, result.state)
    force = forces(energy, positions, atom_ids, n_atoms)
    if not force.isfinite().all() or not energy.isfinite():
        raise ArithmeticError("nonfinite observables")
    return result, energy.detach(), force, model.write(memory, slots, latent)
