"""Contract fixed MPS observables directly into nuclear derivative blocks."""
from itertools import product
import torch
from .mps_solver import fermion_string


def _channels(m):
    # Include channels whose coefficient vanishes at this geometry.
    for p, q in product(range(m), repeat=2):
        for a in range(2):
            yield (p,q), ((2*p+a,True),(2*q+a,False))
    for p,q,r,s in product(range(m), repeat=4):
        for a,b in product(range(2), repeat=2):
            i,j,k,l = 2*p+a,2*r+b,2*s+b,2*q+a
            if i != j and k != l:
                yield (p,q,r,s), ((i,True),(j,True),(k,False),(l,False))


@torch.no_grad()
def _means(state, strings):
    env = state[0].new_ones(len(strings), 1, 1)
    for site, ops in zip(state, zip(*strings)):
        env = torch.einsum('kab,api,kpq,bqj->kij', env, site.conj(), torch.stack(ops), site)
    return env[:,0,0]


def stationary_force(state, h, eri, nuclei, x, *, block=64):
    """Return Hartree and negative derivative w.r.t. x. Consumes the graph.

    Only a block of expectations is live. Dense AO/MO integrals and their
    reverse-mode workspaces still scale quartically with orbital count.
    """
    if not isinstance(block, int) or block < 1 or len(state) != 2*len(h):
        raise ValueError("Invalid block size or spin-site count")
    total = nuclei.detach().clone()
    force = -torch.autograd.grad(nuclei, x, retain_graph=True)[0]
    coeff, strings = [], []

    def flush():
        weights = _means(state, strings)
        values = torch.stack(coeff)
        total.add_(values.detach() @ weights)
        force.sub_(torch.autograd.grad(values, x, weights, retain_graph=True)[0])
        coeff.clear()
        strings.clear()

    for indices, factors in _channels(len(h)):
        coeff.append(h[indices] if len(indices)==2 else .5*eri[indices])
        strings.append(fermion_string(len(state), factors, dtype=h.dtype, device=h.device))
        if len(strings) == block:
            flush()
    if strings:
        flush()
    return total, force
