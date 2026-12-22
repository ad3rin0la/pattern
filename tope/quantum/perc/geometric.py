"""Optional dense-input geometric SCF accelerators and paired CI reference."""
from itertools import combinations
from math import comb

import torch
from torch import nn
from ..gyro_dnc import GyroMemory


class SCFMemory(nn.Module):
    """Trainable damping policy. One memory per trajectory, no pretrained weights."""
    def __init__(self, width=8, slots=16):
        super().__init__()
        self.encode = nn.Linear(3, width)
        self.attend = nn.TransformerEncoderLayer(width, 2, 4*width, dropout=0.)
        self.memory = GyroMemory(slots, width)
        self.head = nn.Linear(width, 1)

    def forward(self, features):
        key = self.encode(features)
        weights = self.memory.read_weights(self.memory.ball.expmap0(key), 2.)
        recalled = self.memory.read(weights)
        state = self.attend(torch.stack((key, recalled)))[0]
        return self.head(state).squeeze().sigmoid()

    @torch.no_grad()
    def damping(self, residual, distance, step):
        features = torch.stack((residual.log1p(), distance.log1p(),
                                residual.new_tensor(1./step))).to(self.memory.M)
        value = self(features)
        self.memory.write(self.memory.ball.expmap0(self.encode(features)),
                          self.memory.allocate())
        return .1 + .5*value.item()


def green_step(frame, target, overlap, x, incidence, damping):
    """Screened vertex Hodge inverse on orthonormal AO rows, then tangent projection."""
    if incidence.ndim != 2 or incidence.shape[1] != len(x):
        raise ValueError("incidence must have one column per orthonormal AO")
    root = overlap @ x
    q, t = root.T @ frame, root.T @ target
    coupling = t.T @ q
    if torch.linalg.svdvals(coupling).min() < 1e-7:
        return target
    delta = t @ coupling - q @ (coupling.T @ coupling)
    b = incidence.to(x)
    lap = b.T @ b
    direction = torch.linalg.solve(torch.eye(len(x), device=x.device, dtype=x.dtype)+lap, delta)
    trial = q + (1-damping)*(direction-q@(q.T@direction))
    return x @ torch.linalg.qr(trial, mode='reduced').Q


def orbital_paired_ci(h, eri, overlap, electrons, *, constant=0., max_iter=40,
                      tolerance=1e-7, max_states=256):
    """Optimize orthogonal orbitals and exact seniority-zero CI coefficients.

    Returns energy, AO orbitals, occupied-pair tuples, amplitudes, gradient norm.
    Real many-body interactions only. The orbital optimum can be local.
    """
    from .electronic import rhf
    n = len(h)
    from .manybody_hf import require_interaction
    require_interaction(eri)
    if not 0 < electrons <= 2*n or electrons % 2:
        raise ValueError("expected closed shell")
    if comb(n, electrons//2) > max_states or max_iter < 1 or tolerance <= 0:
        raise ValueError("paired CI size or optimization controls invalid")
    states = tuple(combinations(range(n), electrons//2))
    ref = rhf(h, eri, overlap, electrons).orbitals.detach()
    theta = torch.zeros_like(h, requires_grad=True)
    optimizer = torch.optim.LBFGS([theta], max_iter=max_iter, line_search_fn="strong_wolfe",
                                  tolerance_grad=tolerance/4, tolerance_change=1e-15)

    def solve():
        c = ref @ torch.matrix_exp(theta-theta.T)
        s, u = torch.linalg.eigh(overlap.detach())
        orth = ((u*s.sqrt()) @ u.T) @ c
        eye = torch.eye(2, device=h.device, dtype=h.dtype)
        frames = {a: torch.kron(orth[:,list(a)].contiguous(), eye) for a in states}
        one = c.T @ h.detach() @ c

        def entry(a, b):
            interaction = eri.transition(frames[a], frames[b])
            return interaction + (2*one.diag()[list(a)].sum() if a == b else 0.)
        matrix = torch.stack([torch.stack([entry(a,b) for b in states]) for a in states])
        e, v = torch.linalg.eigh(matrix)
        return e[0]+constant, c, v[:,0]

    def closure():
        optimizer.zero_grad()
        energy = solve()[0]
        theta.grad, = torch.autograd.grad(energy, theta)
        return energy
    optimizer.step(closure)
    closure()
    residual = theta.grad.norm()
    if not torch.isfinite(residual) or residual > tolerance:
        raise RuntimeError("paired CI orbital optimization did not converge")
    with torch.no_grad():
        energy, orbitals, amplitudes = solve()
    return energy, orbitals, states, amplitudes, residual
