"""Device-local selected Ritz solve and tensor-train purification."""
from dataclasses import dataclass
from math import prod

import torch
from torch import nn
from ..gyro_dnc import GyroMemory


@dataclass
class TensorPurification:
    """Cores have (left, physical, right) axes. Final right index is ancilla."""
    cores: tuple
    discarded: torch.Tensor

    def rounded(self, bond):
        """Right-canonicalize and truncate an existing train without dense expansion."""
        if bond < 1 or not self.cores or self.cores[0].shape[0] != 1:
            raise ValueError('Invalid tensor train')
        cores = list(self.cores)
        for i in range(len(cores)-1, 0, -1):
            a = cores[i]
            q, r = torch.linalg.qr(a.flatten(1).mH, mode='reduced')
            cores[i] = q.mH.reshape(-1, *a.shape[1:])
            cores[i-1] = cores[i-1] @ r.mH
        norm = cores[0].norm()
        if not torch.isfinite(norm) or norm <= 0:
            raise ValueError('Invalid train norm')
        cores[0] = cores[0]/norm
        loss = norm.new_zeros(())
        for i in range(len(cores)-1):
            a = cores[i]
            u, s, vh = torch.linalg.svd(a.flatten(0, 1), full_matrices=False)
            loss = loss + s[bond:].square().sum()
            cores[i] = u[:, :bond].reshape(*a.shape[:2], -1)
            nxt = cores[i+1]
            cores[i+1] = ((s[:bond, None]*vh[:bond]) @ nxt.flatten(1)).reshape(
                -1, *nxt.shape[1:])
        cores[-1] = cores[-1]/cores[-1].norm()
        return TensorPurification(tuple(cores), loss)

    def factor(self):
        x = self.cores[0].squeeze(0)
        for core in self.cores[1:]:
            x = (x @ core.flatten(1)).reshape(-1, core.size(-1))
        return x

    def local(self, site):
        """One-site marginal without materializing the global state."""
        if not 0 <= site < len(self.cores):
            raise IndexError(site)
        left = self.cores[0].new_ones(1, 1)
        for a in self.cores[:site]:
            left = torch.einsum('ij,iar,jas->rs', left, a, a.conj())
        last = self.cores[-1]
        right = torch.eye(last.size(-1), device=last.device, dtype=last.dtype)
        for a in reversed(self.cores[site+1:]):
            right = torch.einsum('iar,jas,rs->ij', a, a.conj(), right)
        a = self.cores[site]
        return torch.einsum('ij,iar,jbs,rs->ab', left, a, a.conj(), right)


def compress(x, dims, bond):
    """TT-SVD of a physical-by-ancilla factor. Loss is pre-renormalization."""
    if (not dims or min(dims) < 1 or bond < 1 or x.ndim != 2
            or prod(dims) != len(x) or not torch.isfinite(x).all()):
        raise ValueError('Invalid factor or tensor dimensions')
    norm = x.norm()
    if not norm > 0:
        raise ValueError('Zero purification')
    x = x / norm
    loss = norm.new_zeros(())
    cores = []
    left = 1
    for d in dims[:-1]:
        u, s, vh = torch.linalg.svd(x.reshape(left*d, -1), full_matrices=False)
        rank = min(bond, len(s))
        loss = loss + s[rank:].square().sum()
        cores.append(u[:, :rank].reshape(left, d, rank))
        x = s[:rank, None]*vh[:rank]
        left = rank
    cores.append((x/x.norm()).reshape(left, dims[-1], -1))
    return TensorPurification(tuple(cores), loss)


def descriptors(h):
    """Determinant keys in a fixed occupation basis, independent of CI labels."""
    d = h.diagonal().real
    gap = d - d.min()
    coupling = h.index_select(1, d.argmin().reshape(1)).flatten().abs()
    coupling = coupling.masked_fill(gap == 0, 0)
    return torch.stack((gap/(1+gap), torch.log1p(100*coupling),
                        torch.log1p(100*coupling/(gap+.01))), dim=1)


class ReferenceController(nn.Module):
    """Recurrent GyroMemory reads with differentiable erase/add scratch writes.

    Slots correspond to determinants. Scratch is reset on every geometry.
    Discrete top-k and Davidson iterations stay outside the training graph.
    """
    def __init__(self, size):
        super().__init__()
        self.bank = GyroMemory(size, 3, init_radius=0.)
        self.bank._non_persistent_buffers_set.add("M")
        self.cell = nn.GRUCell(6, 16)
        self.interface = nn.Linear(16, 15)
        self.score = nn.Linear(6, 1)

    def forward(self, keys):
        if keys.shape != self.bank.M.shape:
            raise ValueError('Controller and determinant counts differ')
        self.bank.M = self.bank.ball.expmap0(keys.detach()*.25)
        scratch = torch.zeros_like(keys)
        hidden = keys.new_zeros(16)
        read = keys.new_zeros(6)
        usage = keys.new_zeros(len(keys))
        precedence = usage
        previous = usage
        links = keys.new_zeros(len(keys), len(keys))
        for _ in range(3):
            hidden = self.cell(read, hidden)
            query, erase, add, strength, gates = self.interface(hidden).split([3,3,3,1,5])
            w = self.bank.read_weights(self.bank.ball.expmap0(query),
                                       1 + torch.nn.functional.softplus(strength))
            # Usage-sorted allocation, temporal links and directional reads.
            used, order = usage.sort()
            prefix = torch.cat((used.new_ones(1), used[:-1])).cumprod(0)
            allocation = torch.zeros_like(used).scatter(0, order, (1-used)*prefix)
            allocate, enable = gates[:2].sigmoid().unbind()
            write = enable*(allocate*allocation + (1-allocate)*w)
            usage = usage + (1-usage)*write
            links = ((1-write[:, None]-write[None, :])*links
                     + write[:, None]*precedence[None, :])
            links = links - links.diagonal().diag()
            precedence = (1-write.sum())*precedence + write
            mode = gates[2:].softmax(0)
            w = mode[0]*w + mode[1]*(links @ previous) + mode[2]*(links.T @ previous)
            previous = w / w.sum().clamp_min(1e-12)
            gate = write[:, None]
            scratch = scratch*(1-gate*erase.sigmoid()) + gate*add.tanh()
            read = torch.cat((self.bank.read(w), w @ scratch))
        return self.score(torch.cat((keys, scratch), 1)).flatten()


def train_controller(model, examples, epochs=40):
    """Fit to excited determinant probability conditional on leaving the seed."""
    samples = []
    for h, ci in examples:
        weight = ci.detach().abs().flatten().square().clone()
        seed = h.diagonal().real.argmin()
        weight[seed] = 0
        if weight.sum() > 0:
            samples.append((descriptors(h).detach(), weight/weight.sum(), seed))
    if not samples or epochs < 1:
        raise ValueError('Need correlated training examples and positive epochs')
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=.03)
    history = []
    for _ in range(epochs):
        opt.zero_grad()
        losses = []
        for keys, target, seed in samples:
            logits = model(keys)
            logits = logits.scatter(0, seed.view(1), -1e6)
            losses.append(-(target*logits.log_softmax(0)).sum())
        loss = torch.stack(losses).mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite controller loss')
        loss.backward()
        opt.step()
        history.append(loss.detach())
    model.eval()
    return torch.stack(history)


@torch.no_grad()
def solve_tensor(h, dims, *, controller=None, k=12, bond=16, steps=40,
                 tol=1e-7, fallback=True, max_bond=None):
    """Selected Davidson iteration. Energy and residual refer to compressed output.

    Inputs and outputs use the Hamiltonian's units. A small residual does not
    exclude a disconnected lower eigenstate. Use a separate spectral audit.
    """
    if (h.ndim != 2 or h.size(0) != h.size(1) or not torch.isfinite(h).all()
            or not torch.allclose(h, h.mH) or not 1 <= k <= len(h)
            or steps < 0 or not tol > 0 or prod(dims) != len(h)):
        raise ValueError('Invalid Hermitian problem or solver controls')
    d = h.diagonal().real
    scores = -d if controller is None else controller(descriptors(h))
    scores = scores.clone()
    scores[d.argmin()] = torch.inf
    chosen = scores.topk(k).indices
    q = h.new_zeros(len(h), k)
    q[chosen, torch.arange(k, device=h.device)] = 1
    for iteration in range(steps+1):
        hq = h @ q
        energies, u = torch.linalg.eigh(q.mH @ hq)
        e = energies[0]
        v = q @ u[:, 0]
        r = hq @ u[:, 0] - e*v
        if r.norm() <= tol or iteration == steps or q.size(1) == len(h):
            break
        z = r / (d-e).clamp_min(1e-6)
        for _ in range(2):
            z = z - q @ (q.mH @ z)
        if z.norm() < torch.finfo(d.dtype).eps:
            break
        q = torch.cat((q, (z/z.norm())[:, None]), dim=1)
    dense = bool(r.norm() > tol)
    if dense:
        if not fallback:
            raise RuntimeError('Davidson failed to converge')
        v = torch.linalg.eigh(h)[1][:, 0]
    cap = bond if max_bond is None else max_bond
    if not 1 <= bond <= cap:
        raise ValueError('Invalid bond range')
    attempts = []
    while True:
        state = compress(v[:, None], dims, bond)
        x = state.factor().flatten()
        hx = h @ x
        energy = torch.vdot(x, hx).real
        residual = (hx-energy*x).norm()
        attempts.append((bond, energy, residual))
        if residual <= tol or bond == cap:
            break
        bond = min(2*bond, cap)
    return dict(state=state, energy=energy, residual=residual, iterations=iteration+1,
                fallback=dense, accepted=bool(residual <= tol), selected=chosen,
                attempts=attempts)
