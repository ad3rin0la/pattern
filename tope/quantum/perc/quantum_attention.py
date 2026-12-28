"""Coordinate-only resolution gates and separate electronic renewal utilities."""
import math
import torch
from torch import nn
from .compression.smooth_resolution import smooth_gate


def connected_fragments(n, bonds, approved_cuts=(), cooperative=()):
    """Keep covalent components intact except explicitly approved single bonds.

    bonds contains (i,j,order). Return components and canonical cut endpoints.
    Callers supply chemical perception and link parameters.
    """
    parent = list(range(n))

    def root(i):
        if not 0 <= i < n:
            raise ValueError("invalid atom")
        while i != parent[i]:
            i = parent[i]
        return i

    cuts = {tuple(sorted(pair)) for pair in approved_cuts}
    seen = set()
    for i, j, order in bonds:
        pair = tuple(sorted((i, j)))
        root(i), root(j)
        if i == j or pair in seen or not math.isfinite(order) or order <= 0:
            raise ValueError("invalid bond")
        seen.add(pair)
        if pair in cuts:
            if order != 1:
                raise ValueError("only approved single bonds may be cut")
        else:
            parent[root(i)] = root(j)
    for i, j in cooperative:
        parent[root(i)] = root(j)
    if not cuts <= seen or any(root(i) == root(j) for i, j in cuts):
        raise ValueError("missing or internal boundary")
    groups = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    return tuple(map(tuple, groups.values())), tuple(sorted(cuts))


def spectral_target(frame, actions):
    """Orthonormal transported frame and weighted joint action columns."""
    return torch.linalg.matrix_norm(actions - frame @ (frame.mH @ actions))


class QuantumAttention(nn.Module):
    """Static sparse atom graph -> fragment tokens -> three tolerance ratios.

    First group is the permanent core. Remaining groups match adaptive_qmmm.
    Features include e.g. Z, fixed charges and reference descriptors.
    """
    def __init__(self, features, edges, groups, width=16, *, ccann=False):
        super().__init__()
        features = torch.as_tensor(features).detach().float()
        edges = torch.as_tensor(edges, dtype=torch.long).reshape(-1, 2)
        self.groups = tuple(tuple(g) for g in groups)
        if (len(groups) < 2 or not all(groups)
                or sorted(i for g in groups for i in g) != list(range(len(features)))
                or (edges < 0).any() or (edges >= len(features)).any()):
            raise ValueError("invalid graph or partition")
        self.register_buffer("features", features)
        self.register_buffer("edges", edges)
        self.register_buffer("membership", torch.tensor(
            [k for _, k in sorted((i, k) for k, g in enumerate(groups) for i in g)]))
        self.node = nn.Linear(features.shape[1], width)
        self.message = nn.Sequential(nn.Linear(2*width+1, width), nn.SiLU(),
                                     nn.Linear(width, width))
        self.cross = None
        if ccann:
            from tope.models.cc_attention import CCAttentionBlock
            self.cross = CCAttentionBlock(width, width, width, n_heads=2, n_ranks=2)
        self.context = nn.TransformerEncoderLayer(width, 2, 2*width, dropout=0.,
                                                  batch_first=True, activation="gelu")
        self.head = nn.Sequential(nn.Linear(2*width, 3), nn.Softplus())
        self.register_buffer("margin", torch.tensor(float("nan")))

    def forward(self, r):
        h = self.node(self.features)
        i, j = self.edges.T
        d2 = (r[i]-r[j]).square().sum(-1, keepdim=True)
        m = self.message(torch.cat((h[i], h[j], torch.log1p(d2)), -1))
        h = h.index_add(0, i, m/(1+d2))
        tokens = h.new_zeros(len(self.groups), h.size(1)).index_add(0, self.membership, h)
        tokens = tokens / h.new_tensor([len(g) for g in self.groups])[:, None]
        if self.cross is not None:
            incidence = torch.stack((torch.arange(len(h), device=h.device), self.membership))
            update, _ = self.cross(h, tokens, incidence, rank_s=0, rank_t=1)
            tokens = tokens + update
        z = self.context(tokens.unsqueeze(0))[0]
        return self.head(torch.cat((z[1:], z[:1].expand_as(z[1:])), -1))

    @torch.no_grad()
    def calibrate(self, predictions, targets, alpha=.1):
        """Split conformal upper margin. First axis indexes held-out systems."""
        if (predictions.shape != targets.shape or predictions.ndim != 3
                or predictions.shape[-1] != 3 or not 0 < alpha < 1
                or not torch.isfinite(targets).all() or (targets < 0).any()
                or not torch.isfinite(predictions).all()):
            raise ValueError("invalid calibration data")
        n = len(targets)
        k = math.ceil((n+1)*(1-alpha))
        if not 1 <= k <= n:
            raise ValueError("insufficient calibration systems")
        errors = (targets-predictions).flatten(1).amax(1)
        self.margin.copy_(errors.kthvalue(k).values.clamp_min(0))

    def gates(self, r):
        # Smooth upper approximation to maximum normalized discrepancy.
        score = torch.logsumexp(10*self(r), dim=-1)/10 + self.margin
        return smooth_gate(score, .75, 1.25)


LEVELS = ("MM", "HF", "DFT", "correlated", "geometric_dmrg")


def allocate(errors, costs):
    """[region, level, 3] upper error ratios and resolution/correlation/renewal costs."""
    if (errors.shape != costs.shape or errors.shape[-2:] != (len(LEVELS), 3)
            or not costs.is_floating_point()):
        raise ValueError("invalid allocation tables")
    valid = ((errors >= 0) & (errors <= 1) & (costs >= 0)).all(-1)
    total = costs.sum(-1)
    total = total.masked_fill(~valid | ~torch.isfinite(total), torch.inf)
    best, level = total.min(-1)
    return torch.where(best.isfinite(), level, -1)


@torch.no_grad()
def renew(level, keys, memory_keys, states, links, transport, residual, tolerance, solvers):
    """One compatible sector/basis bucket. Temporal links map reads to successors.

    Batched callbacks return converged states in the current gauge. No memory
    enters the conservative gate. Missing or failed solutions abort the update.
    """
    if ((level < 0) | (level >= len(LEVELS))).any() or not 0 <= tolerance < math.inf:
        raise ValueError("no feasible resolution")
    weights = (keys @ memory_keys.T / math.sqrt(keys.size(-1))).softmax(-1)
    read = weights + weights @ links
    guess = (transport @ (read / read.sum(-1, keepdim=True) @ states).unsqueeze(-1)).squeeze(-1)

    def failed(x):
        err = residual(x, level)
        if err.shape != level.shape:
            raise ValueError("one residual norm per region required")
        return ~torch.isfinite(x).all(-1) | ~torch.isfinite(err) | (err < 0) | (err > tolerance)

    pending = failed(guess)
    for k, name in enumerate(LEVELS):
        idx = torch.where(pending & (level == k))[0]
        if idx.numel():
            guess[idx] = solvers[name](idx, guess[idx])
    if failed(guess).any():
        raise RuntimeError("electronic residual audit failed")
    return guess, pending


def discrepancy_targets(energies, forces, reference_energy, reference_forces,
                        frame, actions, tolerances):
    """Per-candidate labels from common-zero charts and transported action frames."""
    scale = energies.new_tensor(tolerances)
    if scale.shape != (3,) or not ((scale > 0) & scale.isfinite()).all():
        raise ValueError("three positive finite tolerances required")
    return torch.stack(((energies-reference_energy).abs(),
                        torch.linalg.vector_norm(forces-reference_forces, dim=(-2, -1)),
                        spectral_target(frame, actions)), -1) / scale


def select_joint_plan(levels, errors, costs):
    """Choose among prevalidated whole-system plans, including cooperative effects.

    Each row specifies all region levels, three global error ratios and three
    total cost components. Reject infeasible plans before electronic dispatch.
    """
    if (levels.ndim != 2 or errors.shape != (len(levels), 3)
            or costs.shape != errors.shape or levels.dtype != torch.long
            or not costs.is_floating_point() or not len(levels)):
        raise ValueError("invalid joint tables")
    valid = ((levels >= 0) & (levels < len(LEVELS))).all(-1)
    valid &= ((errors >= 0) & (errors <= 1) & (costs >= 0)).all(-1)
    total = costs.sum(-1)
    total = total.masked_fill(~valid | ~total.isfinite(), torch.inf)
    if not total.isfinite().any():
        raise ValueError("no feasible joint plan")
    return levels[total.argmin()]
