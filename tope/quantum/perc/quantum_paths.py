"""Small-fragment SU(2) references and finite-bead equilibrium sampling."""
import math
import torch
from torch import nn
from .mps_solver import su2_dmrg
from .compression.spin_tree import _permutation


def tree_reference(terms, sites, positions, *, max_dimension=1024, **options):
    """Return a physical-order reference column plus the adaptive tree audit."""
    if math.prod(s.dim for s in sites) > max_dimension:
        raise ValueError("fragment exceeds dense history limit")
    audit = su2_dmrg(terms, sites, positions, engine="reference", **options)
    model = audit.model

    def contract(node):
        if node.leaf is not None:
            return node.leaf
        return torch.einsum("ia,jb,abc->ijc", contract(node.left),
                            contract(node.right), model._core(node)).flatten(0, 1)

    ids, signs = _permutation(sites, model.order)
    v = contract(model.root).flatten()
    state = torch.empty_like(v)
    state[ids] = signs * v
    return (state / state.norm())[:, None], audit


class ReferenceGenerator(nn.Module):
    """Generate low-rank rotation generators from differentiable bead features."""
    def __init__(self, features, dimension, rank=2, width=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(features, width), nn.Tanh(),
                                 nn.Linear(width, 2*dimension*rank))
        self.dimension, self.rank = dimension, rank

    def forward(self, features):
        factors = self.net(features).unflatten(-1, (2, self.dimension, self.rank))
        a, b = factors.unbind(-3)
        return a @ b.mT

    def loss(self, features, seed, h):
        """Variational training on a single normalized reference column."""
        g = self(features)
        v = torch.matrix_exp(g-g.mH) @ (seed / seed.norm())
        return (v.mH @ h @ v).real.mean()


class RingSampler:
    """Symmetric single-bead random walks, atomic units, leading bead axis.
    mass broadcasts against one bead. external(x) returns bead-averaged energy.
    """
    def __init__(self, provider, beta, mass, scale, *, external=None, generator=None):
        if not all(0 < v < math.inf for v in (beta, scale)):
            raise ValueError("invalid beta or proposal scale")
        self.provider, self.beta, self.mass = provider, beta, mass
        self.scale, self.external, self.generator = scale, external, generator

    def run(self, start, draws, *, warmup=0):
        if draws < 1 or warmup < 0 or start.ndim < 1 or not len(start):
            raise ValueError("invalid path or sample count")
        x = start.detach().clone()
        m = torch.as_tensor(self.mass, device=x.device, dtype=x.dtype)
        if not (m.isfinite() & (m > 0)).all() or (m*x[0]).shape != x[0].shape:
            raise ValueError("invalid masses")

        def evaluate(z, old):
            e, _, history = self.provider(z, old)
            delta = z - z.roll(1, 0)
            spring = len(z)*(m*delta.square()).sum()/(2*self.beta**2)
            offset = spring if self.external is None else spring + self.external(z)
            beads = history.beads if hasattr(history,"beads") else history.state_sine_bound.shape[1]
            if beads != len(z) or not (e+offset).isfinite().item():
                raise ValueError("invalid bead energy or count")
            return e+offset, history, offset

        def exact(z, offset):
            if hasattr(self.provider, "reference_energy"):
                return self.provider.reference_energy(z) + offset
            h, _ = self.provider.build(z)
            return torch.linalg.eigvalsh(h)[..., 0].sum()/len(z) + offset

        kwargs = dict(device=x.device, generator=self.generator)
        samples, accepted, audits = [], 0, 0
        with torch.no_grad():
            e, old, offset = evaluate(x, None)
            for i in range(warmup+draws):
                y = x.clone()
                j = torch.randint(len(x), (), **kwargs)
                y[j] += self.scale*torch.randn(x.shape[1:], dtype=x.dtype, **kwargs)
                f, new, other = evaluate(y, old)
                threshold = -torch.rand((), dtype=x.dtype, **kwargs).log()/self.beta
                # True delta lies in [f-new.error-e, f-e+old.error].
                if f-e+old.energy_bound <= threshold:
                    take = True
                elif f-e-new.energy_bound > threshold:
                    take = False
                else:
                    audits += 1
                    take = bool(exact(y, other)-exact(x, offset) <= threshold)
                if take:
                    x, e, old, offset = y, f, new, other
                if i < warmup:
                    self.scale *= math.exp((float(take)-.44)/(i+1)**.6)
                else:
                    accepted += int(take)
                    samples.append(x)
        return torch.stack(samples), old, dict(accepted=accepted, audits=audits, scale=self.scale)


class SmoothTransition:
    """Verlet adapter for two fixed charts with a smooth scalar switch.
    Evaluate both charts from fixed seeds to avoid dependence on the last step.
    """
    def __init__(self, left, right, switch):
        self.left, self.right, self.switch = left, right, switch

    @torch.enable_grad()
    def __call__(self, positions, previous=None):
        x = positions.detach().requires_grad_(True)
        t = self.switch(x).reshape(()).clamp(0, 1)
        w = t.square()*(3-2*t)
        dw = torch.autograd.grad(w, x)[0] if w.requires_grad else torch.zeros_like(x)
        w = w.detach()
        a, fa, ha = self.left(x, None)
        b, fb, hb = self.right(x, None)
        return (a+w*(b-a), fa+w*(fb-fa)-(b-a)*dw, (ha,hb))
