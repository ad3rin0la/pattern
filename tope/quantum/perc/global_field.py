"""Shared, opt-in PERC global fields. No dense N-by-N kernel or Fock matrix required.

Charts, ranks and memory updates are outside energy differentiation. All
energies from torch channels are scalar functions of the current geometry.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn


@dataclass
class FactorizedField:
    """K = U G U^H, with G either a diagonal vector or a small matrix."""
    basis: torch.Tensor
    kernel: torch.Tensor

    def aggregate(self, source):
        return self.basis.mH @ source

    def propagate(self, field):
        if self.kernel.ndim == 1:
            return self.kernel * field if field.ndim == 1 else self.kernel[:, None] * field
        return self.kernel @ field

    def reconstruct(self, field):
        return self.basis @ field

    def apply(self, source):
        return self.reconstruct(self.propagate(self.aggregate(source)))


class CollectiveDensity:
    """Real symmetric DF factors L[x,p,q] in an orthonormal orbital basis
    for second quantization; AO factors are also supported for RHF J/K.
    THC factors use L[x,p,q] = sum_u B[u,x] X[p,u] X[q,u].
    """
    def __init__(self, factors):
        if factors.ndim != 3 or factors.shape[1] != factors.shape[2]:
            raise ValueError("expected (rank, orbitals, orbitals)")
        if factors.is_complex() or not torch.isfinite(factors).all() or not torch.allclose(factors, factors.mT):
            raise ValueError("real symmetric finite factors required")
        self.factors = factors

    @classmethod
    def from_eri_factors(cls, factors):
        return cls(factors.matrices())

    @classmethod
    def thc(cls, x, b):
        return cls(torch.einsum("pu,qu,ux->xpq", x, x, b))

    @property
    def shape(self):
        return (self.factors.shape[1],) * 4

    def is_complex(self):
        return False

    def aggregate(self, density):
        return torch.einsum("xpq,qp->x", self.factors, density)

    def reconstruct(self, field):
        return torch.einsum("xpq,x->pq", self.factors, field)

    def coulomb(self, p):
        return self.reconstruct(self.aggregate(p))

    def jk(self, p):
        return self.coulomb(p), torch.einsum("xpr,rs,xqs->pq", self.factors, p, self.factors)

    def normal_order_core(self, h):
        return h - .5 * (self.factors @ self.factors).sum(0)

    def actions(self, one_body_action):
        """Return Q_alpha action callbacks, not many-electron matrices.
        one_body_action(A, psi) implements sum A[p,q] a†_p a_q on psi.
        """
        return tuple(lambda psi, a=a: one_body_action(a, psi) for a in self.factors)

    def hamiltonian_action(self, h, one_body_action, psi):
        out = one_body_action(self.normal_order_core(h), psi)
        for q in self.actions(one_body_action):
            out = out + .5 * q(q(psi))
        return out


class THCDensity:
    """THC J/K via auxiliary density fields, no four-index ERI or DF expansion."""
    def __init__(self, x, b):
        if x.ndim != 2 or b.ndim != 2 or x.shape[1] != b.shape[0]:
            raise ValueError("invalid THC factors")
        if x.is_complex() or b.is_complex() or not torch.isfinite(x).all() or not torch.isfinite(b).all():
            raise ValueError("real finite THC factors required")
        self.x, self.b = x, b

    @property
    def shape(self):
        return (self.x.shape[0],) * 4

    def is_complex(self):
        return False

    def jk(self, p):
        d = self.x.T @ p @ self.x
        j = (self.x * (self.b @ (self.b.T @ d.diagonal()))) @ self.x.T
        k = self.x @ ((self.b @ self.b.T) * d) @ self.x.T
        return j, k

    def coulomb(self, p):
        q = (self.x * (p @ self.x)).sum(0)
        return (self.x * (self.b @ (self.b.T @ q))) @ self.x.T


def collective_cumulants(actions, psi):
    """First moment and ordered connected covariance from normalized psi.
    Gram covariance retains the imaginary commutator information.
    Action callbacks may operate on vectors; no Fock-space matrix is built.
    """
    if not torch.allclose(torch.vdot(psi.flatten(), psi.flatten()).real, psi.real.new_tensor(1.)):
        raise ValueError("normalized state required")
    if not actions:
        raise ValueError("at least one channel required")
    a = torch.stack([op(psi).flatten() for op in actions])
    means = a @ psi.flatten().conj()
    d = a - means[:, None] * psi.flatten()
    return means, d.conj() @ d.T


class OperatorMemory:
    """Bounded residual-driven one-body dictionary (optionally weighted HS metric).
    A versioned frame key is mandatory; never silently reuse across orbital gauges.
    This is a deterministic DNC-compatible bank, not a trained neural controller.
    """
    def __init__(self, max_channels=32, tolerance=1e-9, weights=None):
        if max_channels < 1 or not math.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("invalid memory controls")
        self.max_channels, self.tolerance = max_channels, tolerance
        self.banks = {}
        if weights is not None and (weights.is_complex() or not torch.isfinite(weights).all()
                                    or (weights <= 0).any()):
            raise ValueError("strictly positive real physical weights required")
        self.weights = None if weights is None else weights.detach().clone()

    def inner(self, a, b):
        if a.shape != b.shape:
            raise ValueError("operator frame shape mismatch")
        if self.weights is not None:
            if self.weights.shape != a.shape:
                raise ValueError("weight shape mismatch")
            b = self.weights.to(b.real)*b
        return torch.vdot(a.flatten(), b.flatten())

    def norm(self, a):
        return self.inner(a,a).real.clamp_min(0).sqrt()

    def residual(self, key, value):
        residual = value
        for _ in range(2):
            for q in self.banks.get(key, ()):
                residual = residual - self.inner(q, residual) * q
        return residual

    @torch.no_grad()
    def discover(self, key, value):
        if not torch.isfinite(value).all():
            raise ValueError("nonfinite candidate")
        bank = self.banks.setdefault(key, [])
        residual = self.residual(key, value)
        error = float(self.norm(residual))
        if error > self.tolerance and len(bank) < self.max_channels:
            bank.append((residual / error).detach().clone())
        return float(self.norm(self.residual(key, value)))

    def lie_closure(self, key, seeds, orders):
        """One-body Lie closure, no Fock enumeration. Reports unretained residual,
        not a bound on many-body closure. i[A,B] keeps Hermitian generators.
        """
        seeds = tuple(a.to(torch.complex128 if a.dtype in (torch.float64, torch.complex128) else torch.complex64)
                      for a in seeds)
        if not seeds or orders < 0 or any(a.ndim != 2 or not torch.allclose(a, a.mH) for a in seeds):
            raise ValueError("Hermitian one-body seeds required")
        report = []
        for order in range(orders+1):
            old = tuple(self.banks.get(key, ()))
            candidates = seeds if order == 0 else (1j*(a@b-b@a) for a in old for b in seeds)
            error = max((self.discover(key, a) for a in candidates), default=0.)
            n = len(self.banks[key])
            report.append((n-len(old), error))
            if n == len(old):
                break
        return report


def spectral_grid(source, multiplier):
    """Periodic grid-to-grid spectral propagation (caller-supplied kernel,
    normalization and zero mode). Not a complete particle-mesh Ewald solver."""
    dims = tuple(range(source.ndim))
    if source.shape != multiplier.shape:
        raise ValueError("grid and multiplier must have matching shapes")
    result = torch.fft.ifftn(torch.fft.fftn(source, dim=dims)*multiplier, dim=dims)
    if source.is_complex():
        return result
    if not torch.allclose(result.imag, torch.zeros_like(result.imag), atol=1e-6 if source.dtype == torch.float32 else 1e-12):
        raise ValueError("spectral kernel does not preserve real fields")
    return result.real


def hodge_green(hodge, source, *, shift=1., rtol=1e-9, maxiter=3000):
    """Use Pattern's weighted MatrixFreeHodge in original coordinates.
    Solve M(Delta+shift I)x=M source using CG; CPU diagnostic, no autograd.
    Return x and an a posteriori error bound in the M norm."""
    import numpy as np
    from scipy.sparse.linalg import LinearOperator, cg
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError("positive shift required")
    s = np.asarray(source, dtype=float)
    if s.shape != (hodge.n,) or not np.isfinite(s).all():
        raise ValueError("invalid real source")
    metric = hodge.metrics[hodge.rank]
    op = LinearOperator((hodge.n, hodge.n), matvec=lambda v: metric.apply(hodge.apply(v)+shift*v))
    x, status = cg(op, metric.apply(s), rtol=rtol, atol=0., maxiter=maxiter)
    residual = s-hodge.apply(x)-shift*x
    error = math.sqrt(max(0., float(residual @ metric.apply(residual))))/shift
    if status or not math.isfinite(error):
        raise RuntimeError("Hodge solve failed")
    return x, error


@dataclass(frozen=True)
class CompressionBudget:
    """Conditional analytic-tail certificate (not empirical fit or theorem proof)."""
    amplitude: float
    decay: float
    assembly: float
    multiplicity: int
    degree: int

    def rank_bound(self, epsilon):
        if not all(math.isfinite(x) and x > 0 for x in
                   (epsilon, self.amplitude, self.decay, self.assembly, self.multiplicity, self.degree)):
            raise ValueError("positive finite parameters required")
        k = max(0, math.ceil(math.log(self.assembly*self.amplitude /
                     (epsilon*(-math.expm1(-self.decay))))/self.decay))
        rank = self.multiplicity * sum((i+1)**(self.degree-1) for i in range(k+1))
        return k, rank


class GlobalFieldEngine:
    """One shared interface for sources, physical operators and operator memory.
    External charts stay fixed during force evaluation; no automatic rank swaps.
    """
    def __init__(self, memory=None):
        self.memory = memory if memory is not None else OperatorMemory()

    @staticmethod
    def propagate(operator, source):
        return operator.apply(source)

    @staticmethod
    def interaction_energy(operator, source):
        return .5 * torch.vdot(source.flatten(), operator.apply(source).flatten()).real

    @staticmethod
    def multipole(operator, geometry, source):
        # Reuses Pattern's fixed GlobalComplex/HierarchicalOperator chart.
        return operator.apply(geometry, source)

    spectral = staticmethod(spectral_grid)
    hodge = staticmethod(hodge_green)
    cumulants = staticmethod(collective_cumulants)
    density = staticmethod(CollectiveDensity)
    thc = staticmethod(THCDensity)

    @staticmethod
    def reference_options(fixed_pivots, **options):
        # Existing native analytic derivative path differentiates the same factors.
        if fixed_pivots is None or not len(fixed_pivots):
            raise ValueError("freeze a nonempty pivot chart before evaluating forces")
        if set(options) & {"eri_format", "fixed_pivots", "backend", "screening_threshold"}:
            raise ValueError("unsafe override of fixed factor chart")
        return dict(options, eri_format="cholesky", backend="cpp",
                    fixed_pivots=tuple(fixed_pivots), screening_threshold=0.)

    @staticmethod
    def pooled(features):
        return features.mean(0)

    @staticmethod
    def energy_forces(energy, positions, *, training=False):
        with torch.enable_grad():
            r = positions if positions.requires_grad else positions.detach().requires_grad_(True)
            e = energy(r)
            f, = torch.autograd.grad(e, r, create_graph=training)
        return e, -f


class GlobalCCANN(nn.Module):
    """Experimental global-only scalar CCANN chart, O(N width²) work.
    Invariant centered radial features + collective tensor contractions;
    learned energy is extensive in pooled atom count, not size-consistent.
    Random weights; no chemical accuracy or universal expressivity implied.
    """
    def __init__(self, width=32, engine=None):
        super().__init__()
        self.engine = engine if engine is not None else GlobalFieldEngine()
        self.atoms = nn.Embedding(119, width)
        self.local = nn.Sequential(nn.Linear(width+1, width), nn.SiLU(), nn.Linear(width, width))
        self.update = nn.Sequential(nn.Linear(2*width, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, z, r):
        if not len(z) or r.shape != (len(z), 3) or z.dtype != torch.long or ((z<1)|(z>118)).any():
            raise ValueError("invalid atoms")
        radial = (r-r.mean(0)).square().sum(-1, keepdim=True)
        h = self.local(torch.cat((self.atoms(z), torch.log1p(radial)), dim=1))
        q = self.engine.pooled(h)
        return self.update(torch.cat((h, q.expand_as(h)), dim=1)).sum()

    def predict(self, z, r, *, training=False):
        return self.engine.energy_forces(lambda x: self(z, x), r, training=training)
