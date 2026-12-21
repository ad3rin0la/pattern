"""Finite neutral molecules. Units: eV, angstrom, fs, atomic mass units."""
import math
import torch
from .foundation import PhysicalCCANN, pair_candidates
from .integrals import BOHR_PER_ANGSTROM
from .gradients import rhf_analytic_forces

EV_PER_HARTREE = 27.211386245988
ACCELERATION = 0.009648533215665


class PERCEN:
    """Closed-shell native RHF teacher. Override __call__ for other references."""

    def __init__(self, *, global_engine=None, fixed_pivots=None, **integral_options):
        self.global_engine = global_engine
        if global_engine is None:
            if fixed_pivots is not None or integral_options:
                raise ValueError("factor options require a global engine")
            self.integral_options = {}
        else:
            self.integral_options = global_engine.reference_options(fixed_pivots, **integral_options)

    def __call__(self, z, r):
        result, force, _ = rhf_analytic_forces(
            z.tolist(), r.detach().cpu().double().numpy() * BOHR_PER_ANGSTROM,
            **self.integral_options)
        return (result.energy.detach().to(r) * EV_PER_HARTREE,
                force.to(r) * (EV_PER_HARTREE * BOHR_PER_ANGSTROM))

    def labels(self, geometries):
        for z, r in geometries:
            e, f = self(z, r)
            yield z.detach().clone(), r.detach().clone(), e, f


class PERCCCANN(PhysicalCCANN):
    """PhysicalCCANN with inherited geometry-dependent expert routing."""

    def __init__(self, *args, global_field=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.global_field = global_field

    def forward(self, z, positions, cells=None, **kwargs):
        if self.global_field is not None:
            if cells is not None or kwargs:
                raise ValueError("global-only chart does not support explicit cells or fidelity options")
            return self.global_field(z, positions)
        if cells is None:
            raise ValueError("local CCANN requires candidate cells")
        return super().forward(z, positions, cells, **kwargs)

    def predict(self, z, r, *, training=False):
        if self.global_field is not None:
            return self.global_field.predict(z, r, training=training)
        return self.energy_forces(z, r, pair_candidates(len(z)), create_graph=training)

    def predict_frozen_weights(self, z, r, weights, *, training=False):
        """Evaluate a frozen, independently validated memory-generated chart.

        Hold weights fixed along a differentiable geometry path. Switching
        charts across MD steps is not generally conservative.
        """
        from torch.func import functional_call
        params=dict(self.named_parameters())
        replace={}
        for name,value in weights.items():
            if name not in params:raise ValueError("unknown CCANN parameter")
            p=params[name]
            v=torch.as_tensor(value.copy(),device=p.device,dtype=p.dtype)
            if v.shape!=p.shape or not torch.isfinite(v).all():raise ValueError("invalid CCANN weight")
            replace[name]=v.detach()
        if not r.requires_grad:r=r.detach().requires_grad_(True)
        e=functional_call(self,replace,(z,r,pair_candidates(len(z))))
        f=-torch.autograd.grad(e,r,create_graph=training)[0]
        return e,f

    def loss(self, sample, force_weight=1.):
        z, r, energy, forces = sample
        e, f = self.predict(z, r, training=True)
        return ((e-energy)/len(z)).square() + force_weight*(f-forces).square().mean()


class PERCMLIP:
    """Velocity Verlet with optional smooth switching to a matched EN surface.

    score(z, r) must be a differentiable invariant scalar. Values <=0 skip
    EN and values >=1 select EN. Reference energies must share the ML zero.
    """

    @classmethod
    def from_many_body(cls, checkpoint, *, ms, adaptive=True):
        """Load the neutral H/He benchmark. ms denotes twice the spin projection."""
        import json
        from .many_body import ManyBody
        from .spin_teacher import SpinTeacher
        with open(checkpoint) as src:
            model = ManyBody(json.load(src), ms=ms)
        return model.adaptive(SpinTeacher(ms)) if adaptive else cls(model)

    def __init__(self, potential, *, reference=None, score=None):
        if (reference is None) != (score is None):
            raise ValueError("supply both reference and score")
        self.potential, self.reference, self.score = potential, reference, score

    @torch.enable_grad()
    def evaluate(self, z, positions):
        r = positions.detach().requires_grad_(True)
        if self.score is None:
            e, f = self.potential.predict(z, r)
        else:
            s = self.score(z, r)
            if s.ndim or not torch.isfinite(s):
                raise ValueError("expected finite scalar score")
            if s <= 0:
                e, f = self.potential.predict(z, r)
            elif s >= 1:
                e, f = self.reference(z, r.detach())
            else:
                w = s**3 * (10 - 15*s + 6*s*s)
                dw, = torch.autograd.grad(w, r)
                a, fa = self.potential.predict(z, r)
                b, fb = self.reference(z, r.detach())
                e = a + w*(b-a)
                f = fa + w*(fb-fa) - (b-a)*dw
        if e.ndim or f.shape != r.shape or not torch.isfinite(e) or not torch.isfinite(f).all():
            raise ValueError("invalid energy or forces")
        return e.detach(), f.detach()

    def trajectory(self, z, positions, velocities, masses, dt, steps):
        """Yield (positions, velocities, potential energy, forces), including t=0."""
        if (positions.shape != (len(z), 3) or velocities.shape != positions.shape
                or masses.shape != z.shape or not torch.isfinite(masses).all()
                or (masses <= 0).any() or not math.isfinite(dt) or dt <= 0 or steps < 0):
            raise ValueError("invalid initial state or integration parameters")
        kick = 0.5 * dt * ACCELERATION / masses.to(positions)[:, None]
        r, v = positions.detach(), velocities.detach()
        e, f = self.evaluate(z, r)
        yield r, v, e, f
        for _ in range(steps):
            half = v + kick*f
            r = r + dt*half
            e, f = self.evaluate(z, r)
            v = half + kick*f
            yield r, v, e, f

