"""Device-resident velocity Verlet for isolated molecular PERC benchmarks.

Atomic units throughout: bohr, electron masses, Hartree, atomic time.
The force provider must return stationary energies and conservative forces.
The RHF adapter is bounded by the native device-integral implementation.
"""
from dataclasses import dataclass
import math
import torch


@dataclass
class MDState:
    positions: torch.Tensor
    velocities: torch.Tensor
    potential: torch.Tensor
    forces: torch.Tensor
    kinetic: torch.Tensor
    electronic: object

    @property
    def total(self):
        return self.potential + self.kinetic


class RHFProvider:
    """Warm-start current SCF from previous AO density, then reconverge."""
    def __init__(self, atomic_numbers, execution, **options):
        self.atomic_numbers = tuple(atomic_numbers)
        self.execution = execution
        self.options = dict(options)
        self.scf_options = dict(self.options.pop("scf_options", {}) or {})

    def __call__(self, positions, previous):
        from .gradients import device_rhf_forces
        opts = dict(self.scf_options)
        if previous is not None:
            opts["initial_density"] = previous.density.detach()
        try:
            result, forces = device_rhf_forces(
                self.atomic_numbers, positions, self.execution,
                scf_options=opts, **self.options)
        except RuntimeError:
            if previous is None:
                raise
            opts.pop("initial_density", None)
            result, forces = device_rhf_forces(
                self.atomic_numbers, positions, self.execution,
                scf_options=opts, **self.options)
        return result.energy, forces, result


class TreeProvider:
    """Fixed ordered correlated molecular chart with persistent device state.

    The current native tree force implementation supports 2-4 spatial AOs.
    A failed force calculation invalidates the warm-start session.
    """
    def __init__(self, atomic_numbers, execution, *, graph=None, **options):
        self.atomic_numbers = tuple(atomic_numbers)
        self.execution, self.options = execution, dict(options)
        self.cache = {}
        self.graph = graph if graph is not None else getattr(execution, 'graph', None)

    def __call__(self, positions, previous):
        from .gradients import device_tree_forces
        if previous is None:
            self.cache.clear()
        try:
            energy, forces = device_tree_forces(self.atomic_numbers, positions,
                self.execution, _resident=self.cache, _graph=self.graph, **self.options)
        except Exception:
            self.cache.clear()
            raise
        # The provider owns the mutable chart, not the returned nuclear state.
        return energy, forces, len(self.cache["tree"].model.history)

    def export(self):
        return self.cache["tree"].export()


class ResidentVerlet:
    """Keep nuclear and electronic state on device between force calls.

    No trajectory is copied to host automatically. A failed force solve
    leaves the last accepted nuclear state unchanged.
    """
    def __init__(self, execution, provider, masses, dt):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("positive finite time step required")
        self.execution, self.provider, self.dt = execution, provider, dt
        self.masses = execution.tensor(torch.as_tensor(masses, dtype=torch.double)).reshape(-1,1)
        if not torch.isfinite(self.masses).all() or (self.masses <= 0).any():
            raise ValueError("positive finite masses required")
        self.state = None

    def _evaluate(self, r, v, previous, half=False):
        with torch.enable_grad():
            e, f, electronic = self.provider(r, previous)
        if (e.ndim != 0 or f.shape != r.shape or
                any(x.device != r.device or x.dtype != r.dtype for x in (e,f)) or
                not torch.isfinite(e) or not torch.isfinite(f).all()):
            raise RuntimeError("invalid resident force result")
        f, e = f.detach(), e.detach()
        if half:
            v = v + self.dt * .5 * f / self.masses
        kinetic = (.5*self.masses*v.square()).sum()
        return MDState(r.detach(), v.detach(), e, f, kinetic, electronic)

    def initialize(self, positions, velocities):
        r, v = (self.execution.tensor(torch.as_tensor(x, dtype=torch.double)
                    if not isinstance(x, torch.Tensor) else x).detach().clone()
                for x in (positions, velocities))
        if r.shape != (len(self.masses),3) or v.shape != r.shape:
            raise ValueError("position/velocity shape mismatch")
        if not torch.isfinite(r).all() or not torch.isfinite(v).all():
            raise ValueError("nonfinite nuclear state")
        self.state = self._evaluate(r, v, None)
        return self.state

    def step(self):
        if self.state is None:
            raise RuntimeError("initialize before stepping")
        old = self.state
        half = old.velocities + self.dt*.5*old.forces/self.masses
        r = old.positions + self.dt*half
        self.state = self._evaluate(r, half, old.electronic, half=True)
        return self.state
