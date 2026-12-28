"""Optional external QM/MM reference adapters; native PERC solvers remain primary.

PennyLane and block2 are optional validation dependencies, not required for
importing PERC. Reactive primitives are shared with the native package.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
from torch import Tensor

from .reactive import ReactiveHamiltonian, HigherOrderEmbedding


@dataclass(frozen=True)
class QMResult:
    energy: Tensor
    density: Optional[Tensor] = None
    orbitals: Optional[Tensor] = None
    metadata: Optional[dict[str, Any]] = None


class ElectronicCCANNAdapter:
    """Closed-shell SCF with an optional Hermitian CCANN core correction.

    Coordinates and point-charge positions are in bohr. Energies are hartree.
    The correction callback receives coordinates and returns a real AO matrix.
    This reference SCF path is numerical and does not propagate autograd.
    """

    def __init__(self, symbols, *, basis="sto-3g", charge=0, correction=None):
        self.symbols = list(symbols)
        self.basis = basis
        self.charge = charge
        self.correction = correction

    def integrals(self, coordinates, point_charges=()):
        import numpy as np
        from pennylane import qchem

        xyz = coordinates.detach().cpu().double().numpy()
        mol = qchem.Molecule(self.symbols, xyz, basis_name=self.basis, charge=self.charge)
        basis = mol.basis_set
        overlap = qchem.overlap_matrix(basis)()
        core = qchem.core_matrix(basis, mol.nuclear_charges, xyz)()
        eri = qchem.repulsion_tensor(basis)()
        constant = float(np.asarray(qchem.nuclear_energy(mol.nuclear_charges, xyz)()).item())
        for position, charge in point_charges:
            point = np.asarray(position, dtype=float).reshape(1, 3)
            distances = np.linalg.norm(xyz - point, axis=1)
            if np.any(distances == 0):
                raise ValueError("point charge coincides with a nucleus")
            core = core + qchem.attraction_matrix(basis, [charge], point)()
            constant += np.dot(mol.nuclear_charges, charge / distances)
        if self.correction is not None:
            delta = self.correction(coordinates).detach().cpu().numpy()
            if delta.shape != core.shape or not np.allclose(delta, delta.T):
                raise ValueError("expected symmetric AO correction")
            core = core + delta
        return tuple(np.asarray(a) for a in (overlap, core, eri)) + (constant, mol.n_electrons)

    def __call__(self, coordinates, point_charges=()):
        import numpy as np
        from scipy.linalg import eigh

        overlap, h, eri, constant, electrons = self.integrals(coordinates, point_charges)
        if electrons % 2 or not 0 < electrons <= 2 * len(h):
            raise ValueError("closed-shell electron count required")
        density = np.zeros_like(h)
        for iteration in range(100):
            fock = h + np.einsum("pqrs,rs->pq", eri, density)
            fock -= 0.5 * np.einsum("prqs,rs->pq", eri, density)
            _, orbitals = eigh(fock, overlap)
            occupied = orbitals[:, :electrons // 2]
            updated = 2 * occupied @ occupied.T
            if np.linalg.norm(updated - density) < 1e-10:
                energy = constant + 0.5 * np.sum(updated * (h + fock))
                return QMResult(torch.as_tensor(energy), torch.from_numpy(updated),
                                torch.from_numpy(orbitals), {"converged": True,
                                "iterations": iteration + 1})
            density = 0.5 * (density + updated)
        raise RuntimeError("RHF density failed to converge in 100 iterations")


class Block2Adapter:
    """Small block2 bridge for a driver exposing ``run(hamiltonian)``."""

    def __init__(self, driver: Any):
        self.driver = driver

    def __call__(self, hamiltonian: Any) -> QMResult:
        if not hasattr(self.driver, "run"):
            raise TypeError("block2 driver must expose run(hamiltonian)")
        result = self.driver.run(hamiltonian)
        energy = result.energy if hasattr(result, "energy") else result
        return QMResult(torch.as_tensor(energy), metadata={"backend": "block2"})

__all__ = ["QMResult", "ElectronicCCANNAdapter", "Block2Adapter",
           "ReactiveHamiltonian", "HigherOrderEmbedding"]


# Native fixed-region charts and conservative adaptive dynamics.
import torch
from .integrals import BOHR_PER_ANGSTROM
from .compression.smooth_resolution import Resolution,verlet_step

def native_qmmm_resolution(solver,z,*,qm_sites,mm_charges,qm_charge,mm_energy_forces,name,
                           order=2,rank=1,spatial_level=0,options=None):
    """Native RHF fixed-charge QM/MM plus explicit MM/boundary residual.

    mm_energy_forces(R) supplies all missing MM/MM and boundary terms and a
    full-coordinate gradient. No automatic link atoms, charge redistribution
    or double-counting correction. Caller must define consistent charts.
    """
    z=torch.as_tensor(z,dtype=torch.long);n=len(z);qm=tuple(sorted(qm_sites))
    if not qm or len(set(qm))!=len(qm) or min(qm)<0 or max(qm)>=n or not callable(mm_energy_forces):
        raise ValueError("invalid fixed QM/MM partition")
    mm=tuple(i for i in range(n) if i not in qm)
    if not mm:raise ValueError("MM sites required")
    q=torch.as_tensor(mm_charges,dtype=torch.float64).detach().clone()
    if q.shape!=(len(mm),) or not torch.isfinite(q).all():raise ValueError("one MM charge per site")
    kw=dict(options or {})
    if {"mm_positions","mm_charges","charge","spin","forces","method"}&set(kw):raise ValueError("partition owns embedding options")
    def evaluate(R):
        if R.shape!=(n,3):raise ValueError("full coordinates required")
        a=solver.solve_fixed(z[list(qm)],R[list(qm)],method="rhf",charge=qm_charge,spin=0,forces=True,
                      mm_positions=R[list(mm)].detach().cpu().double()*BOHR_PER_ANGSTROM,mm_charges=q,**kw)
        if a.forces is None or a.mm_forces is None or a.mm_forces.shape!=(len(mm),3):
            raise RuntimeError("native QM/MM forces unavailable")
        e,f=mm_energy_forces(R)
        e=torch.as_tensor(e,dtype=R.dtype,device=R.device);f=torch.as_tensor(f,dtype=R.dtype,device=R.device)
        if e.ndim or f.shape!=R.shape or not torch.isfinite(e) or not torch.isfinite(f).all():raise ValueError("invalid MM residual")
        out=f.clone();out[list(qm)]+=a.forces.to(R);out[list(mm)]+=a.mm_forces.to(R)
        return a.energy.to(R)+e,out
    return Resolution(name,order,rank,spatial_level,evaluate)

def topology_verlet_step(policy,R,P,masses,dt,*,audit=True):
    """Use original conservative integrator; reject failed physical audits."""
    return verlet_step(policy,R,P,masses,dt,audit=audit)

__all__ += ["native_qmmm_resolution","topology_verlet_step"]


def adaptive_qmmm(solver,z,*,core,fragments,fragment_charges,atomic_mm_charges,
                  mm_residual,anchor,inner,outer,reference,energy_tol,force_tol,
                  max_charts=32,options=None,attention=None,boundaries=None):
    """Conservative whole-fragment promotion via fixed-union charts.

    Each fragment has a smooth distance-to-anchor gate. All 2**n charts
    are predefined (bounded), only nonzero weights evaluated. MM residual
    callback(qm_indices,R) owns boundary and MM terms and common energy zero.
    Optional boundaries(qm) returns approved link bonds for each chart.
    """
    import math
    from itertools import product
    from .compression.smooth_resolution import smooth_gate,audit_result,AdaptiveResult
    z=torch.as_tensor(z,dtype=torch.long);core=tuple(sorted(core));fragments=tuple(tuple(sorted(g)) for g in fragments)
    q=tuple(fragment_charges);mmq=torch.as_tensor(atomic_mm_charges,dtype=torch.double)
    if not core or len(set(core))!=len(core) or len(q)!=len(fragments)+1 or any(int(v)!=v for v in q) or mmq.shape!=(len(z),) or not torch.isfinite(mmq).all():
        raise ValueError("invalid fragment partition/charges")
    ids=[*core,*(i for g in fragments for i in g)]
    if len(set(ids))!=len(ids) or min(ids)<0 or max(ids)>=len(z) or any(not g for g in fragments) or anchor not in core:
        raise ValueError("invalid promotion sites")
    if not (0<inner<outer) or not all(math.isfinite(v) for v in (inner,outer)) or len(fragments)>=max_charts.bit_length() or 2**len(fragments)>max_charts:
        raise ValueError("invalid region budget")
    if reference is None:raise ValueError("independent chart audit required")
    for g,c in zip((core,*fragments),q):
        if (boundaries is None and (int(z[list(g)].sum())-int(c))%2) or abs(float(mmq[list(g)].sum())-c)>1e-7:
            raise ValueError("closed-shell fragments with matched net charges required")
    if attention is not None and attention.groups != (core, *fragments):
        raise ValueError("attention partition mismatch")
    charts=[]
    for bits in product((0,1),repeat=len(fragments)):
        qm=tuple(sorted(core+tuple(i for b,g in zip(bits,fragments) if b for i in g)))
        mm=tuple(i for i in range(len(z)) if i not in qm)
        charge=q[0]+sum(c for b,c in zip(bits,q[1:]) if b)
        residual=lambda R,qm=qm:mm_residual(qm,R)
        cuts = tuple(boundaries(qm)) if boundaries is not None else ()
        if (int(z[list(qm)].sum())+len(cuts)-charge)%2:
            raise ValueError("invalid capped electron count")
        if cuts:
            chart=link_boundary_resolution(solver,z,qm_sites=qm,bonds=cuts,mm_charges=mmq,
                qm_charge=charge,mm_residual=residual,name=str(bits),options=options)
        elif mm:
            chart=native_qmmm_resolution(solver,z,qm_sites=qm,mm_charges=mmq[list(mm)],qm_charge=charge,
                    mm_energy_forces=residual,name=str(bits),options=options)
        else:
            def full(R,charge=charge,residual=residual):
                a=solver.solve_fixed(z,R,method="rhf",charge=charge,forces=True,**dict(options or {}))
                e,f=residual(R)
                return a.energy.to(R)+e,a.forces.to(R)+f
            chart=Resolution(str(bits),2,1,0,full)
        charts.append((bits,chart))
    class Policy:
        def evaluate(self,R,*,audit=False):
            with torch.enable_grad():
                x=R.detach().requires_grad_(True)
                if attention is not None:
                    gates=attention.gates(x)
                    if gates.shape != (len(fragments),) or not torch.isfinite(gates).all():
                        raise ValueError("invalid or uncalibrated attention gates")
                else:
                    gates=[1-smooth_gate((x[list(g)].mean(0)-x[anchor]).square().sum(),inner**2,outer**2) for g in fragments]
                weights=torch.stack([math.prod((v if b else 1-v) for b,v in zip(bits,gates))*x.new_ones(()) for bits,_ in charts])
                dw=torch.stack([torch.autograd.grad(w+x.sum()*0,x,retain_graph=True)[0] for w in weights]).detach()
            weights=weights.detach();E=R.new_zeros(());F=torch.zeros_like(R);switch=torch.zeros_like(R);active=[]
            for i,(_,chart) in enumerate(charts):
                if weights[i]==0 and not dw[i].any():continue
                e,f=chart.energy_forces(R)
                e=torch.as_tensor(e,dtype=R.dtype,device=R.device);f=torch.as_tensor(f,dtype=R.dtype,device=R.device)
                if e.ndim or f.shape!=R.shape or not torch.isfinite(e) or not torch.isfinite(f).all():raise RuntimeError("invalid region chart")
                E+=weights[i]*e;F+=weights[i]*f;switch-=e*dw[i];active.append(chart.name)
            F+=switch;report=None
            if audit or attention is not None:
                report=audit_result(E,F,switch,reference,R,energy_tol=energy_tol,force_tol=force_tol)
                if not report.accepted:raise RuntimeError("adaptive QM/MM audit failed")
            return AdaptiveResult(E,F,weights,switch,tuple(active),report)
        def energy_forces(self,R):
            a=self.evaluate(R);return a.energy,a.forces
    return Policy()

__all__ += ["adaptive_qmmm"]

from .reactive_boundary import link_boundary_resolution
__all__ += ["link_boundary_resolution"]
