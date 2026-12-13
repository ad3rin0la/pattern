"""Fixed-region native electrostatic QM/MM charts on full atom coordinates."""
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
        a=solver.solve(z[list(qm)],R[list(qm)],method="rhf",charge=qm_charge,spin=0,forces=True,
                      mm_positions=R[list(mm)].detach().cpu().double()*BOHR_PER_ANGSTROM,mm_charges=q,**kw)
        if a.forces is None or a.mm_forces is None or a.mm_forces.shape!=(len(mm),3):
            raise RuntimeError("native QM/MM forces unavailable")
        e,f=mm_energy_forces(R)
        e=torch.as_tensor(e,dtype=R.dtype,device=R.device);f=torch.as_tensor(f,dtype=R.dtype,device=R.device)
        if e.ndim or f.shape!=R.shape or not torch.isfinite(e) or not torch.isfinite(f).all():raise ValueError("invalid MM residual")
        out=f.clone();out[list(qm)]+=a.forces.to(R);out[list(mm)]+=a.mm_forces.to(R)
        return a.energy.to(R)+e,out
    return Resolution(name,order,rank,spatial_level,evaluate)

def scet_verlet_step(policy,R,P,masses,dt,*,audit=True):
    """Use original conservative integrator; reject failed physical audits."""
    return verlet_step(policy,R,P,masses,dt,audit=audit)
