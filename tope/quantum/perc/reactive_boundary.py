"""Charge-conserving link-atom QM/MM chart with exact coordinate pullback."""
import math
import torch
from .integrals import BOHR_PER_ANGSTROM
from .compression.smooth_resolution import Resolution

def link_boundary_resolution(solver,z,*,qm_sites,bonds,mm_charges,qm_charge,mm_residual,name="link-boundary",options=None):
    """bonds: (qm atom, cut MM atom, link fraction, redistribution recipients).
    Redistribute cut MM charges to explicitly specified other MM atoms.
    Constant link fraction gives an exact linear force pullback. Caller owns
    bond corrections, link energy zero, and consistent MM forcefield terms.
    """
    z=torch.as_tensor(z,dtype=torch.long);n=len(z);qm=tuple(sorted(qm_sites));mm=tuple(i for i in range(n) if i not in qm)
    if not qm or len(set(qm))!=len(qm) or min(qm)<0 or max(qm)>=n or not mm or not callable(mm_residual):raise ValueError("invalid partition")
    q=torch.as_tensor(mm_charges,dtype=torch.double).detach().clone()
    if q.shape!=(n,) or not torch.isfinite(q).all():raise ValueError("full atomic charge vector required")
    original=q[list(mm)].sum();cuts={b for a,b,f,recipients in bonds}
    if len(cuts)!=len(bonds):raise ValueError("duplicate cut atom")
    links=[]
    for a,b,f,recipients in bonds:
        recipients=tuple(recipients)
        if a not in qm or b not in mm or not 0<f<1 or not recipients or len(set(recipients))!=len(recipients) or any(i not in mm or i in cuts for i in recipients):raise ValueError("invalid boundary link")
        q[list(recipients)]+=q[b]/len(recipients);q[b]=0.;links.append((a,b,float(f)))
    if not torch.allclose(q[list(mm)].sum(),original,atol=1e-10,rtol=0):raise RuntimeError("charge not conserved")
    zz=z[list(qm)].tolist()+[1]*len(links)
    if (sum(zz)-qm_charge)%2:raise ValueError("closed-shell link region required")
    kw=dict(options or {})
    if set(kw)&{"charge","spin","mm_positions","mm_charges","forces","method"}:raise ValueError("reserved options")
    def evaluate(R):
        if R.shape!=(n,3):raise ValueError("invalid coordinates")
        L=[(1-f)*R[a]+f*R[b] for a,b,f in links]
        x=torch.cat((R[list(qm)],torch.stack(L)),0) if L else R[list(qm)]
        a=solver.solve_fixed(zz,x,method="rhf",charge=qm_charge,forces=True,
               mm_positions=R[list(mm)].detach().cpu().double()*BOHR_PER_ANGSTROM,mm_charges=q[list(mm)],**kw)
        if a.forces is None or a.mm_forces is None:raise RuntimeError("boundary forces unavailable")
        e,F=mm_residual(R);F=torch.as_tensor(F).to(R).clone();e=torch.as_tensor(e).to(R)
        if F.shape!=R.shape or e.ndim:raise ValueError("invalid residual")
        F[list(qm)]+=a.forces[:len(qm)].to(R);F[list(mm)]+=a.mm_forces.to(R)
        for (i,j,f),v in zip(links,a.forces[len(qm):].to(R)):
            F[i]+=(1-f)*v;F[j]+=f*v
        return a.energy.to(R)+e,F
    return Resolution(name,2,1,0,evaluate)
