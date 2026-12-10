"""Additive QM/MM boundary assembly. Atomic units; explicit energy ownership."""
from dataclasses import dataclass
import numpy as np
from .metal_reference import nuclear_gradient

@dataclass(frozen=True)
class LinkAtom:
    qm: int
    mm: int
    fraction: float
    atomic_number: int=1

def boundary_geometry(z, positions, qm_indices, mm_charges, links=(), redistribution=None):
    """Coordinates must be unwrapped consistently across a periodic boundary.
    MM charges aligned with complement of qm_indices in original atom order.
    Redistribution maps a boundary MM atom index to {MM recipient: weight}.
    """
    R=np.asarray(positions,dtype=float);z=list(z);qm=list(qm_indices)
    if R.shape!=(len(z),3) or not np.isfinite(R).all() or not qm or len(set(qm))!=len(qm) or any(i<0 or i>=len(z) for i in qm):
        raise ValueError("invalid QM region")
    mm=[i for i in range(len(z)) if i not in qm];q=np.array(mm_charges,dtype=float,copy=True)
    if q.shape!=(len(mm),) or not np.isfinite(q).all(): raise ValueError("invalid MM charges")
    mapping={i:k for k,i in enumerate(mm)}
    original=q.copy()
    red=redistribution or {}
    for i,recipients in red.items():
        if i not in mapping or not recipients or any(j not in mapping or j in red for j in recipients):
            raise ValueError("invalid charge redistribution")
        weights=np.asarray(list(recipients.values()),dtype=float)
        if not np.isfinite(weights).all() or (weights<0).any() or abs(weights.sum()-1)>1e-10:
            raise ValueError("redistribution must conserve charge")
        q[mapping[i]]=0.
        for j,w in recipients.items(): q[mapping[j]]+=original[mapping[i]]*w
    qz=[z[i] for i in qm];coords=[R[i] for i in qm]
    for link in links:
        if link.qm not in qm or link.mm not in mm or not 0<link.fraction<1:
            raise ValueError("invalid link atom")
        qz.append(link.atomic_number)
        coords.append((1-link.fraction)*R[link.qm]+link.fraction*R[link.mm])
    return qz,np.asarray(coords),R[mm],q

def project_link_gradient(qm_gradient,mm_gradient,qm_indices,mm_indices,links):
    """Chain-rule projection for affine link positions; MM gradient already
    contains forces from redistributed embedding sites and classical terms.
    """
    qm=list(qm_indices);mm=list(mm_indices);links=list(links)
    gq=np.asarray(qm_gradient);gm=np.asarray(mm_gradient)
    if sorted(qm+mm)!=list(range(len(qm)+len(mm))) or gq.shape!=(len(qm)+len(links),3) or gm.shape!=(len(mm),3):
        raise ValueError("gradient shape or partition mismatch")
    out=np.zeros((len(qm)+len(mm),3))
    out[qm]=gq[:len(qm)];out[mm]=gm
    for i,link in enumerate(links):
        v=gq[len(qm)+i]
        out[link.qm]+=(1-link.fraction)*v;out[link.mm]+=link.fraction*v
    return out

def additive_energy(z,R,qm_indices,mm_charges,quantum,mm_remainder,*,links=(),redistribution=None):
    """quantum(zq,Rq,M,q) includes QM internal and QM-MM electrostatics.
    mm_remainder(R) must include MM-MM and cross bonded/LJ terms, but NOT
    QM internal energy or the already embedded QM-MM electrostatics.
    No automatic exclusions, parameter assignment, or periodic imaging.
    """
    zq,Rq,M,q=boundary_geometry(z,R,qm_indices,mm_charges,links,redistribution)
    e=float(quantum(zq,Rq,M,q))+float(mm_remainder(np.asarray(R,dtype=float)))
    if not np.isfinite(e): raise RuntimeError("invalid QM/MM energy")
    return e

def additive_forces(z,R,qm_indices,mm_charges,quantum,mm_remainder,*,step=1e-3,refine=True,**kwargs):
    """Differentiate the complete energy, including link atoms and MM sites."""
    g,err=nuclear_gradient(lambda x:additive_energy(z,x,qm_indices,mm_charges,quantum,mm_remainder,**kwargs),R,step=step,refine=refine)
    return -g,err
