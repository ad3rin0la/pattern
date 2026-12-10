"""Small native spin-targeted DMRG orbital optimization, not SU(2) tensors.

Fixed highest-weight sector (S=Ms>=0); penalize higher S with S^2-S(S+1).
Spin-purity is measured, not presumed. Real orthonormal spatial orbitals.
"""
from dataclasses import dataclass
import torch
from .correlated import molecular_terms,sector_dmrg,reduced_density_matrices,ao_to_mo
from .mps_solver import ProductTerm,fermion_string,expectation
from .orbital_response import rotation

def spin_penalty_terms(n,dtype=torch.float64):
    # In a fixed Ms sector S^2-Ms(Ms+1)=S_- S_+.
    return tuple(ProductTerm(1.,fermion_string(2*n,[(2*i+1,True),(2*i,False),
                         (2*j,True),(2*j+1,False)],dtype=dtype))
                 for i in range(n) for j in range(n))

def active_integrals(h,g,ncore,nactive):
    n=len(h);a=slice(ncore,ncore+nactive)
    if ncore<0 or nactive<1 or ncore+nactive>n:raise ValueError("invalid active space")
    core=h.new_zeros(())
    ha=h[a,a].clone()
    for i in range(ncore):
        core+=2*h[i,i]
        for j in range(ncore):core+=2*g[i,i,j,j]-g[i,j,j,i]
        ha+=2*g[a,a,i,i]-g[a,i,i,a]
    return ha,g[a,a,a,a],core

def spatial_rdms(one,two):
    n=len(one)//2
    d=one[0::2,0::2]+one[1::2,1::2]
    # coefficient for chemists' (pq|rs): <p+ r+ s q>/2.
    G=two.new_zeros(n,n,n,n)
    for a in range(2):
        for b in range(2):
            G+=.5*two[a::2,b::2,a::2,b::2].permute(0,2,1,3)
    return d,G

@dataclass
class DMRGSCFResult:
    energy: float
    orbitals: torch.Tensor
    tensors: list
    spin_squared: float
    orbital_gradient: float
    history: list
    converged: bool

def dmrg_scf(h,eri,C,*,ncore,nactive,occupations,constant=0.,bond_dim=32,
             sweeps=12,macro_iterations=20,spin_penalty=2.,spin_tolerance=1e-5,
             orbital_tolerance=1e-5,trust=.15):
    """Alternate spin-penalized MPS and orbital optimization.

    C is a square real S-orthonormal AO-to-MO matrix, with core, active,
    virtual blocks ordered by caller. Dense integrals; <=8 active orbitals
    due to explicit RDMs. Root is lowest in target spin sector, not excited
    state tracking. No native dynamic correlation or analytic orbital response.
    """
    n=len(h)
    if C.shape!=(n,n) or len(occupations)!=2*nactive or nactive>8 or spin_penalty<=0 or macro_iterations<1:
        raise ValueError("invalid or oversized DMRG-SCF input")
    na=sum(occupations[::2]);nb=sum(occupations[1::2]);ms=(na-nb)/2
    if ms<0:raise ValueError("highest-weight target requires nonnegative Ms")
    C=C.detach().clone();pen=spin_penalty_terms(nactive,h.dtype)
    pairs=[(i,j) for i in range(n) for j in range(i+1,n)
           if (i<ncore)!=(j<ncore) or (i<ncore+nactive)!=(j<ncore+nactive)]
    history=[]
    for _ in range(macro_iterations):
        hm,gm=ao_to_mo(h,eri,C);ha,ga,ec=active_integrals(hm,gm,ncore,nactive)
        terms=molecular_terms(ha,ga)
        penalized=terms+tuple(ProductTerm(spin_penalty*t.coefficient,t.operators) for t in pen)
        _,psi,_=sector_dmrg(penalized,occupations,bond_dim=bond_dim,sweeps=sweeps)
        excess=float(expectation(psi,pen))
        if abs(excess)>spin_tolerance:raise RuntimeError("target spin not reached")
        one,two=reduced_density_matrices(psi)
        d,G=spatial_rdms(one,two);d=d.detach();G=G.detach()
        def objective(x):
            c=C@rotation(n,pairs,x)
            hh,gg=ao_to_mo(h,eri,c);a,b,core=active_integrals(hh,gg,ncore,nactive)
            return core+(d*a).sum()+(G*b).sum()+constant
        x=h.new_zeros(len(pairs));e=objective(x)
        grad=torch.autograd.functional.jacobian(objective,x) if len(x) else x
        norm=float(grad.norm());history.append(float(e))
        if norm<orbital_tolerance:
            return DMRGSCFResult(float(e),C,psi,ms*(ms+1)+excess,norm,history,True)
        if len(history)==macro_iterations:break
        step=-grad*min(1.,trust/max(norm,1e-30))
        for j in range(18):
            trial=step*.5**j
            if objective(trial)<e:
                C=(C@rotation(n,pairs,trial)).detach();break
        else:raise RuntimeError("DMRG orbital line search failed")
    return DMRGSCFResult(float(e),C,psi,ms*(ms+1)+excess,norm,history,False)
