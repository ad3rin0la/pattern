"""Global finite-field response as a linear combination of optimized TTNs.

Uses same fixed topology and total (N,S,M). Cross-state overlaps contract
scalar reduced intertwiner blocks, not magnetic or global wavefunctions. This is finite-difference
response, not a variational Sternheimer MPS and not a nonlinear-response solver.
"""
from dataclasses import dataclass
import copy,math
import torch
from .su2_dmrg import _prepare,_MPO,D,ProductTerm


def cross_overlap(a,b):
    if a.tree!=b.tree or a.target!=b.target or a.sites!=b.sites:raise ValueError('common topology and sector required')
    def rec(x,y):
        if x.leaf is not None:return {k:torch.eye(m,dtype=D) for k,m in x.sectors.items()}
        L=rec(x.left,y.left);R=rec(x.right,y.right);out={}
        for key,A in x.blocks.items():
            u,v,w=key
            if key not in y.blocks or u not in L or v not in R:continue
            B=y.blocks[key];z=torch.einsum('ab,cd,ace,bdf->ef',L[u],R[v],A,B)
            out[w]=out.get(w,0)+z
        return out
    return float(rec(a.root,b.root)[a.target[:2]].squeeze())


@dataclass(frozen=True)
class TreeResponse:
    plus:object
    minus:object
    coefficients:tuple
    norm:float
    energy_second_derivative:float
    field:float

    def overlap(self,other):
        return sum(x*y*cross_overlap(a,b) for a,x in zip((self.plus,self.minus),self.coefficients) for b,y in zip((other.plus,other.minus),other.coefficients))

@torch.no_grad()
def global_field_response(model,hamiltonian,perturbation,*,field=1e-3,sweeps=8,tolerance=1e-10):
    """Two globally optimized field states, phase aligned to reference.

    Hamiltonian and perturbation are product-term lists, or a native recursive
    Hamiltonian and a spin-scalar spatial MPO perturbation. The finite field
    difference lives in a sum of two spin-adapted trees, with no dense state.
    Convergence in field step and rank must be checked independently.
    """
    if not math.isfinite(field) or field<=0 or sweeps<1:raise ValueError('invalid field controls')
    if hasattr(hamiltonian,'build_recursive') and hasattr(perturbation,'cores'):
        from .recursive_hamiltonian import FrozenRecursive
        H=hamiltonian;parts,report=H.build_recursive();V=tuple(perturbation.cores)
        def field_H(sign):return FrozenRecursive((*parts,_MPO((sign*field*V[0],*V[1:]))),report)
    else:
        if hasattr(hamiltonian,'cores') or hasattr(hamiltonian,'components') or hasattr(perturbation,'cores'):raise ValueError('use product terms or recursive Hamiltonian plus spatial MPO')
        H=tuple(hamiltonian);V=tuple(perturbation)
        def field_H(sign):return H+tuple(ProductTerm(sign*field*t.coefficient,t.operators) for t in V)
    ref=model.expectation(H);nr=cross_overlap(model,model)
    if nr<=0:raise ValueError('invalid reference')
    states=[];coeff=[];energies=[]
    for sign in (1,-1):
        z=copy.deepcopy(model);z.history=[];z.converged=False
        e=z.sweep(field_H(sign),sweeps,tolerance)
        if not z.converged:raise ValueError('field state not sweep-converged')
        nz=cross_overlap(z,z);ov=cross_overlap(model,z)/math.sqrt(nr*nz)
        if abs(ov)<.1:raise ValueError('field state overlap too small to align')
        states.append(z);coeff.append(sign*math.copysign(1.,ov)/(2*field*math.sqrt(nz)));energies.append(e)
    norm2=sum(x*y*cross_overlap(a,b) for a,x in zip(states,coeff) for b,y in zip(states,coeff))
    return TreeResponse(*states,tuple(coeff),math.sqrt(max(0.,norm2)),(sum(energies)-2*ref)/field**2,field)
