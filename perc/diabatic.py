"""Differentiable Hermitian diabatic models with adiabatic force readout."""
import torch
from torch import nn
from .foundation import PhysicalCCANN


class DiabaticCCANN(nn.Module):
    """Real symmetric n-state Hamiltonian with independent physical-cell heads.

    State identities, conserved composition/charge and training labels must
    be defined by caller. No inferred diabatic couplings from scalar labels.
    """
    def __init__(self,nstates,**kwargs):
        super().__init__()
        if nstates<2: raise ValueError("at least two diabatic states")
        self.nstates=nstates
        self.heads=nn.ModuleList(PhysicalCCANN(**kwargs) for _ in range(nstates*(nstates+1)//2))

    def forward(self,z,positions,cells,**context):
        H=positions.new_zeros((self.nstates,self.nstates));k=0
        for i in range(self.nstates):
            for j in range(i+1):
                v=self.heads[k](z,positions,cells,**context)
                H[i,j]=H[j,i]=v;k+=1
        return H

    def energy_forces(self,z,positions,cells,*,state=0,gap_tolerance=1e-8,create_graph=False,**context):
        if not 0<=state<self.nstates: raise ValueError("invalid state")
        if not positions.requires_grad: positions=positions.detach().requires_grad_(True)
        H=self(z,positions,cells,**context)
        e,v=torch.linalg.eigh(H)
        gap=(e-e[state]).abs()
        if torch.any(gap[torch.arange(len(e),device=e.device)!=state]<gap_tolerance):
            raise ValueError("degenerate adiabatic surface; use multistate dynamics")
        force=-torch.autograd.grad(e[state],positions,create_graph=create_graph)[0]
        return e,H,v,force
