"""Explicit additive periodic environmental energy, eV and angstrom.

Charges in elementary-charge units, isotropic polarizability in angstrom^3.
The short-range learned model must be trained on residual energies with
this same electrostatic baseline removed; never add it to an unrelated
total-energy checkpoint. Fixed total charge and periodic tin-foil boundary.
"""
import torch
from torch import nn
from .periodic_polarization import ewald_charge_energy,periodic_dipole_kernel
from .integrals import BOHR_PER_ANGSTROM

HARTREE_EV=27.211386245988

class PeriodicEnvironment(nn.Module):
    def __init__(self,charges,cell,*,polarizability=None,eta=.3,real_shell=2,reciprocal_shell=4,neutral=True):
        super().__init__()
        q=torch.as_tensor(charges,dtype=torch.float64)
        A=torch.as_tensor(cell,dtype=torch.float64)
        if A.shape==(3,):A=torch.diag(A)
        if q.ndim!=1 or A.shape!=(3,3) or not torch.isfinite(q).all() or not torch.isfinite(A).all() or torch.linalg.det(A).abs()<1e-10:
            raise ValueError("invalid environment")
        if neutral and abs(float(q.sum()))>1e-8:raise ValueError("neutral full cell required")
        self.register_buffer("charges",q);self.register_buffer("cell",A)
        a=None if polarizability is None else torch.as_tensor(polarizability,dtype=q.dtype)
        if a is not None and (a.shape!=q.shape or (a<0).any() or not torch.isfinite(a).all()):raise ValueError("nonnegative alpha required")
        self.register_buffer("alpha",a)
        self.kw=dict(eta=eta,real_shell=real_shell,reciprocal_shell=reciprocal_shell)
    def forward(self,R,*,details=False):
        x=R.to(dtype=torch.float64)*BOHR_PER_ANGSTROM
        A=self.cell.to(x)*BOHR_PER_ANGSTROM;q=self.charges.to(x)
        if x.device.type!="cpu":raise ValueError("dense reference Ewald is CPU only")
        e=ewald_charge_energy(x,q,A,**self.kw);mu=torch.zeros_like(x)
        if self.alpha is not None and bool((self.alpha>0).any()):
            ids=torch.where(self.alpha>0)[0]
            D,T=periodic_dipole_kernel(x,A,create_graph=x.requires_grad,**self.kw)
            field=-torch.einsum("ija,j->ia",D,q)[ids]
            t=T[ids][:,ids].permute(0,2,1,3).reshape(3*len(ids),3*len(ids))
            H=torch.diag((self.alpha[ids].to(x)*BOHR_PER_ANGSTROM**3).repeat_interleave(3).reciprocal())-t
            if torch.linalg.eigvalsh(H).min()<=1e-10:raise ValueError("polarization catastrophe")
            v=torch.linalg.solve(H,field.flatten())
            mu=mu.index_copy(0,ids,v.reshape(-1,3))
            e=e-.5*field.flatten()@v
        e=e*HARTREE_EV
        return (e,mu) if details else e
    def energy_forces(self,R):
        x=R.detach().requires_grad_(True);e,mu=self(x,details=True)
        return e.detach(),-torch.autograd.grad(e,x)[0].detach(),mu.detach()
