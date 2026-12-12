"""Independent electronic baseline and matched delta labels.

RHF with explicit basis and isolated-atom energy convention. Runtime
first derivatives are analytic at zero field, re-solved finite differences
at finite field. This is an external reference baseline, not an end-to-end
differentiable SCF solver; no second coordinate derivatives are promised.
"""
import numpy as np
import torch
from torch.autograd.function import once_differentiable
HA=27.211386245988
BOHR=1.8897261254578281

def rhf_energy(z,R,field,*,basis="sto-3g",field_scale=.02,offset=0.,gradient=False):
    from pyscf import gto,scf
    mol=gto.M(atom=[(int(a),tuple(r)) for a,r in zip(z,R)],basis=basis,unit="Angstrom",verbose=0)
    mf=scf.RHF(mol);mf.conv_tol=1e-11
    F=np.asarray(field)*field_scale
    h=mf.get_hcore()+np.einsum("x,xij->ij",F,mol.intor_symmetric("int1e_r",comp=3))
    en=mf.energy_nuc()-F@np.einsum("i,ij->j",mol.atom_charges(),mol.atom_coords())
    mf.get_hcore=lambda *args:h;mf.energy_nuc=lambda *args:en
    mf.kernel()
    if not mf.converged:raise RuntimeError("RHF baseline failed")
    energy=float(mf.e_tot)*HA-offset
    if not gradient:return energy
    if np.any(F):raise ValueError("finite-field analytic baseline gradient not available")
    # Reconstruct standard SCF methods for nuclear gradient.
    mf=scf.RHF(mol);mf.conv_tol=1e-11;mf.kernel()
    if not mf.converged:raise RuntimeError("RHF baseline gradient failed")
    g=mf.nuc_grad_method().kernel()*HA*BOHR
    return energy,g

class _ElectronicBaseline(torch.autograd.Function):
    @staticmethod
    def forward(ctx,R,f,backend):
        x=R.detach().cpu().double().numpy();t=f.detach().cpu().double().numpy()
        ctx.backend=backend;ctx.save_for_backward(R,f)
        return R.new_tensor(backend.evaluate(x,t))
    @staticmethod
    @once_differentiable
    def backward(ctx,grad):
        R,f=ctx.saved_tensors;b=ctx.backend
        x=R.detach().cpu().double().numpy();t=f.detach().cpu().double().numpy()
        g=np.zeros_like(x);p=np.zeros_like(t)
        if ctx.needs_input_grad[0]:
            if not np.any(t):_,g=b.evaluate(x,t,gradient=True)
            else:
                for i in range(x.size):
                    d=np.zeros_like(x);d.flat[i]=b.step
                    g.flat[i]=(b.evaluate(x+d,t)-b.evaluate(x-d,t))/(2*b.step)
        if ctx.needs_input_grad[1]:
            for j in range(3):
                d=np.zeros(3);d[j]=b.field_step
                p[j]=(b.evaluate(x,t+d)-b.evaluate(x,t-d))/(2*b.field_step)
        return grad*R.new_tensor(g),grad*f.new_tensor(p),None

class RHFBaseline:
    def __init__(self,z,*,basis="sto-3g",field_scale=.02,offset=0.,step=.002,field_step=.001):
        if min(step,field_step,field_scale)<=0:raise ValueError("positive steps required")
        self.z=tuple(int(a) for a in z);self.options=dict(basis=basis,field_scale=field_scale,offset=offset)
        self.step=step;self.field_step=field_step
    def evaluate(self,R,f,gradient=False):
        return rhf_energy(self.z,R,f,gradient=gradient,**self.options)
    def __call__(self,R,f):
        return _ElectronicBaseline.apply(R,f,self)

def delta_record(row,baseline):
    """Subtract independently calculated jets in identical conventions.

    Spin tensors are not energy derivatives and remain absolute labels.
    Missing baseline components for labelled targets are an error.
    """
    if row["reference_convention"]!=baseline["reference_convention"]:raise ValueError("baseline convention mismatch")
    out=dict(row)
    for k in ("energy","forces","cartesian"):
        if row.get(k) is None:continue
        if baseline.get(k) is None:raise ValueError("missing baseline "+k)
        if k=="energy":out[k]=float(row[k]-baseline[k])
        elif k=="forces":out[k]=(np.asarray(row[k])-np.asarray(baseline[k])).tolist()
        else:out[k]=[(np.asarray(a)-np.asarray(b)).tolist() for a,b in zip(row[k],baseline[k])]
    out["baseline_labels"]=baseline
    return out


def physical_cartesian_response(residual_tensors,baseline,R,*,points=None):
    """Reconstruct full response using independent baseline field solves.

    Fits baseline Taylor tensors in the same normalized field convention.
    The returned tensor values are finite-field estimates, not an AD
    Hessian of the external SCF callback.
    """
    from .cartesian_response import fit_field_tensors
    if points is None:
        rng=np.random.default_rng(77);x=rng.uniform(-1,1,(30,3))
        points=np.vstack([np.zeros((1,3)),x,-x])
    x=R.detach().cpu().double().numpy()
    e0=baseline.evaluate(x,np.zeros(3))
    tensors,report=fit_field_tensors(points,[baseline.evaluate(x,f)-e0 for f in points])
    if len(residual_tensors)!=4:raise ValueError("four residual field tensors required")
    return [a+b.to(a) for a,b in zip(residual_tensors,tensors)],report
