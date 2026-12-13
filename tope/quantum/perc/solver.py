"""Unified PERC molecular solver interface.

One public energy/force contract: eV and angstrom, explicit electronic
reference and backend. Native reference engines are retained as numerical
kernels; learned potentials never silently masquerade as exact solvers.
"""
from dataclasses import dataclass,field
import torch
from .integrals import BOHR_PER_ANGSTROM

HA=27.211386245988

@dataclass
class SolverResult:
    energy: torch.Tensor
    forces: object
    method: str
    backend: str
    reference: str
    diagnostics: dict=field(default_factory=dict)
    mm_forces: object=None

class PERCSolver:
    """Default auto dispatch: reference unless a trained model is bound.

    A model must have a declared reference and trained checkpoint.
    Native method names: rhf, rks, dmrg, polarizable_rhf.
    External method names use pyscf:<method>; user can register others.
    A registered backend receives z, R (angstrom), forces, and options,
    and must return SolverResult in eV/angstrom.
    """
    def __init__(self,model=None,*,reference=None,trained=False):
        if model is not None and (not trained or not reference):
            raise ValueError("bind trained model and explicit reference convention")
        self.model=model;self.reference=reference;self.backends={}
    def register(self,name,callback):
        if not name or not callable(callback) or name in self.backends:raise ValueError("invalid backend")
        self.backends[name]=callback
    def solve(self,z,R,*,method="auto",forces=True,charge=0,spin=0,**options):
        z=torch.as_tensor(z,dtype=torch.long);R=torch.as_tensor(R)
        if not R.is_floating_point():R=R.double()
        if z.ndim!=1 or not len(z) or R.shape!=(len(z),3) or ((z<1)|(z>118)).any() or not torch.isfinite(R).all():
            raise ValueError("invalid molecular geometry")
        if method=="auto":
            from .observable_potential import ObservablePERC
            method="observable" if isinstance(self.model,ObservablePERC) else "multimodal" if self.model is not None else ("rhf" if spin==0 else "pyscf:uhf")
        if method in self.backends:
            out=self.backends[method](z,R,forces=forces,charge=charge,spin=spin,**options)
            if not isinstance(out,SolverResult):raise TypeError("backend must return SolverResult")
            return out
        if method=="observable":
            from .observable_potential import ObservablePERC
            if not isinstance(self.model,ObservablePERC):raise ValueError("trained observable potential not bound")
            if spin!=0:raise ValueError("open-shell state not supported by current observable pilot")
            x=R.to(next(self.model.parameters()));z=z.to(x.device)
            groups=options.pop("groups",[[i] for i in range(len(z))])
            charges=options.get("charges")
            if charges is not None and abs(sum(charges)-charge)>1e-8:raise ValueError("fragment charges disagree with total")
            if charge and charges is None:raise ValueError("charged calculation requires fragment charges")
            self.model.eval()
            if forces:e,f,d=self.model.energy_forces(z,x,groups,**options)
            else:e,d=self.model(z,x,groups,diagnostics=True,**options);f=None
            return SolverResult(e.detach(),None if f is None else f.detach(),method,"learned",self.reference,d)
        if method=="multimodal":
            if self.model is None:raise ValueError("trained multimodal model not bound")
            x=R.to(next(self.model.parameters()));z=z.to(x.device)
            self.model.eval()
            if forces:e,f,d=self.model.energy_forces(z,x,charge=charge,spin=spin,**options)
            else:e,d=self.model(z,x,charge=charge,spin=spin,diagnostics=True,**options);f=None
            return SolverResult(e.detach(),None if f is None else f.detach(),method,"learned",self.reference,d)
        if method=="scet_fragment":
            from .scet_solver import plan_native_fragments
            fragment_method=options.pop('fragment_method','rhf')
            chart,state,d=plan_native_fragments(self,z,R,charge=charge,spin=spin,forces=forces,method=fragment_method,**options)
            if not d["converged"]:raise RuntimeError("SCET native audit failed: "+str(d))
            e,f,_=state
            return SolverResult(e,f,method,"native-scet",d["reference"],d)
        if method=="scet_policy":
            policy=options.pop("policy")
            if options or not self.reference:raise ValueError("SCET policy requires explicit reference convention")
            a=policy.evaluate(R,audit=True)
            return SolverResult(a.energy,a.forces if forces else None,method,"adaptive-scet",self.reference,
                                dict(active=a.active,weights=a.weights,audit=a.audit,transition_forces=a.transition_forces))
        if method=="adaptive":
            # Accept an existing frozen SmoothResolution or JointPolicy.
            policy=options.pop("policy")
            if options or not self.reference:raise ValueError("adaptive policy requires explicit reference convention")
            a=policy.evaluate(R)
            return SolverResult(a.energy,a.forces if forces else None,method,"adaptive",self.reference,dict(active=a.active,weights=a.weights,audit=a.audit))
        if method.startswith("pyscf:"):
            from .reference_backend import pyscf_reference
            return pyscf_reference(z,R,method=method.split(":",1)[1],forces=forces,charge=charge,spin=spin,**options)
        if spin:raise ValueError("native closed-shell backend does not support nonzero spin")
        x=R.detach().cpu().double()*BOHR_PER_ANGSTROM;zs=z.tolist()
        kw=dict(options,charge=charge);mm=None;diag={}
        if method=="rhf":
            from .integrals import molecular_rhf
            from .gradients import rhf_analytic_forces
            if forces:result,f,mm=rhf_analytic_forces(zs,x,**kw)
            else:result=molecular_rhf(zs,x,**kw);f=None
            e=result.energy;diag["density"]=result.density
        elif method in ("rks","dmrg","polarizable_rhf"):
            from .dft import molecular_rks
            from .compression.reference_extensions import native_correlated
            from .embedding import polarizable_rhf
            step=kw.pop("step",1e-3)
            if method=="rks":energy=lambda r:molecular_rks(zs,r,**kw).energy
            elif method=="dmrg":energy=lambda r:native_correlated(zs,r,**kw).energy
            else:
                sites=kw.pop("sites");alpha=kw.pop("alpha")
                # Native backend MM coordinates/alpha are in bohr and bohr^3.
                energy=lambda r:polarizable_rhf(zs,r,sites,alpha,**kw)[0]
            e=energy(x);f=None
            if forces:
                if step<=0:raise ValueError("positive difference step required")
                f=torch.zeros_like(x)
                for i in range(len(x)):
                    for j in range(3):
                        d=torch.zeros_like(x);d[i,j]=step
                        f[i,j]=-(energy(x+d)-energy(x-d))/(2*step)
                diag["gradient"]="central finite difference"
        else:raise ValueError("unknown solver: "+method)
        return SolverResult(e*HA,None if f is None else f*HA*BOHR_PER_ANGSTROM,
                            method,"native","absolute Hartree converted to eV; native basis/options",diag,
                            None if mm is None else mm*HA*BOHR_PER_ANGSTROM)

def solve(z,R,**options):
    """Unified default molecular calculation, exact reference by default."""
    return PERCSolver().solve(z,R,**options)
