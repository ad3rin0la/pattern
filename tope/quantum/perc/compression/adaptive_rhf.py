"""Single-SCF, smoothly blended fixed-pivot Cholesky charts.

All coordinates bohr, energies hartree, real CPU float64. Chart pivot sequences
are chosen offline. The active charts' integrals are evaluated only where
their C2 gates are nonzero. Analytic derivative of the blended electronic
Hamiltonian includes weight derivatives and Pulay terms. No hard rank or
pivot selection inside this energy function.
"""
import numpy as np
import torch
from .smooth_resolution import weights_and_gradients, AdaptiveResult, audit_result
from .adaptive_operators import BlendedERI
from .cholesky import ERIFactors,differentiate_cholesky,rhf_factor_energy_derivative
from ..integrals import molecular_integrals
from ..electronic import rhf
from ..native.gaussian import GaussianContext


class AdaptiveCholeskyRHF:
    """One self-consistent electronic state of the blended Coulomb metric.

    The chart family is fixed, but the geometry-dependent active set and
    effective represented rank change. Audit against independently supplied
    energy/force callback if requested; a failed audit raises rather than
    replacing the Hamiltonian mid-step. Fixed MM charges enter the energy,
    but only QM-coordinate forces are returned (MM coordinates not dynamic).
    """
    def __init__(self,atomic_numbers,pivot_charts,transitions,*,scf_options=None,
                 reference=None,energy_tol=0.,force_tol=0.,**integral_options):
        self.z=tuple(atomic_numbers);self.pivots=tuple(tuple(x) for x in pivot_charts)
        self.transitions=tuple(transitions)
        if not self.pivots or len(self.transitions)!=len(self.pivots)-1:
            raise ValueError("one transition between successive charts required")
        if any(len(set(p))!=len(p) for p in self.pivots):raise ValueError("duplicate pivot")
        self.scf_options=dict(scf_options or {})
        if self.scf_options.get("core_correction") is not None:
            raise ValueError("core correction derivative not specified")
        blocked={"backend","eri_format","screening_threshold","fixed_pivots"}
        if blocked.intersection(integral_options):raise ValueError("adaptive solver owns ERI representation")
        self.options=dict(integral_options);self.reference=reference
        self.energy_tol=energy_tol;self.force_tol=force_tol

    def evaluate(self,r,*,audit=False):
        r=torch.as_tensor(r,dtype=torch.float64).detach().cpu()
        if r.shape!=(len(self.z),3) or not torch.isfinite(r).all():
            raise ValueError("expected finite QM positions")
        with torch.enable_grad():
            w,dw=weights_and_gradients(r,self.transitions)
        active=[i for i in range(len(w)) if w[i]!=0 or torch.any(dw[i])]
        longest=max(active,key=lambda i:len(self.pivots[i]))
        piv=self.pivots[longest]
        nested=all(self.pivots[i]==piv[:len(self.pivots[i])] for i in active)
        def integrals(i):
            return molecular_integrals(self.z,r,backend="cpp",eri_format="cholesky",
                    fixed_pivots=self.pivots[i],**self.options)
        if nested:
            a=integrals(longest)
            ops=[ERIFactors(a.eri.n,a.eri.packed[:,:len(self.pivots[i])],
                    float("nan"),False,self.pivots[i]) for i in active]
        else:
            ints=[integrals(i) for i in active]
            a=ints[0];ops=[x.eri for x in ints]
        eri=BlendedERI(ops,w[active])
        res=rhf(a.core,eri,a.overlap,a.electrons,constant=a.constant,**self.scf_options)
        P=res.density.detach();C=res.orbitals[:,:a.electrons//2]
        W=2*(C*res.orbital_energies[:a.electrons//2])@C.T
        m=self.options.get("mm_positions")
        q=self.options.get("mm_charges")
        centers=np.concatenate((r.numpy(),np.empty((0,3)) if m is None else np.asarray(m,dtype=float)))
        charges=np.asarray(self.z+(() if q is None else tuple(q)),dtype=float)
        trans=torch.zeros_like(r)
        with GaussianContext(a.aos,r.numpy(),path=self.options.get("native_library")) as ctx:
            forces=torch.from_numpy(ctx.gradient(centers,charges,P.numpy(),W.detach().numpy(),include_eri=False)[:len(r)].copy())
            for i,factors in zip(active,ops):
                J,K=factors.jk(P)
                e2=.5*(P*(J-.5*K)).sum()
                trans-=e2*dw[i]
            for atom in range(len(r)):
                for axis in range(3):
                    deriv=lambda p:ctx.column_derivative(p,atom,axis)
                    full=differentiate_cholesky(a.eri,deriv) if nested else None
                    for i,factors in zip(active,ops):
                        dL=full[:,:factors.rank] if nested else differentiate_cholesky(factors,deriv)
                        forces[atom,axis]-=w[i]*rhf_factor_energy_derivative(factors,dL,P)
        forces+=trans
        report=None
        if audit:
            if self.reference is None:raise ValueError("no reference auditor supplied")
            report=audit_result(res.energy,forces,trans,self.reference,r,energy_tol=self.energy_tol,force_tol=self.force_tol)
            if not report.accepted:raise RuntimeError("physical audit failed: "+str(report))
        return AdaptiveResult(res.energy,forces,w,trans,tuple(str(i) for i in active),report)

    def energy_forces(self,r):
        result=self.evaluate(r)
        return result.energy,result.forces
