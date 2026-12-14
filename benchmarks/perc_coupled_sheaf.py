"""Native H2/STO-3G active-space reciprocal electronic/sheaf benchmark.

Real molecular integrals; explicitly modelled (not fitted physical)
stalk stiffness and one-electron coupling. Independent scalar minimized
FCI energy via PySCF with a spin-zero solver; direct comparison to PERC
FCI and native spin-adapted tree DMRG. Hartree and bohr.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from perc_cpu import isolate
isolate()
from tope.quantum.perc import AdaptiveComplex,Representation,EnergeticSheafRepresentation,PERCSolver
from tope.quantum.perc.integrals import molecular_integrals
from tope.quantum.perc.compression.direct_integrals import IntegralColumns

def run():
    from pyscf import fci,lib
    lib.num_threads(1);torch.set_num_threads(1)
    rows=[]
    for d in (1.4,2.5,4.0):
        I=molecular_integrals([1,1],torch.tensor([[0.,0.,0.],[0.,0.,d]],dtype=torch.double))
        ev,U=torch.linalg.eigh(I.overlap);X=(U*ev.rsqrt())@U.T
        h=X.T@I.core@X;g=torch.einsum("pi,qj,rk,sl,pqrs->ijkl",X,X,X,X,I.eri)
        s=IntegralColumns.dense(h,g,float(I.constant))
        # One physical stalk, independent of the two-orbital electronic tree.
        c=AdaptiveComplex.build(1);rep=Representation(c,1,2,0,"float64","dmrg")
        R=EnergeticSheafRepresentation(rep,{(0,):1},{},{(0,):np.array([[1.5]])},{(0,):1.},1)
        W=np.diag([.12,-.12]);b={(0,):np.array([.1])};couplings={(0,):W[None,:,:]}
        def objective(x):
            e,_=fci.direct_spin0.kernel(h.numpy()+x*W,g.numpy(),2,2,ecore=float(I.constant),tol=1e-12)
            return float(e)+.75*x*x-.1*x
        # |<W>| <= 2||W||; x must lie in this interval at stationarity.
        ref=minimize_scalar(objective,bounds=((- .24+.1)/1.5,(.24+.1)/1.5),method="bounded",options={"xatol":1e-12})
        if not ref.success:raise RuntimeError("independent scalar minimization failed")
        for backend in ("fci","su2"):
            start=time.perf_counter()
            result=PERCSolver().solve_coupled_energetic_sheaf(s,R,couplings,b,target=(2,0,0),backend=backend)
            err=abs(result.energy-ref.fun);x=float(result.stalks[(0,)][0])
            row=dict(distance_bohr=d,backend=backend,energy_Ha=result.energy,reference_Ha=float(ref.fun),energy_error_Ha=err,
                electronic_energy_Ha=result.electronic_energy,sheaf_energy_Ha=result.sheaf_energy,coupling_energy_Ha=result.coupling_energy,
                stalk=x,reference_stalk=float(ref.x),electronic_residual=result.electronic_residual,stalk_residual=result.stalk_residual,
                converged=result.converged,reason=result.reason,stability_minimum=result.stability_minimum,iterations=len(result.history),seconds=time.perf_counter()-start)
            rows.append(row)
            if not result.converged or err>1e-7 or abs(x-ref.x)>1e-5:raise RuntimeError(str(row))
    return dict(scope="native H2 integrals with illustrative scalar electronic-sheaf coupling; not calibrated chemistry",rows=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    data=run();s=json.dumps(data,indent=2,allow_nan=False);print(s);a.output.write_text(s+"\n")
