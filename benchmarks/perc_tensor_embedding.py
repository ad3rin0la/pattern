"""Beyond-six-orbital nonlinear SU(2) tree benchmark.

Two-electron all-to-all Hubbard controls with rank-one multiplet charts.
Symmetry gives an independent two-state singlet reduction at any orbital
count. No determinant reconstruction in either benchmark or solver.
Not representative of general strongly correlated half-filled active spaces.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize_scalar
from perc_cpu import isolate
isolate()
from tope.quantum.perc import nonlinear_tensor_embedding
from tope.quantum.perc.compression.direct_integrals import IntegralColumns

def run(sizes):
    torch.set_num_threads(1);rows=[]
    for n in sizes:
        D=torch.double;t=.2;U=.7;w=.03
        h=-t*(torch.ones(n,n,dtype=D)-torch.eye(n,dtype=D))
        g=torch.zeros((n,)*4,dtype=D)
        i=torch.arange(n);g[i,i,i,i]=U
        source=IntegralColumns.dense(h,g)
        K=torch.tensor([[1.4]],dtype=D);b=torch.tensor([.2],dtype=D,requires_grad=True)
        W=(w*(torch.ones(n,n,dtype=D)-torch.eye(n,dtype=D)))[None]
        q=torch.tensor([.6],dtype=D);beta=torch.tensor([.2],dtype=D)
        def objective(x):
            hop=-t+w*(x+.1*x*x)
            # symmetric doublon / symmetric distinct-site singlet basis
            H=np.array([[U,2*np.sqrt(n-1)*hop],[2*np.sqrt(n-1)*hop,2*(n-2)*hop]])
            return np.linalg.eigvalsh(H)[0]+.7*x*x-.2*x+.15*x**4
        ref=minimize_scalar(objective,bounds=(-1.,1.),method="bounded")
        start=time.perf_counter()
        try:
            result=nonlinear_tensor_embedding(source,K,b,W,q,beta,target=(2,0,0),cap=1,tol=2e-6,
                max_iterations=300,max_recharts=3,max_parameters=4000,seed=5)
            derivative=float(torch.autograd.grad(result.stalk_state.sum(),b)[0])
            err=abs(float(result.energy.detach())-ref.fun)
            rows.append(dict(orbitals=n,electrons=2,rank=1,energy_Ha=float(result.energy.detach()),reference_Ha=float(ref.fun),energy_error_Ha=err,
                stalk_error=abs(float(result.stalk_state.detach()[0])-ref.x),electronic_tangent_residual=result.electronic_residual,
                stalk_residual=result.stalk_residual,stability_minimum=result.stability_minimum,source_response=derivative,
                tangent_parameters=result.tangent_parameters,operator_elements=result.diagnostics["operator_elements"],iterations=result.iterations,
                seconds=time.perf_counter()-start,determinant_reconstruction=False,within_tolerance=bool(err<1e-5)))
        except (RuntimeError,ValueError) as exc:
            rows.append(dict(orbitals=n,electrons=2,rank=1,within_tolerance=False,reason=str(exc),seconds=time.perf_counter()-start))
    return dict(scope="permutation-symmetric two-electron Hubbard controls; analytic 2x2 singlet reference; not general active-space scaling",rows=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--sizes",type=int,nargs="+",default=[2,4,8]);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    s=json.dumps(run(a.sizes),indent=2,allow_nan=False);print(s);a.output.write_text(s+"\n")
