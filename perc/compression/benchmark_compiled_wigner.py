"""Reproduce small spin timing and direct integral / FCIDUMP diagnostics.
The optional full-CAS run is an experimental bounded calculation, not a
production-scale or converged result. Use external checkpointing for HPC.
"""
import argparse,json,time
from pathlib import Path
import torch
from .compiled_wigner import CompiledSU2,integral_direct_dmrg
from .reduced_engine import ReorderedSU2
from .direct_integrals import IntegralColumns,pivoted_columns,FactorHamiltonian
from .spin_tree import spin_site,chain
from .su2_dmrg import ProductTerm
D=torch.float64

def spin_pair(n,i,j):
    I=torch.eye(2,dtype=D);X=torch.tensor([[0.,1.],[1.,0.]],dtype=D);Z=torch.diag(torch.tensor([-1.,1.],dtype=D));J=torch.tensor([[0.,-1.],[1.,0.]],dtype=D)
    out=[]
    for c,o in ((.25,X),(-.25,J),(.25,Z)):
        a=[I]*n;a[i]=a[j]=o;out.append(ProductTerm(c,tuple(a)))
    return out

def spin_timing():
    n=6;h=sum((spin_pair(n,i,i+1) for i in range(n-1)),[]);rows=[]
    for backend in ('magnetic','reduced','compiled'):
        cls=CompiledSU2 if backend=='compiled' else ReorderedSU2
        m=cls([spin_site()]*n,chain(range(n)),(0,0,0),2,backend=backend if backend!='compiled' else 'reduced');t=time.perf_counter();E=m.sweep(h,4)
        rows.append(dict(backend=backend,energy=E,seconds=time.perf_counter()-t,matvecs=m.matvecs,plan_stats=getattr(m,'plan_stats',None)))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--fcidump');p.add_argument('--execute',action='store_true');p.add_argument('--factor-tol',type=float,default=1e-8);p.add_argument('--cap',type=int,default=1);p.add_argument('--sweeps',type=int,default=2);p.add_argument('--local-limit',type=int,default=256);p.add_argument('--max-elements',type=int,default=2_000_000);p.add_argument('--total-elements',type=int,default=10_000_000);p.add_argument('--threads',type=int,default=1);p.add_argument('--device',default='cpu');p.add_argument('--twoS',type=int,default=0);a=p.parse_args();torch.set_num_threads(a.threads)
    if not a.fcidump:print(json.dumps(spin_timing(),indent=2));return
    s,m=IntegralColumns.fcidump(a.fcidump);f=pivoted_columns(s,tol=a.factor_tol)
    print(json.dumps(dict(**m,orbitals=s.n,factors=f.columns_read,residual_max=f.residual_diagonal_max,residual_trace=f.residual_trace,converged=f.converged)),flush=True)
    if not a.execute:return
    # Index positions are placeholders, not actual orbital centers.
    H=FactorHamiltonian(f,max_elements=a.max_elements,max_total_elements=a.total_elements);parts,rep=H.build();print(json.dumps({k:v for k,v in rep.items() if k!='records'}),flush=True)
    from .direct_integrals import FrozenHamiltonian
    from .compiled_wigner import adaptive_compiled_dmrg
    from .spin_tree import orbital_site
    r=adaptive_compiled_dmrg(FrozenHamiltonian(parts,rep),[orbital_site()]*s.n,torch.arange(s.n,dtype=D)[:,None],target=(m['electrons'],a.twoS,m['twoM']),cap=a.cap,compression_caps=(),candidate_trees=[chain(range(s.n))],sweeps=a.sweeps,two_node_budget=0,rotation_budget=0,local_limit=a.local_limit,contraction_device=a.device,local_elements=a.max_elements)
    print(json.dumps(dict(energy=r.energy,converged=r.model.converged,history=r.model.history,records=r.records),indent=2))
if __name__=='__main__':main()
