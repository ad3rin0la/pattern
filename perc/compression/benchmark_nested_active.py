"""Nested reference calculations from the original 20-orbital Li--Chan FCIDUMP.
Orbital selection is a reproducible one-body-diagonal heuristic, not optimized.
The packed 6-orbital integrals are a projection of the published parent data,
not the historical rotated BenchmarkQC CAS6e6o reference.
"""
import json,time
from pathlib import Path
import torch
from .metal_benchmark import unpack,reference
from .direct_integrals import IntegralColumns,pivoted_columns
from .active_space import project_active_space
from .recursive_hamiltonian import RecursiveHamiltonian,FrozenRecursive
from .native_wigner import NativeSU2,NativeWigner
from .spin_tree import orbital_site,chain
D=torch.float64

def run(lib,solve_max=4):
    path=Path(__file__).with_name('fe2s2_nested_integrals.json');row=json.loads(path.read_text());h,g=unpack(row);source=IntegralColumns.dense(h,g,row['ec']);k=NativeWigner(lib);rows=[]
    for m in (1,2,3):
        start=time.perf_counter();a=project_active_space(source,6,[*range(m),*range(3,3+m)],list(range(m,3)));s=a.source;n=s.n;p=n*(n+1)//2;pairs=[(i,j) for i in range(n) for j in range(i+1)]
        columns=[s.column(i) for i in range(p)];rec=dict(n=n,na=m,nb=m,twoS=0,ec=s.constant,h=[float(s.h[i,j]) for i,j in pairs],g=[float(columns[i][j]) for i in range(p) for j in range(i+1)])
        v,ops,e,dim,spin_dim=reference(rec);f=pivoted_columns(s);H=RecursiveHamiltonian(f,2*m);parts,rep=H.build_recursive();r=dict(active=[row['active'][i] for i in a.active],n=n,electrons=2*m,exact=e,spin_dimension=spin_dim,factors=len(f.factors),stored_elements=rep['stored_elements'],avoided_raw_square_elements=rep['avoided_raw_square_elements']);print('reference',r,flush=True)
        if n<=solve_max:
            # shift constant out of local Ritz solve, then add it back.
            z=IntegralColumns(s.h,s.diagonal,s.column,0.);H=FrozenRecursive(*RecursiveHamiltonian(pivoted_columns(z),2*m).build_recursive());model=NativeSU2([orbital_site()]*n,chain(range(n)),(2*m,0,0),2,native_kernel=k,local_limit=512);ev=model.sweep(H,2)+s.constant;r.update(native_energy=ev,error=abs(ev-e),sweep_converged=model.converged)
        r['seconds']=time.perf_counter()-start;rows.append(r);path.with_name('nested_active_results.json').write_text(json.dumps(rows,indent=2));print('completed',r,flush=True)
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('library');a.add_argument('--solve-max',type=int,default=4);x=a.parse_args();torch.set_num_threads(1);run(x.library,x.solve_max)
