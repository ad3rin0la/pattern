"""Reproduce nested molecular rank runs and native 20-orbital compiler stress test."""
import argparse,json,time
from pathlib import Path
import torch
from .weighted_complementary import *
from .metal_benchmark import unpack,reference
from .spin_tree import balanced
from .benchmark_su2_dmrg import molecular

def run(library,*,full=False):
    torch.set_num_threads(1);k=GroupedWigner(library,allow_fallback=True);results=[];root=Path(__file__).parent
    for file,name in [('metal_integrals.json','archived4'),('fe2s2_nested_integrals.json','nested6')]:
        row=json.loads((root/file).read_text());row=row[0] if isinstance(row,list) else row;n=row['n'];h,g=unpack(row);src=IntegralColumns.dense(h,g,0.);state,obs,e,dim,sd=reference(row);target=(row['na']+row['nb'],row['twoS'],row['na']-row['nb']);t=balanced(range(n));alg=weighted_tree(src,t,k);_,op=molecular(row)
        caps=((1,2) if n==4 else (1,2,4)) if full else ((2,) if n==4 else (4,))
        for cap in caps:
            start=time.perf_counter();m=WeightedSU2([orbital_site()]*n,t,target,cap,native_kernel=k,local_limit=512);en=m.sweep(alg,3 if cap<4 else 5)+row['ec'];errs={name:abs(m.expectation(o)-float(torch.vdot(state[obs[name].indices],obs[name].matrix@state[obs[name].indices]))) for name,o in op.items()};r=dict(system=name,cap=cap,energy=en,exact=e,error=abs(en-e),seconds=time.perf_counter()-start,converged=m.converged,history=[v+row['ec'] for v in m.history],max_charge_error=max(v for name,v in errs.items() if name.startswith('q')),max_spin_error=max(v for name,v in errs.items() if name.startswith('spin')),**alg.stats(),plan_stats=m.plan_stats[-1]);results.append(r);print(r,flush=True);(root/'weighted_leaf_results.json').write_text(json.dumps(results,indent=2)+'\n')
    n=20;torch.manual_seed(23);h=torch.randn(n,n,dtype=D);h=(h+h.T)/2;L=torch.randn(2,n,n,dtype=D);L=(L+L.transpose(1,2))/2;g=torch.einsum('xpq,xrs->pqrs',L,L);src=IntegralColumns.dense(h,g,0.);t=balanced(range(n));start=time.perf_counter();a=weighted_tree(src,t,k);stress=dict(synthetic=True,orbitals=n,seconds=time.perf_counter()-start,**a.stats(),ranks=[])
    for cap in (1,2,4):
        m=WeightedSU2([orbital_site()]*n,t,(30,0,0),cap,native_kernel=k,local_limit=512);stress['ranks'].append(dict(cap=cap,max_local_reduced_dimension=max(sum(v.numel() for v in node.blocks.values()) for node in m.nodes),reduced_coefficients=sum(sum(v.numel() for v in node.blocks.values()) for node in m.nodes)))
    (root/'weighted_stress_results.json').write_text(json.dumps(stress,indent=2)+'\n');print(stress,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('library');a.add_argument('--full',action='store_true');o=a.parse_args();run(o.library,full=o.full)
