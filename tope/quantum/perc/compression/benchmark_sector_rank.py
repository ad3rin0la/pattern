"""Controlled high-rank versus independently pruned-state sweep timing."""
import json,time,copy,argparse
from pathlib import Path
import torch
from .operator_schmidt import *
from .weighted_complementary import GroupedWigner
from .metal_benchmark import unpack,reference
from .benchmark_su2_dmrg import molecular

def run(lib,output):
    torch.set_num_threads(1);root=Path(__file__).parent;k=GroupedWigner(lib,allow_fallback=True);row=json.loads((root/'fe2s2_nested_integrals.json').read_text());n=row['n'];h,g=unpack(row);src=IntegralColumns.dense(h,g,0.);state,obs,e,dim,sd=reference(row);_,ops=molecular(row);truth={name:float(torch.vdot(state[obs[name].indices],obs[name].matrix@state[obs[name].indices])) for name in ops};t=balanced(range(n));H=weighted_tree(src,t,k);m=SchmidtSU2([orbital_site()]*n,t,(6,0,0),4,native_kernel=k,local_limit=512);m.sweep(H,5);pruned,changes=prune_state_sectors(m,discarded_weight=1e-6);results=[]
    for label,z in [('full',m),('pruned',pruned)]:
        # One fixed bidirectional sweep (ten local solves), even if prior history converged.
        s=time.perf_counter();z.sweep(H,1);elapsed=time.perf_counter()-s;en=z.expectation(H)+row['ec'];err={name:abs(z.expectation(o)-truth[name]) for name,o in ops.items()};result=dict(mode=label,seconds=elapsed,error=abs(en-e),energy=en,max_charge_error=max(v for a,v in err.items() if a.startswith('q')),max_spin_error=max(v for a,v in err.items() if a.startswith('spin')),max_current_local_dimension=max(sum(v.numel() for v in node.blocks.values()) for node in z.nodes),**z.resources(torch.arange(n,dtype=D)[:,None]),stats=z.plan_stats[-1]);results.append(result);print(result,flush=True)
    Path(output).write_text(json.dumps(dict(results=results,pruned_sectors=changes),indent=2)+'\n');return results
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('library');a.add_argument('--output',required=True);o=a.parse_args();run(o.library,o.output)
