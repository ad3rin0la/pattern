"""Measured collective map benchmarks and bounded joint state/operator tests."""
import json,time,argparse
from pathlib import Path
import numpy as np
import torch
from .operator_schmidt import *
from .weighted_complementary import GroupedWigner, dense_audit,build_weighted
from .metal_benchmark import unpack,reference
from .benchmark_su2_dmrg import molecular

def run(library,system,output):
    torch.set_num_threads(1);root=Path(__file__).parent;k=GroupedWigner(library,allow_fallback=True)
    fn='metal_integrals.json' if system=='4' else 'fe2s2_nested_integrals.json';row=json.loads((root/fn).read_text());row=row[0] if isinstance(row,list) else row;n=row['n'];h,g=unpack(row);src=IntegralColumns.dense(h,g,0.);state,obs,e,dim,sd=reference(row);_,ops=molecular(row);targets={name:float(torch.vdot(state[obs[name].indices],obs[name].matrix@state[obs[name].indices])) for name in ops};t=balanced(range(n));H=weighted_tree(src,t,k);cap=2 if n==4 else 4;target=(row['na']+row['nb'],row['twoS'],row['na']-row['nb']);data={'system':system,'exact':e,'original':H.stats(),'rows':[],'operator_spectra':[]}
    def save():Path(output).write_text(json.dumps(data,indent=2)+'\n')
    for budget in [1e-6,1e-3,.01,.1]:
        tt=time.perf_counter();z,r=collective_tree(H,budget=budget,force_root=True);r['budget']=budget;r['seconds']=time.perf_counter()-tt;data['operator_spectra'].append(r)
    for mode,budget in [('baseline',None),('exact_local',0.),('collective',.01),('aggressive',.1)]:
        if n==6 and mode=='aggressive':continue
        Z=H if budget is None else collective_tree(H,budget=budget,force_root=mode!='exact_local')[0]
        m=SchmidtSU2([orbital_site()]*n,t,target,cap,native_kernel=k,local_limit=512);tt=time.perf_counter();e1=m.sweep(Z,3 if n==4 else 5);elapsed=time.perf_counter()-tt;original=m.expectation(H)+row['ec'];err={k:abs(m.expectation(o)-targets[k]) for k,o in ops.items()};res=m.resources(torch.arange(n,dtype=D)[:,None]);r=dict(mode=mode,operator_budget=budget,variational_energy=e1+row['ec'],unscreened_energy=original,error=abs(original-e),max_charge_error=max(v for k,v in err.items() if k.startswith('q')),max_spin_error=max(v for k,v in err.items() if k.startswith('spin')),sweep_seconds=elapsed,converged=m.converged,history=[v+row['ec'] for v in m.history],**res,operator=Z.stats(),stats=m.plan_stats[-1]);data['rows'].append(r);save();print(mode, {k:v for k,v in r.items() if k in ('error','max_charge_error','max_spin_error','sweep_seconds','converged','reduced_parameters')},flush=True)
        if mode=='exact_local':
            for w in [1e-9,1e-6,1e-4]:
                z,report=prune_state_sectors(m,discarded_weight=w);en=z.expectation(H)+row['ec'];errs={k:abs(z.expectation(o)-targets[k]) for k,o in ops.items()};q=dict(mode='state_pruned',state_budget=w,error=abs(en-e),unscreened_energy=en,max_charge_error=max(v for k,v in errs.items() if k.startswith('q')),max_spin_error=max(v for k,v in errs.items() if k.startswith('spin')),changes=report,**z.resources(torch.arange(n,dtype=D)[:,None]));data['rows'].append(q);save();print('pruned',w,q['reduced_parameters'],q['error'],flush=True)
    return data
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('library');a.add_argument('--system',choices=['4','6'],default='4');a.add_argument('--output',required=True);o=a.parse_args();run(o.library,o.system,o.output)
