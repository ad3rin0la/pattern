"""Bounded selective-rank continuation for a real FCIDUMP.
Default is a preflight (no Hamiltonian sweep). A full-CAS result requires
convergence with respect to rank, sweep count and independent observables.
"""
import argparse,json,time,hashlib
from pathlib import Path
import torch
from .weighted_complementary import build_weighted,GroupedWigner,weighted_tree
from .direct_integrals import IntegralColumns
from .spin_tree import balanced,orbital_site
from .operator_schmidt import SchmidtSU2
from .selective_rank import grow_selective
from .pair_schmidt import pair_collective

def run(path,lib,output,*,sweeps=0,steps=2,cap=4,local_limit=512,total_limit=2000,additions=24,pair_budget=0.,twoS=None):
    torch.set_num_threads(1);s,meta=IntegralColumns.fcidump(path);N=meta['electrons'];t=balanced(range(s.n));target=(N,abs(meta['twoM']) if twoS is None else twoS,meta['twoM']);k=GroupedWigner(lib,allow_fallback=True);H=weighted_tree(s,t,k);op=H;pair=None
    if pair_budget>0:op,pair=pair_collective(H,electrons=N,budget=pair_budget)
    m=SchmidtSU2([orbital_site()]*s.n,t,target,1,native_kernel=k,local_limit=local_limit);out=dict(source_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),metadata=meta,target=target,operator=H.stats(),pair=pair,sweeps=sweeps,scope='preflight only' if not sweeps else 'bounded variational results; not full-CAS convergence',records=[])
    def save():Path(output).write_text(json.dumps(out,indent=2)+'\n')
    for step in range(steps+1):
        row=dict(step=step,parameters=sum(v.numel() for n in m.nodes for v in n.blocks.values()),max_local=max(sum(v.numel() for v in n.blocks.values()) for n in m.nodes));out['records'].append(row);save()
        if row['max_local']>local_limit or row['parameters']>total_limit:row['status']='rank_budget';save();break
        if sweeps:
            start=time.perf_counter()
            try:
                row['screened_energy']=m.sweep(op,sweeps);row['unscreened_energy']=m.expectation(H);row['converged_sweeps']=m.converged;row['seconds']=time.perf_counter()-start;row['status']='completed'
            except (RuntimeError,ValueError) as exc:row.update(status='blocked',reason=str(exc));save();break
        else:row['status']='preflight_only'
        if step<steps:
            z,rep=grow_selective(m,cap=cap,local_limit=local_limit,total_limit=total_limit,max_additions=additions);row['growth']=rep
            if not rep['additions']:save();break
            m=z
        save();print(json.dumps(row),flush=True)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fcidump');p.add_argument('--library',default='/tmp/perc_schmidt.so');p.add_argument('--build',action='store_true');p.add_argument('--sweeps',type=int,default=0);p.add_argument('--steps',type=int,default=2);p.add_argument('--cap',type=int,default=4);p.add_argument('--local-limit',type=int,default=512);p.add_argument('--total-limit',type=int,default=2000);p.add_argument('--additions',type=int,default=24);p.add_argument('--pair-budget',type=float,default=0.);p.add_argument('--twoS',type=int);p.add_argument('--output',default='selective_cas.json');a=p.parse_args();
    if a.build:build_weighted(a.library)
    run(a.fcidump,a.library,a.output,sweeps=a.sweeps,steps=a.steps,cap=a.cap,local_limit=a.local_limit,total_limit=a.total_limit,additions=a.additions,pair_budget=a.pair_budget,twoS=a.twoS)
