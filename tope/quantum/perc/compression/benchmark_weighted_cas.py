"""FCIDUMP preflight and incremental rank solves using one compiled Hamiltonian.
For the parent Fe2S2 source, use the published Li--Chan FCIDUMP. This module
is a bounded CPU reference runner, not a certified global ground-state solver.
"""
import argparse,json,time,hashlib
from pathlib import Path
import torch
from .weighted_complementary import WeightedSU2,weighted_tree,build_weighted,GroupedWigner,warm_rank
from .direct_integrals import IntegralColumns
from .spin_tree import balanced,orbital_site


def run(path,library,*,caps=(1,2,4),sweeps=0,local_limit=512,max_cached_elements=8_000_000,max_action_jobs=500_000,batch_jobs=2048,twoS=None,output=None):
    s,meta=IntegralColumns.fcidump(path);n=s.n;tree=balanced(range(n));k=GroupedWigner(library,allow_fallback=True);start=time.perf_counter();H=weighted_tree(s,tree,k);target=(meta['electrons'],abs(meta['twoM']) if twoS is None else twoS,meta['twoM'])
    rep={'source_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'metadata':meta,'target':target,'tree':repr(tree),'operator':H.stats(),'compile_seconds':time.perf_counter()-start,'sweeps_requested':sweeps,'ranks':[]}
    def save():
        if output:Path(output).write_text(json.dumps(rep,indent=2)+'\n')
    best=None;best_e=None
    for cap in sorted(set(caps)):
        m=WeightedSU2([orbital_site()]*n,tree,target,cap,native_kernel=k,local_limit=local_limit,max_cached_elements=max_cached_elements,max_action_jobs=max_action_jobs,batch_jobs=batch_jobs);dim=max(sum(v.numel() for v in z.blocks.values()) for z in m.nodes);r=dict(cap=cap,max_local_reduced_dimension=dim,reduced_coefficients=sum(v.numel() for z in m.nodes for v in z.blocks.values()),completed=False)
        if not sweeps:r['status']='preflight_only'
        elif dim>local_limit:r.update(status='local_dimension_cap',local_limit=local_limit)
        else:
            try:
                if best is not None:m=warm_rank(best,cap);r['warm_started']=True
                t=time.perf_counter();e=m.sweep(H,sweeps);r.update(completed=True,status='completed',energy=e,history=m.history,sweep_converged=m.converged,seconds=time.perf_counter()-t,stats=m.plan_stats[-1]);
                if best_e is None or e<best_e:best=m;best_e=e;r['accepted']=True
                else:r['accepted']=False
            except (ValueError,RuntimeError) as exc:r.update(status='blocked',reason=str(exc))
        rep['ranks'].append(r);save();print(json.dumps(r),flush=True)
    rep['best_completed_energy']=best_e;save();return rep

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fcidump');p.add_argument('--library',default='/tmp/perc_weighted.so');p.add_argument('--build',action='store_true');p.add_argument('--caps',type=int,nargs='+',default=[1,2,4]);p.add_argument('--sweeps',type=int,default=0);p.add_argument('--local-limit',type=int,default=512);p.add_argument('--max-cached-elements',type=int,default=8_000_000);p.add_argument('--max-action-jobs',type=int,default=500_000);p.add_argument('--batch-jobs',type=int,default=2048);p.add_argument('--twoS',type=int);p.add_argument('--output',default='weighted_cas_report.json');a=p.parse_args();torch.set_num_threads(1)
    if a.build:build_weighted(a.library)
    print(json.dumps(run(a.fcidump,a.library,caps=a.caps,sweeps=a.sweeps,local_limit=a.local_limit,max_cached_elements=a.max_cached_elements,max_action_jobs=a.max_action_jobs,batch_jobs=a.batch_jobs,twoS=a.twoS,output=a.output),indent=2))
