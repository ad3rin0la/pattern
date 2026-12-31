"""FCIDUMP preflight and optional full (not pair-projected) variational attempt.

Default runs the native C++ complementary algebra only, then checks the
explicit environment cap. Full DMRG must be requested and is not certified
by sweep convergence. Full parent FCIDUMP is not redistributed.
"""
import argparse,json,math,time
from pathlib import Path
import torch
from .complementary import GroupedWigner,build_complementary,complementary_cut,ComplementarySU2
from .direct_integrals import IntegralColumns
from .seniority_zero import solve_pairs
from .spin_tree import balanced,orbital_site


def run(path,lib,*,max_channels=4000,cap=2,sweeps=0,paired=False):
    source,meta=IntegralColumns.fcidump(path);n=source.n;N=meta['electrons'];M=meta['twoM'];k=GroupedWigner(lib,allow_fallback=True)
    t=time.perf_counter();algebra=complementary_cut(source,n//2,k);words=len({a for a,b,c in algebra.rows})+len({b for a,b,c in algebra.rows});out=dict(meta,n=n,cut=algebra.cut,**algebra.stats(),total_words=words,build_seconds=time.perf_counter()-t,channel_cap=max_channels,full_sweep_completed=False)
    if paired:out['seniority_zero']=solve_pairs(source,N)
    if sweeps:
        if words>max_channels:out['full_solver_blocker']='complementary word channel cap'
        else:
            model=ComplementarySU2([orbital_site()]*n,balanced(range(n)),(N,abs(M),M),cap,native_kernel=k,max_channels=max_channels,local_limit=512)
            try:
                e=model.sweep(source,sweeps);out.update(full_sweep_completed=True,energy=e,sweep_converged=model.converged,history=model.history)
            except ValueError as exc:out['full_solver_blocker']=str(exc)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fcidump');p.add_argument('library');p.add_argument('--max-channels',type=int,default=4000);p.add_argument('--cap',type=int,default=2);p.add_argument('--sweeps',type=int,default=0);p.add_argument('--paired',action='store_true');a=p.parse_args();torch.set_num_threads(1);print(json.dumps(run(a.fcidump,a.library,max_channels=a.max_channels,cap=a.cap,sweeps=a.sweeps,paired=a.paired),indent=2))
