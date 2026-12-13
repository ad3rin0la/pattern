"""Run native PERC against FCIDUMP integrals (Hartree, chemist ERI convention).
Requires checked-out Pattern feature branch and PySCF for independent singlet FCI.
Not executed in the offline preparation environment.
"""
import argparse,json,time,hashlib,subprocess,traceback
from pathlib import Path
import numpy as np

def run(args):
    import torch
    from pyscf import ao2mo,fci
    from pyscf.tools import fcidump
    from tope.quantum.perc.compression.direct_integrals import IntegralColumns
    from tope.quantum.perc.compression.complementary import build_complementary,GroupedWigner,adaptive_complementary_dmrg
    from tope.quantum.perc.compression.native_wigner import build_wigner,NativeWigner
    from tope.quantum.perc.compression.recursive_hamiltonian import native_integral_dmrg
    from tope.quantum.perc.compression.spin_tree import chain,balanced
    torch.set_num_threads(args.threads); lib=Path(args.output).resolve().with_suffix('.so')
    if args.engine=='complementary':
        kernel=GroupedWigner(build_complementary(lib),allow_fallback=args.allow_fallback); solver=adaptive_complementary_dmrg
    else:
        kernel=NativeWigner(build_wigner(lib));solver=native_integral_dmrg
    records=[]
    for p in sorted(Path(args.inputs).glob('*.FCIDUMP')):
        src,meta=IntegralColumns.fcidump(p);n=src.n;N=meta['electrons']
        if N%2 or meta['twoM']!=0:raise ValueError('This harness is restricted to closed singlet sectors')
        # orbital centroids must be supplied for physical geometry-guided trees.
        side=p.with_suffix('.positions.npy');physical=side.exists()
        if not physical and args.provenance=='enzyme':raise ValueError(f'Missing orbital centroids: {side}')
        positions=np.load(side) if physical else np.arange(n)[:,None].astype(float)
        if positions.ndim!=2 or positions.shape[0]!=n:raise ValueError('invalid orbital centroid array')
        ref=None
        if n<=args.exact_max:
            dat=fcidump.read(str(p),verbose=False);eri=ao2mo.restore(1,dat['H2'],n)
            ci=fci.direct_spin0.FCI();ci.conv_tol=1e-11
            ref,_=ci.kernel(dat['H1'],eri,n,(N//2,N//2),ecore=dat['ECORE'])
            if not ci.converged:raise RuntimeError('FCI did not converge')
            ref=float(ref)
        for cap in args.caps:
            for label,trees in [('fixed_chain',(chain(range(n)),)),('fixed_balanced',(balanced(range(n)),)),('adaptive',None)]:
                row=dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),norb=n,nelec=N,cap=cap,mode=label,reference_Eh=ref,physical_positions=physical,engine=args.engine,provenance=args.provenance)
                st=time.perf_counter();jobs=kernel.jobs
                try:
                    r=solver(src,positions,target=(N,0,0),native_kernel=kernel,cap=cap,compression_caps=tuple(c for c in args.caps if c<cap) if label=='adaptive' else (),candidate_trees=trees,sweeps=args.sweeps,rotation_budget=2 if label=='adaptive' else 0,two_node_budget=0,energy_tol=args.tol,**({'audit_reference':{'energy':ref}} if ref is not None else {}))
                    row.update(status='completed',energy_Eh=r.energy,error_Eh=None if ref is None else r.energy-ref,tree=repr(r.model.tree),solver_converged=bool(getattr(r.model,'converged',False)),audit_records=r.records)
                except Exception as e:row.update(status='failed',error=str(e),traceback=traceback.format_exc())
                row.update(seconds=time.perf_counter()-st,kernel_jobs=kernel.jobs-jobs)
                records.append(row);Path(args.output).write_text(json.dumps(records,indent=2,default=str))
    if not records:raise SystemExit('No FCIDUMP inputs found; nothing executed')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inputs');p.add_argument('--output',default='native_results.json');p.add_argument('--provenance',choices=['synthetic','enzyme'],required=True);p.add_argument('--engine',choices=['complementary','recursive'],default='complementary');p.add_argument('--caps',nargs='+',type=int,default=[2,4,8]);p.add_argument('--sweeps',type=int,default=8);p.add_argument('--exact-max',type=int,default=10);p.add_argument('--threads',type=int,default=1);p.add_argument('--tol',type=float,default=1e-6);p.add_argument('--allow-fallback',action='store_true');run(p.parse_args())
