"""Native complementary solver and vendor GEMM measurements."""
import json,time,statistics,sys
from pathlib import Path
import torch
from .complementary import *
from .metal_benchmark import unpack,reference
from .benchmark_su2_dmrg import molecular
from .recursive_hamiltonian import RecursiveHamiltonian
from .direct_integrals import pivoted_columns
from .spin_tree import orbital_site,balanced

def run(lib,metal=True):
    torch.set_num_threads(1);serial=NativeWigner(lib);vendor=GroupedWigner(lib);gen=torch.Generator().manual_seed(14);result={}
    xs=[(torch.randn(32,48,dtype=D,generator=gen),torch.randn(48,32,dtype=D,generator=gen)) for _ in range(64)]
    outputs=[torch.zeros(32,32,dtype=D) for _ in xs];jobs=[('ab,bc->ac',p,o,1.) for p,o in zip(xs,outputs)]
    for k,name in [(serial,'serial_cblas'),(GroupedWigner(lib,mode='vendor_serial'),'mkl_serial'),(vendor,'mkl_grouped')]:
        action=k.schedule(jobs);times=[]
        for i in range(13):
            for o in outputs:o.zero_()
            t=time.perf_counter();action();times.append(time.perf_counter()-t)
        err=max(float((o-a@b).abs().max()) for (a,b),o in zip(xs,outputs));result[name]=dict(median_seconds=statistics.median(times[3:]),max_error=err)
    result['vendor_calls']=vendor.vendor_calls;result['vendor_matrices']=vendor.vendor_matrices;print(result,flush=True)
    path=Path(__file__).with_name('complementary_results.json');path.write_text(json.dumps(result,indent=2))
    if metal:
        row=json.loads(Path(__file__).with_name('metal_integrals.json').read_text())[0];n=row['n'];h,g=unpack(row);src=IntegralColumns.dense(h,g,0.);target=(row['na']+row['nb'],row['twoS'],row['na']-row['nb']);state,obs,eref,_,_=reference(row)
        t=time.perf_counter();m=ComplementarySU2([orbital_site()]*n,balanced(range(n)),target,2,native_kernel=vendor,local_limit=512);alg=m.prepare(src);print('algebra',alg.stats(),flush=True);e=m.sweep(src,3)+row['ec'];rep=dict(energy=e,exact=eref,error=abs(e-eref),seconds=time.perf_counter()-t,history=[x+row['ec'] for x in m.history],converged=m.converged,**alg.stats());rep['independent_recursive_energy']=m.expectation(RecursiveHamiltonian(pivoted_columns(src),target[0]))+row['ec'];_,op=molecular(row);errs={key:abs(m.expectation(o)-float(torch.vdot(state[obs[key].indices],obs[key].matrix@state[obs[key].indices]))) for key,o in op.items()};rep['max_charge_error']=max(v for k,v in errs.items() if k.startswith('q'));rep['max_spin_error']=max(v for k,v in errs.items() if k.startswith('spin'));result['metal']=rep;print(rep,flush=True)
    path.write_text(json.dumps(result,indent=2))
if __name__=='__main__':run(sys.argv[1],metal='--no-metal' not in sys.argv)
