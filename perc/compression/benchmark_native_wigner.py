"""Native kernel benchmark; optional bounded Fe2S2 solve."""
import torch,time,json,argparse
from pathlib import Path
from .native_wigner import NativeWigner,NativeSU2
from .compiled_wigner import CompiledSU2
from .reduced_engine import ReorderedSU2
from .spin_tree import spin_site,orbital_site,chain
from .benchmark_compiled_wigner import spin_pair
from .direct_integrals import IntegralColumns,pivoted_columns,FactorHamiltonian
from .recursive_hamiltonian import RecursiveHamiltonian,FrozenRecursive
from .metal_benchmark import unpack,reference
from .benchmark_su2_dmrg import molecular

def run(library,metal=False):
    p=Path(__file__).with_name('native_wigner_results.json');data={};n=6;H=sum((spin_pair(n,i,i+1) for i in range(n-1)),[]);k=NativeWigner(library);rows=[]
    for name,cls,kw in [('magnetic',ReorderedSU2,dict(backend='magnetic')),('compiled',CompiledSU2,{}),('native',NativeSU2,dict(native_kernel=k))]:
        ts=[]
        for rep in range(3):
            m=cls([spin_site()]*n,chain(range(n)),(0,0,0),2,**kw);t=time.perf_counter();e=m.sweep(H,4);ts.append(time.perf_counter()-t)
        rows.append(dict(backend=name,energy=e,times=ts,median=sorted(ts)[1],matvecs=m.matvecs));print(rows[-1],flush=True)
    data['spin']=rows;data['hardware']=dict(torch=torch.__version__,threads=torch.get_num_threads(),cuda=torch.cuda.is_available());p.write_text(json.dumps(data,indent=2))
    row=json.loads(Path(__file__).with_name('metal_integrals.json').read_text())[0];h,g=unpack(row);s=IntegralColumns.dense(h,g,row['ec']);f=pivoted_columns(s);R=RecursiveHamiltonian(f,4);parts,rep=R.build_recursive();old,oldrep=FactorHamiltonian(f).build();print('metal storage',rep['stored_elements'],rep['avoided_raw_square_elements'],oldrep['elements'],flush=True);data['metal_storage']={k:v for k,v in rep.items() if k!='channels'};data['metal_storage']['rounded_square_elements']=oldrep['elements'];p.write_text(json.dumps(data,indent=2))
    if not metal:return
    s=IntegralColumns.dense(h,g,0.);R=FrozenRecursive(*RecursiveHamiltonian(pivoted_columns(s),4).build_recursive());m=NativeSU2([orbital_site()]*4,chain(range(4)),(4,0,0),2,native_kernel=k,local_limit=512);t=time.perf_counter();print('start metal sweep',flush=True);e=m.sweep(R,2);print('metal energy',e+row['ec'],'elapsed',time.perf_counter()-t,flush=True);v,refops,ref,_,_=reference(row);_,obs=molecular(row);errors={key:abs(m.expectation(o)-float(torch.vdot(v[refops[key].indices],refops[key].matrix@v[refops[key].indices]))) for key,o in obs.items()};data['metal_solve']=dict(energy=e+row['ec'],exact=ref,energy_error=abs(e+row['ec']-ref),max_observable_error=max(errors.values()),errors=errors,history=m.history,converged=m.converged,seconds=time.perf_counter()-t);p.write_text(json.dumps(data,indent=2));print(data['metal_solve'],flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('library');ap.add_argument('--metal',action='store_true');a=ap.parse_args();torch.set_num_threads(1);run(a.library,a.metal)
