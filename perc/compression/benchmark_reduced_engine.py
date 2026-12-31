"""Reproducible timing and accuracy checks; no full-CAS claim."""
import json,time,tempfile,math
from pathlib import Path
import torch
from .spin_tree import spin_site,orbital_site,chain,balanced
from .su2_dmrg import SU2TreeDMRG
from .reduced_engine import MatrixFreeSU2,adaptive_reduced_dmrg,reduced_expectation,rotate_right
from .native_blocks import NativeGram,build_native
from .benchmark_su2_dmrg import molecular
from .metal_benchmark import reference
from .reduced_benchmark_helpers import spin_pair,dense
D=torch.float64

def run():
    torch.set_num_threads(1);rows={}
    n=6;h=sum((spin_pair(n,i,i+1) for i in range(n-1)),[]);ref=float(torch.linalg.eigvalsh(dense(h))[0]);out=[]
    for name,cls,kw in [('dense_local',SU2TreeDMRG,{}),('matrix_free_magnetic',MatrixFreeSU2,{}),('matrix_free_reduced',MatrixFreeSU2,{'backend':'reduced'})]:
        m=cls([spin_site()]*n,chain(range(n)),(0,0,0),cap=3,**kw);t=time.perf_counter();e=m.sweep(h,4);elapsed=time.perf_counter()-t
        out.append(dict(method=name,energy=e,error=abs(e-ref),seconds=elapsed,local_dimension=m.max_local_dimension,magnetic_basis_dimension=m.max_magnetic_dimension,matvecs=getattr(m,'matvecs',None)))
    rows['spin_chain']=out
    m=MatrixFreeSU2([spin_site()]*n,chain(range(n)),(0,0,0),cap=1);e=m.sweep(h,4);child=m.nodes[2].tree;before=m.resources(torch.arange(n,dtype=D)[:,None]);z,report=m.two_node_step(child,h,1,observables={'pair':spin_pair(n,2,3)},tolerances={'pair':1e-10},energy_tol=1e-10)
    rows['two_node']=dict(energy_before=e,energy_after=z.expectation(h),before=before,after=z.resources(torch.arange(n,dtype=D)[:,None]),report=report)
    with tempfile.TemporaryDirectory() as d:
        lib=NativeGram(build_native(Path(d)/'gram.so'));gen=torch.Generator().manual_seed(0);blocks=[torch.randn(128,16,dtype=D,generator=gen) for _ in range(20)];base=lambda:sum(x.T@x for x in blocks);native=lambda:lib(blocks,16)
        err=float((base()-native()).abs().max());timing={}
        for name,fun in [('torch',base),('cpp',native)]:
            for _ in range(10):fun()
            t=time.perf_counter()
            for _ in range(300):fun()
            timing[name]=(time.perf_counter()-t)/300
        rows['native_gram']=dict(max_error=err,seconds_per_call=timing,torch_over_cpp=timing['torch']/timing['cpp'])
    path=Path(__file__).with_name('metal_integrals.json');row=next(r for r in json.loads(path.read_text()) if 'fe2s2' in r['system'].lower());v,ro,refE,nd,sd=reference(row);H,obs=molecular(row);n=row['n'];t=time.perf_counter();target=(row['na']+row['nb'],row['twoS'],row['na']-row['nb']);audit={'energy':refE-row['ec'],**{k:float(torch.vdot(v[o.indices],o.matrix@v[o.indices])) for k,o in ro.items() if k in obs}}
    r=adaptive_reduced_dmrg(H,[orbital_site()]*n,torch.arange(n,dtype=D)[:,None],target=target,observables=obs,tolerances={k:1e-4 for k in obs},energy_tol=1e-5,cap=4,compression_caps=(1,2,3),candidate_trees=[chain(range(n))],sweeps=4,rotation_budget=0,two_node_budget=0,local_limit=512,local_elements=3_000_000,audit_reference=audit)
    rows['Fe2S2_CAS4e4o']=dict(exact=refE,energy=r.energy+row['ec'],errors=r.errors,resources=r.model.resources(torch.arange(n,dtype=D)[:,None]),seconds=time.perf_counter()-t,matvecs=r.model.matvecs,records=r.records)
    return rows
if __name__=='__main__':
    r=run();Path(__file__).with_name('reduced_engine_results.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:({kk:vv for kk,vv in v.items() if kk!='records'} if isinstance(v,dict) else v) for k,v in r.items()},indent=2))
