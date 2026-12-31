"""Independent archived-integral FCI vs native tree sweeps."""
import json,time
from pathlib import Path
from itertools import product,combinations
import torch
from .metal_benchmark import unpack,reference
from .spin_tree import orbital_site,chain,balanced
from .su2_dmrg import ProductTerm,group_spinorbital_terms,adaptive_su2_dmrg
D=torch.float64

def jw(n,factors):
    eye=torch.eye(2,dtype=D);z=torch.diag(torch.tensor([1.,-1.],dtype=D));a=torch.tensor([[0.,1.],[0.,0.]],dtype=D);r=[eye.clone() for _ in range(n)]
    for i,cr in factors:
        for j in range(i):r[j]=r[j]@z
        r[i]=r[i]@(a.T if cr else a)
    return tuple(r)

def compact(n,terms):
    out={}
    for v,ops in terms:
        if abs(v)<1e-13:continue
        w=jw(2*n,ops)
        if any(not bool(o.any()) for o in w):continue
        key=tuple(o.numpy().tobytes() for o in w)
        out[key]=(out.get(key,(0.,None))[0]+v,w)
    return group_spinorbital_terms([ProductTerm(v,w) for v,w in out.values() if abs(v)>1e-13])

def molecular(row):
    n=row['n'];h,g=unpack(row)
    terms=[(h[p,q],[(2*p+s,1),(2*q+s,0)]) for p,q,s in product(range(n),range(n),range(2))]
    terms +=[(.5*g[p,q,r,s],[(2*p+a,1),(2*r+b,1),(2*s+b,0),(2*q+a,0)]) for p,q,r,s,a,b in product(range(n),range(n),range(n),range(n),range(2),range(2))]
    H=compact(n,terms);obs={}
    for i in range(n):obs[f'q{i}']=compact(n,[(1.,[(2*i+s,1),(2*i+s,0)]) for s in range(2)])
    for i,j in combinations(range(n),2):
        ts=[(.25*(-1)**(a+b),[(2*i+a,1),(2*i+a,0),(2*j+b,1),(2*j+b,0)]) for a,b in product(range(2),repeat=2)]
        ts +=[(.5,[(2*i,1),(2*i+1,0),(2*j+1,1),(2*j,0)]),(.5,[(2*i+1,1),(2*i,0),(2*j,1),(2*j+1,0)])]
        obs[f'spin{i}_{j}']=compact(n,ts)
    return H,obs

def run(systems=None):
    torch.set_num_threads(1);res=[];path=Path(__file__).with_name('native_su2_results.json')
    for row in json.loads(Path(__file__).with_name('metal_integrals.json').read_text()):
        if systems and not any(v in row['system'] for v in systems):continue
        t0=time.perf_counter();n=row['n'];print('start',row['system'],n,flush=True);v,refops,ref,nd,sd=reference(row);H,obs=molecular(row);print('terms',len(H),flush=True)
        target=(row['na']+row['nb'],row['twoS'],row['na']-row['nb'])
        try:
            r=adaptive_su2_dmrg(H,[orbital_site()]*n,torch.arange(n,dtype=D)[:,None],target=target,observables=obs,tolerances={k:1e-4 for k in obs},energy_tol=1e-5,caps=(1,2,4),candidate_trees=[balanced(range(n)),chain(range(n))],sweeps=4,refine_sweeps=0,local_limit=512,local_elements=3_000_000,batch=64)
            vals={k:float(torch.vdot(v[o.indices],o.matrix@v[o.indices])) for k,o in refops.items() if k in obs};err={k:abs(r.observables[k]-val) for k,val in vals.items()};out=dict(system=row['system'],n=n,sector_dimension=nd,spin_dimension=sd,exact_energy=ref,dmrg_energy=r.energy+row['ec'],dmrg_high_energy=r.reference_energy+row['ec'],error=abs(r.energy+row['ec']-ref),max_charge_error=max(v for k,v in err.items() if k.startswith('q')),max_spin_error=max(v for k,v in err.items() if k.startswith('spin')),tree=repr(r.model.tree),cap=r.model.cap,**r.model.resources(torch.arange(n,dtype=D)[:,None]),local_solves=r.model.local_solves,max_local_dimension=r.model.max_local_dimension,max_magnetic_dimension=r.model.max_magnetic_dimension,terms=len(H),seconds=time.perf_counter()-t0,records=r.records)
        except Exception as e:out=dict(system=row['system'],error=str(e),seconds=time.perf_counter()-t0)
        res.append(out);path.write_text(json.dumps(res,indent=2));print({k:v for k,v in out.items() if k!='records'},flush=True)
if __name__=='__main__':
    import sys
    run(sys.argv[1:])
