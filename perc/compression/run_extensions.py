import json,math,time,os,platform
from pathlib import Path
from itertools import product,combinations
import torch
import numpy as np
from .spin_tree import SpinTree,spin_site,orbital_site,balanced,chain,search,expect
from .resource_extensions import generate_cells,field_response,audit_response,smooth_energy,trajectory,NeighborRanker
from .graph_resources import optimize_graphs,candidate_graphs
D=torch.float64

def kron(xs):
    out=xs[0]
    for x in xs[1:]:out=torch.kron(out,x)
    return out

def spin_benchmark():
    n=6;I=torch.eye(2,dtype=D);Z=torch.diag(torch.tensor([-1.,1.],dtype=D));X=torch.tensor([[0.,1.],[1.,0.]],dtype=D);Y=torch.tensor([[0,1j],[-1j,0]],dtype=torch.complex128)
    pairs=[(0,3),(1,4),(2,5)];ref=torch.zeros((2,)*n,dtype=D)
    for bits in product(range(2),repeat=3):
        b=list(bits)+[1-k for k in bits];ref[tuple(b)]=(-1)**sum(bits)/math.sqrt(8)
    ref=ref.flatten();ops={}
    for i,j in pairs:
        v=0
        for s in (X,Y,Z):v+=kron([s if k in (i,j) else I.to(s) for k in range(n)]).real/4
        ops[f'{i}-{j}']=v
    # Total S^2 operator in spin-1/2 space.
    S2=.75*n*torch.eye(2**n,dtype=D)
    for i,j in combinations(range(n),2):
        for s in (X,Y,Z):S2+=.5*kron([s if k in (i,j) else I.to(s) for k in range(n)]).real
    ops['S2']=S2
    x=torch.arange(n,dtype=D)[:,None];c=torch.zeros(n,n,dtype=D)
    for i,j in pairs:c[i,j]=c[j,i]=2
    m,b,rows=search([spin_site()]*n,ref,ops,{k:1e-8 for k in ops},x,cells=pairs,correlation=c,caps=(1,2),steps=0)
    base=SpinTree([spin_site()]*n,chain(range(n)),ref,cap=4);assert torch.allclose(base.state().abs(),ref.abs(),atol=1e-10)
    # Perturb a reduced coefficient chart and show variational recovery in exact spin sector.
    trial=SpinTree([spin_site()]*n,chain(range(n)),ref,cap=4)
    with torch.no_grad():
        gen=torch.Generator().manual_seed(5)
        for p in trial.params:p.add_(.08*torch.randn(p.shape,generator=gen,dtype=D))
    target={k:expect(ref,v).item() for k,v in ops.items()};before=max(abs(v.item()-target[k]) for k,v in trial.audit(ops).items());er,ok=trial.fit(ops,target,{k:1e-5 for k in ops},steps=150)
    return dict(selected=b,baseline=base.resources(x,pairs,c),fidelity=float(torch.vdot(m.state(),ref).abs().square().detach()),variational_before=before,variational_after=max(er.values()),variational_feasible=ok,all=rows)

def graph_benchmark():
    ref=torch.zeros(16,dtype=D);ref[0]=ref[-1]=2**-.5;I=torch.eye(2,dtype=D);Z=torch.diag(torch.tensor([1.,-1.],dtype=D));X=torch.tensor([[0.,1.],[1.,0.]],dtype=D)
    ops={'ZZ':kron([Z,Z,I,I]),'XXXX':kron([X]*4)};x=[[0.,0.],[1.,0.],[1.,1.],[0.,1.]]
    # Explicit loops included among automatically generated charts.
    m,b,rows=optimize_graphs(ref,[2]*4,x,ops,{k:1e-5 for k in ops},rank_caps=(1,2),steps=80,restarts=1,max_candidates=22,state_tol=1e-5)
    return dict(selected=b,candidates=len(rows),loop_candidates=sum(len(z['edges'])>=4 for z in rows),feasible=sum(z['feasible'] for z in rows),all=rows)

def response_benchmark():
    # An anisotropic three-state spin-free model, not molecular response data.
    H=torch.diag(torch.tensor([0.,1.2,3.],dtype=D));A=torch.tensor([[[.2,.7,.008],[.7,-.1,.0],[.008,0.,.3]],[[.1,.4,.006],[.4,.3,.0],[.006,0.,-.2]],[[.4,-.2,.004],[-.2,.1,0.],[.004,0.,.2]]],dtype=D)
    energy=lambda f:torch.linalg.eigvalsh(H-torch.einsum('i,ijk->jk',f,A))[0]
    small=lambda f:torch.linalg.eigvalsh(H[:2,:2]-torch.einsum('i,ijk->jk',f,A[:,:2,:2]))[0]
    ref,info=field_response(energy,.015);ref2,info2=field_response(energy,.0075);c,ci=field_response(small,.0075);tol={1:1e-6,2:1e-4,3:1e-3,4:1e-2};err,ok=audit_response(ref2,c,tol)
    return dict(components={str(k):3**k for k in ref},finite_field_convergence={str(k):float((v-ref2[k]).abs().max()) for k,v in ref.items()},errors=err,tolerances=tol,feasible=ok,full_matrix_elements=9,reduced_matrix_elements=4,fit_condition=info2['condition'],heldout_rmse=ci['heldout_rmse'])

def dynamics():
    # Smooth model energies with an actual switch; deliberately not molecular MD.
    e1=lambda x:.5*x.square().sum();e2=lambda x:.5*x.square().sum()+.02*(x.square().sum())**2
    score=lambda x:(x.abs().mean()-.2)/.6
    E=lambda x:smooth_energy(x,[e1,e2],[score])[0]
    x=torch.tensor([.9],dtype=D);v=torch.tensor([0.],dtype=D);out=[]
    for dt in (.02,.01,.005):
        path,energy=trajectory(x,v,1.,E,dt,round(40/dt));drift=float((energy-energy[0]).abs().max());out.append(dict(dt=dt,steps=len(energy)-1,max_energy_drift=drift,relative_drift=drift/float(energy[0]),min_x=float(path.abs().min()),max_x=float(path.abs().max())))
    return out

def cell_benchmark():
    x=[[0.],[1.],[2.],[3.]];corr=torch.zeros(4,4,dtype=D);corr[0,2]=corr[2,0]=.9
    a=generate_cells(x,4,1.1);b=generate_cells(x,4,1.1,corr,.5);assert (0,1,2) in b and (0,1,2) not in a
    return dict(geometric_cells=[list(c) for c in a],joint_cells=[list(c) for c in b])

def timeit(f,repeat=20):
    for _ in range(3):f()
    a=[]
    for _ in range(repeat):
        t=time.perf_counter_ns();f();a.append((time.perf_counter_ns()-t)/1e3)
    return float(np.median(a))

def hardware():
    # Exact product of singlets. Explicit dense vector vs compiled dimer contractions;
    # no dense 2^n x 2^n operator. This is a scaling control, not molecular timing.
    results=[];sing=torch.tensor([0.,1.,-1.,0.],dtype=D)/math.sqrt(2);z=torch.tensor([-1.,1.],dtype=D);w=torch.kron(z,z)
    for n in (8,12,16,20):
        ref=sing
        for _ in range(n//2-1):ref=torch.kron(ref,sing)
        dimer=SpinTree([spin_site()]*2,(0,1),sing,cap=1);comp=dimer.compile_product();ops=[torch.diag(z)]*2
        def dense():return (ref.square().reshape(4,-1)*w[:,None]).sum()
        def local():return dimer.product_expectation(comp,ops)
        # All other dimer factors exactly normalized and disconnected in this known reference.
        assert abs(dense()-local())<1e-10
        a=timeit(dense);b=timeit(local)
        # Logical state coefficients vs reduced weights; compiled local CG constants included separately.
        results.append(dict(sites=n,dense_bytes=ref.numel()*ref.element_size(),reduced_bytes=n//2*dimer.reduced_parameters*8,compiled_pair_bytes=4*8+2*4*8,dense_us=a,local_us=b,speedup=a/b))
    return dict(cpu=platform.processor() or platform.machine(),torch=torch.__version__,threads=torch.get_num_threads(),cases=results)

def predictor(metal):
    # Leave one chemical system out; descriptors are available before feasibility audit.
    rows=[]
    for m in metal:
        for r in m['all']:
            f=[m['determinant_dimension'],m['spin_sector_dimension'],r['cap'],r['reduced_parameters'],r['max_magnetic_rank'],r['geometry'],r['topology'],r['correlation']];y=max(v/(1e-8 if k=='spin_residual' else 1e-5 if k=='energy' else 1e-4) for k,v in r['errors'].items());rows.append((m['system'],f,math.log1p(y),r['feasible'],r['objective']))
    res=[]
    for g in sorted(set(r[0] for r in rows)):
        tr=[r for r in rows if r[0]!=g];te=[r for r in rows if r[0]==g];mod=NeighborRanker().fit([r[1] for r in tr],[r[2] for r in tr]);p,dist=mod.predict([r[1] for r in te]);order=sorted(range(len(te)),key=lambda i:(float(p[i]),te[i][4]));base=sorted(range(len(te)),key=lambda i:te[i][4]);first=lambda o:next((i+1 for i,j in enumerate(o) if te[j][3]),None)
        res.append(dict(group=g,candidates=len(te),feasible=sum(r[3] for r in te),first_feasible_rank=first(order),baseline_first_feasible=first(base),mean_abs_log_error=float((p-torch.tensor([r[2] for r in te],dtype=D)).abs().mean()),mean_nearest_distance=float(dist.mean())))
    return res

if __name__=='__main__':
    torch.set_num_threads(1);p=Path(__file__).parent;metal=json.loads((p/'metal_results.json').read_text());out={}
    for k,fn in [('spin',spin_benchmark),('graph',graph_benchmark),('response',response_benchmark),('dynamics',dynamics),('cells',cell_benchmark),('hardware',hardware),('predictor',lambda:predictor(metal))]:
        out[k]=fn();print(k,json.dumps({a:b for a,b in out[k].items() if a!='all'} if isinstance(out[k],dict) else out[k]),flush=True);(p/'extension_results.json').write_text(json.dumps(out,indent=2)+'\n')
