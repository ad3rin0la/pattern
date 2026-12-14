import json, math, time, pathlib, argparse
import numpy as np
import torch
from scipy.sparse import csr_matrix, kron
from scipy.sparse.linalg import expm_multiply, eigsh
from tope.quantum.perc.mps_solver import ProductTerm, fermion_string, two_site_dmrg
from tope.quantum.perc.compression.tensor_train import TensorTrain
from tope.quantum.perc.electron_nuclear import (Hamiltonian, Observable, Controls, AdaptiveEN, ground_state, join, oscillator, norm, scale, ranks, round_bonds, schmidt_weights, HBAR)
torch.set_num_threads(1)
D=torch.float64

def fixture(modes=(6,5),coupling=.16):
    ne=4; ids=tuple(torch.eye(2,dtype=D) for _ in range(ne)); occ=torch.diag(torch.tensor([0.,1.],dtype=D))
    def prod(ops): return tuple(ops.get(j,ids[j]) for j in range(ne))
    e=[]
    for a,b in [(0,2),(1,3)]:
        for i,j in [(a,b),(b,a)]: e.append(ProductTerm(-.35,fermion_string(ne,[(i,True),(j,False)])))
        e.append(ProductTerm(4.,ids));e.extend(ProductTerm(-4.,prod({i:occ})) for i in (a,b))
        e.append(ProductTerm(8.,prod({a:occ,b:occ})))
    for a,b in [(0,1),(2,3)]:e.append(ProductTerm(1.2,prod({a:occ,b:occ})))
    E,core,_=two_site_dmrg(e,[1,1,0,0],bond_dim=4,sweeps=6)
    nuc=[oscillator(n,.17+.035*j) for j,n in enumerate(modes)];nids=tuple(torch.eye(n,dtype=D) for n in modes)
    def nt(j,o): return tuple(o if i==j else x for i,x in enumerate(nids))
    ts=[ProductTerm(t.coefficient,t.operators+nids) for t in e]
    for j,(h,q) in enumerate(nuc):
        ts.append(ProductTerm(1.,ids+nt(j,h)))
        if j<2:
            for i in range(ne):ts.append(ProductTerm(coupling*(1 if i<2 else -1)/(j+1),prod({i:occ})+nt(j,q)))
        else:ts.append(ProductTerm(.001/(j+1),prod({0:occ})+nt(j,q)))
    if len(modes)>1:ts.append(ProductTerm(.075,ids+tuple(nuc[j][1] if j<2 else nids[j] for j in range(len(modes)))))
    vectors=[]
    for j,n in enumerate(modes):
        v=torch.zeros(n,dtype=D);v[0]=1
        if j==0: v[0]=.8;v[1]=.6
        vectors.append(v)
    x=join(core,vectors);H=Hamiltonian(ts,ne)
    obs=[Observable('A_up_population',(ProductTerm(1.,prod({0:occ})+nids),),.002,1.),Observable('q0',(ProductTerm(1.,ids+nt(0,nuc[0][1])),),.002,2*float(torch.linalg.matrix_norm(nuc[0][1],ord=2))),Observable('double_occupancy',(ProductTerm(1.,prod({0:occ,1:occ})+nids),),.002,1.)]
    return H,x,obs,float(E)

def dense_state(x):
    a=x.cores[0][0]
    for c in x.cores[1:]: a=torch.tensordot(a,c,dims=([-1],[0]))
    return a[...,0].reshape(-1).numpy()

def matrix(terms):
    a=None
    for t in terms:
        b=csr_matrix([[t.coefficient]],dtype=complex)
        for o in t.operators:b=kron(b,csr_matrix(o.numpy()),format='csr')
        a=b if a is None else a+b
    return a

def dynamic(modes=(6,5),tol=.002,t_end=.8,dt=.2,reference=True):
    H,x,obs,E=fixture(modes)
    C=Controls(state_tolerance=tol,schmidt_tolerance=tol,energy_tolerance=.002,order=6,max_rank=16)
    solver=AdaptiveEN(H,obs,C);saved=[]
    start=time.perf_counter();y,hist=solver.run(x,t_end,dt,callback=lambda z,r:saved.append(z) if reference else None);elapsed=time.perf_counter()-start
    out=dict(shape=H.shape,full_dimension=math.prod(H.shape),initial_ranks=ranks(x),native_electronic_energy=E,mean_parameters=float(np.mean([r['parameters'] for r in hist])),final_parameters=y.parameters,seconds=elapsed,final_bound=hist[-1]['bound'],max_energy_drift=max(r['energy_error'] for r in hist),steps=len(hist),history=hist)
    if reference:
        ref=matrix(H.terms); o_matrices={o.name:matrix(H.observable(o).terms) for o in obs};v0=dense_state(x);v0/=np.linalg.norm(v0)
        errors=[];start=time.perf_counter()
        for z,r in zip(saved,hist):
            v=expm_multiply(-1j*r['t']/HBAR*ref,v0);w=dense_state(z);e=float(np.linalg.norm(v-w)); assert e<=r['bound']+1e-10,(e,r['bound'])
            oe={k:float(abs(np.vdot(v,M@v)-np.vdot(w,M@w))) for k,M in o_matrices.items()}
            for k,val in oe.items(): assert val<=r['observable_bounds'][k]+1e-10,(k,val,r['observable_bounds'][k])
            s=np.linalg.svd(v.reshape(math.prod(H.shape[:H.ne]),-1),compute_uv=False);tail=float(np.sum(s[1:]**2));te=abs(tail-r['schmidt_tail']);assert te<=r['bound']+1e-10
            errors.append(dict(state=e,observable=oe,schmidt_tail=te))
        out['reference_seconds']=time.perf_counter()-start;out['max_state_error']=max(e['state'] for e in errors);out['max_observable_errors']={o.name:max(e['observable'][o.name] for e in errors) for o in obs};out['max_schmidt_tail_error']=max(e['schmidt_tail'] for e in errors);out['errors']=errors
    return out

def check_ground():
    H,x,obs,E=fixture((4,4));M=matrix(H.terms);es=np.sort(eigsh(M,k=2,which='SA',return_eigenvectors=False))
    st,history=ground_state(H,[1,1,0,0,0,0],rank_schedule=(2,4,8,16),sweeps=12,gap_lower=float(es[1]-1e-8),residual_tolerance=1e-5)
    v=dense_state(st);ev=H.energy(st);res=float(np.linalg.norm(M@v-ev*v));assert res<=history[-1]['residual_bound']+1e-9
    assert history[-1]['accepted'], history
    if history[-1]['energy_bound'] is not None: assert ev-es[0]<=history[-1]['energy_bound']+1e-9
    return dict(reference_eigenvalues=es.tolist(),reference_assisted_gap=True,actual_residual=res,actual_energy_error=float(ev-es[0]),history=history)

def checks():
    rng=torch.Generator().manual_seed(22)
    def rand(shape): return torch.randn(shape,generator=rng,dtype=D)+1j*torch.randn(shape,generator=rng,dtype=D)
    a=TensorTrain((rand((1,3,3)),rand((3,4,4)),rand((4,3,1))))
    a=scale(a,1/norm(a));b,eb,_=round_bonds(a,(1,2),0.);actual=float(np.linalg.norm(dense_state(a)-dense_state(b)));assert abs(actual-eb)<1e-12
    s=np.linalg.svd(dense_state(a).reshape(3,-1),compute_uv=False)**2;assert np.max(np.abs(s-schmidt_weights(a,0).numpy()))<1e-12
    H,x,obs,E=fixture((4,3));y,e,_=H.action(x,(2,2,2,2,2),1e-8,shift=.12);err=float(np.linalg.norm((matrix(H.terms)@dense_state(x)-.12*dense_state(x))-dense_state(y)));assert err<=e+1e-10,(err,e)
    return dict(rounding_actual=actual,rounding_bound=eb,action_error=err,action_bound=e)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--stress',action='store_true',help='Optional expensive six-mode stress test'); args=parser.parse_args()
    data={'algebra':checks()};print('algebra passed',data['algebra'],flush=True)
    tasks=[('dynamics',lambda:dynamic()),('tight',lambda:dynamic(tol=.0002)),('ground',check_ground)]
    if args.stress: tasks.append(('large_modal',lambda:dynamic((4,4,4,4,4,4),tol=.002,t_end=.2,dt=.2,reference=False)))
    for k,fn in tasks:
        data[k]=fn();print(k,{a:b for a,b in data[k].items() if a not in ('history','errors')},flush=True)
        pathlib.Path(__file__).resolve().parents[1].joinpath('results.json').write_text(json.dumps(data,indent=2))
