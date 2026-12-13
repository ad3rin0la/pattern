import math
import torch
import pytest
from tope.quantum.perc.compression.compiled_wigner import CompiledSU2,Environment,BlockMetric,canonical_center,local_response,response_target_bond
from tope.quantum.perc.compression.direct_integrals import IntegralColumns,pivoted_columns,FactorHamiltonian,one_body_channels
from tope.quantum.perc.compression.su2_dmrg import ProductTerm
from tope.quantum.perc.compression.spin_tree import spin_site,orbital_site,chain,balanced
from test_perc_native_su2_dmrg import spin_pair,hubbard,dense
D=torch.float64

def dense_mpo(w):
    x=w.cores[0][0]
    for a in w.cores[1:]:x=torch.einsum('apq,abrs->bprqs',x,a).reshape(a.shape[1],x.shape[1]*a.shape[2],x.shape[2]*a.shape[3])
    return x[0]

def test_cached_action_metric():
    n=4;h=sum((spin_pair(n,i,i+1) for i in range(n-1)),[]);m=CompiledSU2([spin_site()]*n,chain(range(n)),(0,0,0),2)
    ctx=m._contexts(m.prepare(h));norm=Environment(m,m.identity)
    for a in m.nodes:
        cores={id(k):m._core(k) for k in m.nodes};B=m._core(a,True);N=m._matrix(a,m.identity,cores,B);A=m._matrix(a,m.prepare(h),cores,B);p=len(A);x=torch.arange(1,p+1,dtype=D)
        torch.testing.assert_close(ctx[0].local_action(a)(x),A@x,atol=1e-10,rtol=1e-10)
        metric=BlockMetric(norm.norm_factors(a));Q=torch.stack([metric.expand(v) for v in torch.eye(metric.dimension,dtype=D)],1)
        torch.testing.assert_close(Q.T@N@Q,torch.eye(metric.dimension,dtype=D),atol=1e-9,rtol=1e-9)
        m._solve(a,ctx,norm,1e-11)
        assert abs(sum(v.value() for v in ctx)/norm.value()-m.expectation(h))<1e-10
    assert abs(m.sweep(h,4)+1.6160254037844386)<1e-10

@pytest.mark.parametrize('M',[0,2])
def test_nonsinglet(M):
    n=4;h=sum((spin_pair(n,i,i+1) for i in range(n-1)),[]);m=CompiledSU2([spin_site()]*n,chain(range(n)),(0,2,M),2)
    assert abs(m.sweep(h,4)+.9571067811865475)<1e-10
    assert abs(m.expectation(h)-m.history[-1])<1e-10

def test_direct_mpo():
    h=torch.tensor([[0.,-1.],[-1.,0.]],dtype=D);g=torch.zeros((2,)*4,dtype=D);g[0,0,0,0]=g[1,1,1,1]=4
    f=pivoted_columns(IntegralColumns.dense(h,g));assert f.converged and f.columns_read==2
    H=FactorHamiltonian(f);parts,report=H.build();assert report['integral_operator_bound']==0
    torch.testing.assert_close(sum(dense_mpo(w) for w in parts),dense(hubbard(2)),atol=1e-11,rtol=1e-11)
    for tree in [(0,1),(1,0)]:
        m=CompiledSU2([orbital_site()]*2,tree,(2,0,0),2)
        assert abs(m.sweep(H,3)-(4-math.sqrt(32))/2)<1e-10
    with pytest.raises(ValueError,match='unconverged'):list(FactorHamiltonian(pivoted_columns(IntegralColumns.dense(h,g),max_rank=1)).components())
    with pytest.raises(ValueError,match='total storage cap'):FactorHamiltonian(f,max_total_elements=1).build()

def test_nondiagonal_factors():
    L=torch.tensor([[.6,.2],[.2,.3]],dtype=D);h=torch.tensor([[.4,-.5],[-.5,.2]],dtype=D);g=torch.einsum('pq,rs->pqrs',L,L);f=pivoted_columns(IntegralColumns.dense(h,g));parts,_=FactorHamiltonian(f).build()
    a=dense_mpo(one_body_channels(h));b=dense_mpo(one_body_channels(L));c=dense_mpo(one_body_channels(L@L));torch.testing.assert_close(sum(dense_mpo(w) for w in parts),a+.5*(b@b-c),atol=1e-11,rtol=1e-11)

def test_fcidump(tmp_path):
    p=tmp_path/'FCIDUMP';p.write_text(' &FCI NORB=2,NELEC=2,MS2=0,\n &END\n 4.0 1 1 1 1\n 4.0 2 2 2 2\n -1.0 2 1 0 0\n 0.5 0 0 0 0\n');s,meta=IntegralColumns.fcidump(p);assert meta['electrons']==2;H=FactorHamiltonian(pivoted_columns(s));m=CompiledSU2([orbital_site()]*2,(0,1),(2,0,0),2);assert abs(m.sweep(H,3)-(.5+(4-math.sqrt(32))/2))<1e-10

def test_response_center():
    n=4;h=sum((spin_pair(n,i,i+1) for i in range(n-1)),[]);v=spin_pair(n,0,1);m=CompiledSU2([spin_site()]*n,balanced(range(n)),(0,0,0),2);m.sweep(h,4);m.canonicalize();r,report=local_response(m,m.tree,h,v)
    e=lambda t:float(torch.linalg.eigvalsh(dense(h)+t*dense(v))[0]);dt=1e-3;fd=(e(dt)-2*e(0)+e(-dt))/dt**2
    assert abs(report['energy_second_derivative']-fd)<1e-6
    z=canonical_center(m,m.nodes[0].tree);assert abs(z.expectation(h)-m.expectation(h))<1e-10
    for f in Environment(z,z.identity).norm_factors(z.nodes[0]).values():
        for g in f:torch.testing.assert_close(g,torch.eye(len(g),dtype=D),atol=1e-9,rtol=1e-9)
    _,audit=response_target_bond(m,[r],m.nodes[0].tree,1);assert audit['accepted']

def test_actual_response_truncation():
    # Expand edge to a two-dimensional multiplicity, then keep both response
    # channels under a tight joint norm-loss audit.
    n=4;h=sum((spin_pair(n,i,i+1) for i in range(n-1)),[]);v=spin_pair(n,0,1);m=CompiledSU2([spin_site()]*n,chain(range(n)),(0,0,0),1);m.sweep(h,3)
    ch=m.root.left;m.canonicalize();m.expand_edge(ch);m.optimize_node(m.root,m.prepare(h));r,info=local_response(m,m.tree,h,v)
    _,audit=response_target_bond(m,[r],ch.tree,1,loss_tol=1e-6);assert not audit['accepted'] and max(audit['norm_losses'])>.1

def test_two_node():
    n=4;h=sum((spin_pair(n,i,i+1) for i in range(n-1)),[]);m=CompiledSU2([spin_site()]*n,chain(range(n)),(0,0,0),1);m.sweep(h,3);ch=m.root.left
    z,report=m.two_node_step(ch.tree,h,2,energy_tol=1e-9);assert abs(z.expectation(h)+1.6160254037844386)<1e-9

def test_integrated_driver():
    from tope.quantum.perc.compression.compiled_wigner import integral_direct_dmrg
    h=torch.tensor([[0.,-1.],[-1.,0.]],dtype=D);g=torch.zeros((2,)*4,dtype=D);g[0,0,0,0]=g[1,1,1,1]=4
    r=integral_direct_dmrg(IntegralColumns.dense(h,g),[[0.],[1.]],target=(2,0,0),cap=2,compression_caps=(1,),candidate_trees=[(0,1),(1,0)],sweeps=2,rotation_budget=0,two_node_budget=0)
    assert abs(r.energy-(4-math.sqrt(32))/2)<1e-10 and r.model.plan_stats
