import math
import pytest
import torch
from tope.quantum.perc.compression.native_wigner import NativeWigner,build_wigner,NativeSU2,NativeEnvironment
from tope.quantum.perc.compression.compiled_wigner import CompiledSU2
from tope.quantum.perc.compression.direct_integrals import IntegralColumns,pivoted_columns,FactorHamiltonian
from tope.quantum.perc.compression.recursive_hamiltonian import RecursiveHamiltonian,native_integral_dmrg,channel_bound
from tope.quantum.perc.compression.active_space import project_active_space
from tope.quantum.perc.compression.global_response import global_field_response,cross_overlap
from tope.quantum.perc.compression.spin_tree import spin_site,orbital_site,chain,balanced
from test_perc_native_su2_dmrg import spin_pair,hubbard,dense
from test_perc_compiled_wigner import dense_mpo
D=torch.float64

@pytest.fixture(scope='session')
def kernel(tmp_path_factory):return NativeWigner(build_wigner(tmp_path_factory.mktemp('native')/'wigner.so'))

@pytest.mark.parametrize('eq,shapes', [('tijq,tuvr,iux,jvy,qrs->txys',[(2,2,3,2),(2,3,2,2),(2,3,2),(3,2,2),(2,2,3)]),('ltijq,truvs,iux,jvy,qsk->lrxyk',[(2,3,2,2,2),(3,2,2,2,2),(2,2,2),(2,2,2),(2,2,3)]),('tijq,tuvr,jvy,qrs,txys->iux',[(2,2,3,2),(2,3,2,2),(3,2,2),(2,2,3),(2,2,2,3)])])
def test_native_equations(kernel,eq,shapes):
    gen=torch.Generator().manual_seed(8);xs=tuple(torch.randn(s,dtype=D,generator=gen) for s in shapes);ref=torch.einsum(eq,*xs);y=torch.zeros_like(ref, memory_format=torch.contiguous_format)
    run=kernel.schedule([(eq,xs,y,.5),(eq,xs,y,-.2)]);run();torch.testing.assert_close(y,.3*ref,atol=1e-10,rtol=1e-10)
    y.zero_();xs[0].mul_(2);run();torch.testing.assert_close(y,.6*ref,atol=1e-10,rtol=1e-10)

@pytest.mark.parametrize('M',[0,2])
def test_native_spin(kernel,M):
    n=4;h=sum((spin_pair(n,i,i+1) for i in range(n-1)),[]);m=NativeSU2([spin_site()]*n,chain(range(n)),(0,2,M),2,native_kernel=kernel)
    assert abs(m.sweep(h,4)+.9571067811865475)<1e-10
    assert abs(m.expectation(h)-m.history[-1])<1e-10

def test_recursive_hubbard(kernel):
    h=torch.tensor([[0.,-1.],[-1.,0.]],dtype=D);g=torch.zeros((2,)*4,dtype=D);g[0,0,0,0]=g[1,1,1,1]=4;s=IntegralColumns.dense(h,g)
    for tree in [(0,1),(1,0)]:
        m=NativeSU2([orbital_site()]*2,tree,(2,0,0),2,native_kernel=kernel);H=RecursiveHamiltonian(pivoted_columns(s),2);assert abs(m.sweep(H,3)-(4-math.sqrt(32))/2)<1e-10
        assert abs(m.expectation(H)-m.expectation(FactorHamiltonian(pivoted_columns(s))))<1e-10
    r=native_integral_dmrg(s,[[0.],[1.]],target=(2,0,0),native_kernel=kernel,cap=2,compression_caps=(1,),candidate_trees=[(0,1),(1,0)],sweeps=2,rotation_budget=0,two_node_budget=0);assert abs(r.energy-(4-math.sqrt(32))/2)<1e-10

def test_screening(kernel):
    h=torch.tensor([[0.,-1.],[-1.,0.]],dtype=D);g=torch.zeros((2,)*4,dtype=D);g[0,0,0,0]=4;g[1,1,1,1]=.001
    f=pivoted_columns(IntegralColumns.dense(h,g));full=RecursiveHamiltonian(f,2);screen=RecursiveHamiltonian(f,2,[[0.],[1.]],torch.zeros(2,2),.0011);parts,rep=screen.build_recursive();assert rep['omitted']==1 and rep['omission_operator_bound']<=.0011
    m=NativeSU2([orbital_site()]*2,(0,1),(2,0,0),2,native_kernel=kernel);e=m.sweep(screen,3);assert abs(m.expectation(full)-e)<=rep['omission_operator_bound']+1e-10

def test_nested_projection():
    gen=torch.Generator().manual_seed(3);n=3;h=torch.randn(n,n,dtype=D,generator=gen);h=(h+h.T)/2;L=torch.randn(n,n,dtype=D,generator=gen);L=(L+L.T)/2;g=torch.einsum('pq,rs->pqrs',L,L);s=IntegralColumns.dense(h,g,.5)
    p=project_active_space(s,4,[1,2],[0]);full=sum(dense_mpo(w) for w in FactorHamiltonian(pivoted_columns(s)).components());sub=sum(dense_mpo(w) for w in FactorHamiltonian(pivoted_columns(p.source)).components());torch.testing.assert_close(sub,full[3*16:4*16,3*16:4*16],atol=1e-10,rtol=1e-10)

def test_global_response(kernel):
    n=4;h=sum((spin_pair(n,i,i+1) for i in range(n-1)),[]);v=spin_pair(n,0,1);m=NativeSU2([spin_site()]*n,balanced(range(n)),(0,0,0),2,native_kernel=kernel);m.sweep(h,4);r=global_field_response(m,h,v,field=.001,sweeps=4);s=global_field_response(m,h,v,field=.0005,sweeps=4)
    assert abs(r.energy_second_derivative+.07216878365)<1e-6 and abs(r.norm-s.norm)<1e-6
    assert abs(r.overlap(s)-r.norm*s.norm)<1e-7

def test_joint_screening(kernel):
    from tope.quantum.perc.compression.recursive_hamiltonian import joint_native_search
    h=torch.tensor([[0.,-1.],[-1.,0.]],dtype=D);g=torch.zeros((2,)*4,dtype=D);g[0,0,0,0]=4;g[1,1,1,1]=.001
    s=IntegralColumns.dense(h,g)
    r=joint_native_search(s,[[0.],[1.]],target=(2,0,0),native_kernel=kernel,budgets=(.0011,),energy_tol=.002,cap=2,compression_caps=(),candidate_trees=[(0,1)],sweeps=3,rotation_budget=0,two_node_budget=0)
    assert r.records[1]['retained']==1 and r.records[1]['accepted'];assert r.cost['operator_elements']<r.records[0]['cost']['operator_elements']
    r=joint_native_search(s,[[0.],[1.]],target=(2,0,0),native_kernel=kernel,budgets=(.0011,),energy_tol=1e-10,cap=2,compression_caps=(),candidate_trees=[(0,1)],sweeps=3,rotation_budget=0,two_node_budget=0)
    assert not r.records[1]['accepted']

def test_implicit_two_node(kernel):
    n=4;h=sum((spin_pair(n,i,i+1) for i in range(n-1)),[]);m=NativeSU2([spin_site()]*n,chain(range(n)),(0,0,0),1,native_kernel=kernel);m.sweep(h,3)
    z,report=m.two_node_step(m.root.left.tree,h,2,observables={'pair':spin_pair(n,0,1)},tolerances={'pair':1e-8},energy_tol=1e-9)
    assert abs(z.expectation(h)+1.6160254037844386)<1e-9 and report['avoided_identity_elements']>0 and report['accepted']

def test_recursive_global_response(kernel):
    from tope.quantum.perc.compression.direct_integrals import one_body_channels
    h=torch.tensor([[0.,-1.],[-1.,0.]],dtype=D);g=torch.zeros((2,)*4,dtype=D);g[0,0,0,0]=g[1,1,1,1]=4
    H=RecursiveHamiltonian(pivoted_columns(IntegralColumns.dense(h,g)),2);v=one_body_channels(torch.diag(torch.tensor([1.,-1.],dtype=D)))
    m=NativeSU2([orbital_site()]*2,(0,1),(2,0,0),2,native_kernel=kernel);m.sweep(H,3)
    a=global_field_response(m,H,v,field=.001,sweeps=4);b=global_field_response(m,H,v,field=.0005,sweeps=4)
    mat=sum(dense_mpo(w) for w in FactorHamiltonian(H.density).components());V=dense_mpo(v)
    ids=[3,6,9,12];mat=mat[ids][:,ids];V=V[ids][:,ids];e=lambda t:float(torch.linalg.eigvalsh(mat+t*V)[0]);ref=(e(.001)-2*e(0)+e(-.001))/.001**2
    assert abs(a.energy_second_derivative-ref)<1e-7 and abs(a.norm-b.norm)<1e-6
