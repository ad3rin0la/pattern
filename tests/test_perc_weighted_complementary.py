import math
from itertools import product
import numpy as np
import torch
import pytest
from tope.quantum.perc.compression.weighted_complementary import (WeightedSU2,weighted_tree,dense_audit,build_weighted,GroupedWigner,orbital_information,screen_integrals,screened_weighted_search,adaptive_weighted_dmrg)
from tope.quantum.perc.compression.direct_integrals import IntegralColumns,pivoted_columns
from tope.quantum.perc.compression.spin_tree import orbital_site,balanced,chain
from tope.quantum.perc.compression.recursive_hamiltonian import RecursiveHamiltonian
from tope.quantum.perc.compression.complementary import complementary_cut,dense_audit as old_dense
from tope.quantum.perc.compression.su2_dmrg import ProductTerm,D

@pytest.fixture(scope='session')
def kernel(tmp_path_factory):
    return GroupedWigner(build_weighted(tmp_path_factory.mktemp('weighted')/'weighted.so'),allow_fallback=True)

def source(n):
    gen=torch.Generator().manual_seed(41+n);h=torch.randn(n,n,generator=gen,dtype=D);h=(h+h.T)/2;L=torch.randn(3,n,n,generator=gen,dtype=D);L=(L+L.transpose(1,2))/2;g=torch.einsum('xpq,xrs->pqrs',L,L);return IntegralColumns.dense(h,g,.2)

def hubbard(n):
    h=torch.zeros(n,n,dtype=D);g=torch.zeros((n,)*4,dtype=D)
    for i in range(n):g[i,i,i,i]=2.
    for i in range(n-1):h[i,i+1]=h[i+1,i]=-1.
    return IntegralColumns.dense(h,g,.1)

def test_exact_recursive_dense(kernel):
    for n in (2,3,4):
        s=source(n);ref=old_dense(complementary_cut(s,n//2,kernel))
        for tree in (balanced(range(n)),chain(range(n))):
            a=weighted_tree(s,tree,kernel);torch.testing.assert_close(dense_audit(a),ref,atol=1e-11,rtol=1e-11)
            assert a.channels[-1]==1

def test_graded_reordered_nonsinglets(kernel):
    s=source(3)
    for t in [(2,0,0),(2,2,0),(2,2,2),(3,1,1)]:
        m=WeightedSU2([orbital_site()]*3,(2,(0,1)),t,2,native_kernel=kernel);H=RecursiveHamiltonian(pivoted_columns(s),t[0]);assert abs(m.expectation(s)-m.expectation(H))<1e-9
        e=m.sweep(s,2);assert abs(m.expectation(H)-e)<1e-9

def test_two_node(kernel):
    s=hubbard(3);m=WeightedSU2([orbital_site()]*3,((0,1),2),(2,0,0),2,native_kernel=kernel);m.sweep(s,3);e=m.expectation(s);z,report=m.two_node_step((0,1),s,2,energy_tol=1e-8);assert abs(z.expectation(s)-e)<1e-8 and report['accepted'];assert report['avoided_identity_elements']>0

def test_adaptive_and_streaming(kernel):
    s=hubbard(3);t=((0,1),2);m=WeightedSU2([orbital_site()]*3,t,(2,0,0),2,native_kernel=kernel,batch_jobs=3);e=m.sweep(s,3)
    r=adaptive_weighted_dmrg(s,[[0.],[1.],[2.]],target=(2,0,0),native_kernel=kernel,cap=2,compression_caps=(1,),candidate_trees=[t],rotation_budget=1,two_node_budget=0,sweeps=3,energy_tol=1e-8);assert abs(e-r.energy)<1e-8
    bad=WeightedSU2([orbital_site()]*3,t,(2,0,0),2,native_kernel=kernel,max_cached_elements=1)
    with pytest.raises(ValueError,match='cap'):bad.expectation(s)

def test_information_and_screening(kernel):
    n=2;s=hubbard(n);m=WeightedSU2([orbital_site()]*n,(0,1),(2,0,0),2,native_kernel=kernel);m.sweep(s,3);I=orbital_information(m);assert I[0,1]>0 and torch.allclose(I,I.T)
    # Reference exact 2-site singlet ground state (full dense audit).
    H=dense_audit(weighted_tree(s,(0,1),kernel));ids=[i for i in range(16) if i.bit_count()==2 and (i&10).bit_count()==1];_,u=torch.linalg.eigh(H[ids][:,ids]);v=torch.zeros(16,dtype=D);v[ids]=u[:,0];p=torch.linalg.svdvals(v.reshape(4,4)).square();ref=float(-2*(p*p.clamp_min(1e-30).log2()).sum());assert abs(float(I[0,1])-ref)<1e-9
    s=source(3);sc=screen_integrals(s,torch.arange(3,dtype=D)[:,None],torch.zeros(3,3,dtype=D),budget=.4);t=balanced(range(3));a=dense_audit(weighted_tree(s,t,kernel));b=dense_audit(weighted_tree(sc.source,t,kernel));assert float(torch.linalg.matrix_norm(a-b,ord=2))<=sc.operator_bound+1e-10

def test_screened_audit(kernel):
    s=hubbard(2);pos=[[0.],[1.]];corr=torch.zeros(2,2,dtype=D)
    _,r,rows,ref=screened_weighted_search(s,pos,target=(2,0,0),native_kernel=kernel,budgets=(8.,),correlation=corr,cap=2,sweeps=2,energy_tol=1e-7)
    assert any(not x['feasible'] and x['omitted_records']>0 for x in rows);assert r['feasible'] and r['omitted_records']==0

def test_streamed_local_action(kernel):
    s=hubbard(2);m=WeightedSU2([orbital_site()]*2,(0,1),(2,0,0),2,native_kernel=kernel,max_action_jobs=2,batch_jobs=2);e=m.sweep(s,2);assert abs(e-(.1+(2-math.sqrt(20))/2))<1e-9;assert m.plan_stats[-1]['streamed_actions']>0

def test_reordered_orbital_information(kernel):
    from tope.quantum.perc.compression.metal_benchmark import mutual
    s=hubbard(3);m=WeightedSU2([orbital_site()]*3,(2,(0,1)),(2,0,0),2,native_kernel=kernel);m.sweep(s,3)
    H=dense_audit(weighted_tree(s,balanced(range(3)),kernel));ids=[i for i in range(64) if i.bit_count()==2 and (i&0b101010).bit_count()==1];_,u=torch.linalg.eigh(H[ids][:,ids]);v=torch.zeros(64,dtype=D);v[ids]=u[:,0];torch.testing.assert_close(orbital_information(m),mutual(v,3),atol=1e-8,rtol=1e-8)

def test_warm_rank_precompiled(kernel):
    from tope.quantum.perc.compression.weighted_complementary import warm_rank
    s=hubbard(4);t=balanced(range(4));H=weighted_tree(s,t,kernel);m=WeightedSU2([orbital_site()]*4,t,(4,0,0),1,native_kernel=kernel);e=m.sweep(H,2);z=warm_rank(m,2,noise=0.);assert abs(z.expectation(H)-e)<1e-10
    z=warm_rank(m,2);e2=z.sweep(H,3);assert e2<=e+1e-9

def test_lru_cache_recompute(kernel):
    from tope.quantum.perc.compression.weighted_complementary import WeightedEnvironment
    s=hubbard(3);t=balanced(range(3));m=WeightedSU2([orbital_site()]*3,t,(2,0,0),2,native_kernel=kernel);a=weighted_tree(s,t,kernel);e=WeightedEnvironment(m,a);ref=e.value();max_message=max(e._size(x) for x in (*e.up.values(),*e.down.values()));z=WeightedEnvironment(m,a,max_cached_elements=max_message+1);assert abs(z.value()-ref)<1e-10;assert z.evicted_messages>0;assert z.peak_cached_elements<=max_message+1
