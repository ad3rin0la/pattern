import torch, numpy as np
import pytest
from pathlib import Path
from tope.quantum.perc.compression.complementary import *
from tope.quantum.perc.compression.direct_integrals import IntegralColumns
from tope.quantum.perc.compression.metal_benchmark import unpack,reference
from tope.quantum.perc.compression.reduced_benchmark_helpers import dense, jw
from tope.quantum.perc.compression.su2_dmrg import ProductTerm
from itertools import product
LIB=None

@pytest.fixture(scope='session',autouse=True)
def combined_library(tmp_path_factory):
    global LIB
    LIB=build_complementary(tmp_path_factory.mktemp('complementary')/'combined.so')

def test_grouped():
    k=GroupedWigner(LIB,allow_fallback=True)
    if k.symbol is None:pytest.skip("LP64 grouped vendor symbol unavailable")
    torch.manual_seed(1);jobs=[];ref=[];outputs=[]
    for a,b,c in [(20,15,13),(20,15,13),(13,16,17)]:
        x=torch.randn(a,b,dtype=D);y=torch.randn(b,c,dtype=D);z=torch.zeros(a,c,dtype=D);jobs.append(('ab,bc->ac',(x,y),z,1.));ref.append(x@y);outputs.append(z)
    k.schedule(jobs)();assert k.vendor_calls and k.vendor_matrices==3
    for a,b in zip(outputs,ref):torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)

def test_coupled_cut():
    for n in (2,3):
        rng=np.random.default_rng(4);h=rng.normal(size=(n,n));h=(h+h.T)/2;L=rng.normal(size=(3,n,n));L=(L+L.transpose(0,2,1))/2;g=np.einsum('xpq,xrs->pqrs',L,L);src=IntegralColumns.dense(h,g,.2);k=GroupedWigner(LIB,allow_fallback=True)
        terms=[ProductTerm(.2,tuple(torch.eye(2,dtype=D) for _ in range(2*n)))];terms +=[ProductTerm(h[p,q],jw(2*n,[(2*p+s,True),(2*q+s,False)])) for p,q,s in product(range(n),range(n),range(2))]
        terms +=[ProductTerm(.5*g[p,q,r,s],jw(2*n,[(2*p+a,True),(2*r+b,True),(2*s+b,False),(2*q+a,False)])) for p,q,r,s,a,b in product(range(n),range(n),range(n),range(n),range(2),range(2))]
        H=dense(terms)
        for cut in range(1,n):
            C=complementary_cut(src,cut,k);A=dense_audit(C);torch.testing.assert_close(A,H,atol=1e-11,rtol=1e-11)

def test_tree_complement():
    from tope.quantum.perc.compression.spin_tree import orbital_site
    from tope.quantum.perc.compression.recursive_hamiltonian import RecursiveHamiltonian
    from tope.quantum.perc.compression.direct_integrals import pivoted_columns
    h=torch.tensor([[0.,-1.,.1],[-1.,.2,-.8],[.1,-.8,.3]],dtype=D);g=torch.zeros((3,)*4,dtype=D)
    for i in range(3):g[i,i,i,i]=2.
    s=IntegralColumns.dense(h,g,.1);ker=GroupedWigner(LIB,allow_fallback=True)
    for tree in [((0,1),2),((2,0),1)]:
        m=ComplementarySU2([orbital_site()]*3,tree,(2,0,0),2,native_kernel=ker)
        H=RecursiveHamiltonian(pivoted_columns(s),2)
        assert abs(m.expectation(s)-m.expectation(H))<1e-10
        e=m.sweep(s,3);assert abs(m.expectation(H)-e)<1e-10
        denseH=dense_audit(complementary_cut(s,1,ker));ids=[i for i in range(64) if i.bit_count()==2 and (i&0b101010).bit_count()==1];ref=float(torch.linalg.eigvalsh(denseH[ids][:,ids])[0]);assert abs(e-ref)<1e-9

def test_nonsinglet_and_dense_eri():
    from tope.quantum.perc.compression.spin_tree import orbital_site
    from tope.quantum.perc.compression.recursive_hamiltonian import RecursiveHamiltonian
    from tope.quantum.perc.compression.direct_integrals import pivoted_columns
    torch.manual_seed(9);n=3;h=torch.randn(n,n,dtype=D);h=(h+h.T)/2;L=torch.randn(3,n,n,dtype=D);L=(L+L.transpose(1,2))/2;g=torch.einsum('xpq,xrs->pqrs',L,L);s=IntegralColumns.dense(h,g,.3);k=GroupedWigner(LIB,allow_fallback=True)
    for target in [(2,2,0),(2,2,2),(3,1,1)]:
        m=ComplementarySU2([orbital_site()]*n,(0,(2,1)),target,2,native_kernel=k);H=RecursiveHamiltonian(pivoted_columns(s),target[0]);assert abs(m.expectation(s)-m.expectation(H))<1e-9
        e=m.sweep(s,3);assert abs(e-m.expectation(H))<1e-9

def test_adaptive_and_two_node():
    h=torch.tensor([[0.,-1.,.1],[-1.,.2,-.8],[.1,-.8,.3]],dtype=D);g=torch.zeros((3,)*4,dtype=D)
    for i in range(3):g[i,i,i,i]=2.
    s=IntegralColumns.dense(h,g,.1);ker=GroupedWigner(LIB,allow_fallback=True)
    r=adaptive_complementary_dmrg(s,[[0.],[1.],[2.]],target=(2,0,0),native_kernel=ker,cap=2,compression_caps=(1,),candidate_trees=[((0,1),2)],rotation_budget=1,two_node_budget=1,sweeps=3,energy_tol=1e-8)
    H=dense_audit(complementary_cut(s,1,ker));ids=[i for i in range(64) if i.bit_count()==2 and (i&0b101010).bit_count()==1];assert abs(r.energy-float(torch.linalg.eigvalsh(H[ids][:,ids])[0]))<1e-9
    assert any(v['stage']=='two_node' for v in r.records)

def test_pair_projection():
    from tope.quantum.perc.compression.seniority_zero import paired_matrix
    h=torch.tensor([[0.,-.4],[-.4,.1]],dtype=D);L=torch.tensor([[1.,.3],[.3,.8]],dtype=D);g=torch.einsum('pq,rs->pqrs',L,L);s=IntegralColumns.dense(h,g,.2);k=GroupedWigner(LIB,allow_fallback=True)
    H=dense_audit(complementary_cut(s,1,k));ids=[12,3];np.testing.assert_allclose(paired_matrix(s,2).toarray(),H[ids][:,ids].numpy(),atol=1e-12)
