"""Reference comparisons for PERC compressed operators; no external solvers."""
import math
import pytest
import torch
from tope.quantum.perc import molecular_integrals,molecular_rhf,molecular_rks,ao_to_mo,molecular_terms,sector_dmrg
from tope.quantum.perc.mps_solver import expectation,ProductTerm,fermion_string
from tope.quantum.perc.compression import (
    pivoted_cholesky,coulomb_exchange,fit_thc,MPO,nbody_mpo,factorized_molecular_mpo,
    rdm_element,observable,cumulant2,tt_from_sparse,HasseNetwork,Factor,
    contract_network,Candidate,allocate,MassHierarchy,schur_action,
    orbital_residual,warm_start_rhf,
)
D=torch.float64
R=torch.tensor([[0.,0.,0.],[0.,0.,1.4]],dtype=D)


def test_integral_direct_and_scf_dft():
    dense=molecular_integrals([1,1],R)
    compressed=molecular_integrals([1,1],R,eri_format="cholesky",cholesky_tolerance=1e-11)
    f=compressed.eri
    assert f.converged and f.residual<=1e-11
    torch.testing.assert_close(f.dense(),dense.eri,atol=1e-10,rtol=1e-9)
    p=torch.tensor([[1.,.3],[.3,.7]],dtype=D)
    for a,b in zip(coulomb_exchange(dense.eri,p),f.jk(p)):
        torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-9)
    a=molecular_rhf([1,1],R)
    b=molecular_rhf([1,1],R,eri_format="cholesky")
    torch.testing.assert_close(a.energy,b.energy,atol=1e-7,rtol=1e-7)
    a=molecular_rks([1,1],R,spacing=.5,padding=5.)
    b=molecular_rks([1,1],R,spacing=.5,padding=5.,eri_format="cholesky")
    torch.testing.assert_close(a.energy,b.energy,atol=1e-7,rtol=1e-7)


def test_pivot_rank_cap_and_thc():
    x=torch.tensor([[1.,0.,1.],[0.,1.,1.]],dtype=D)
    i,j=torch.tril_indices(2,2)
    b=x[i]*x[j];z=torch.tensor([[1.,.1,.2],[.1,1.,.1],[.2,.1,1.]],dtype=D)
    g=b@z@b.T
    with pytest.raises(RuntimeError):
        pivoted_cholesky(2,lambda i,j:float(g[i,j]),max_rank=1,tolerance=1e-10)
    f=pivoted_cholesky(2,lambda i,j:float(g[i,j]),tolerance=1e-12)
    thc=fit_thc(f,x,tolerance=1e-10)
    torch.testing.assert_close(thc.dense(),f.dense())
    p=torch.tensor([[1.,.2],[.2,.6]],dtype=D)
    for a,b in zip(f.jk(p),thc.jk(p)):
        torch.testing.assert_close(a,b)


def test_compressed_mpo_and_sector_dmrg():
    ints=molecular_integrals([1,1],R,eri_format="cholesky")
    hf=molecular_rhf([1,1],R)
    h,f=ao_to_mo(ints.core,ints.eri,hf.orbitals)
    terms=molecular_terms(h,f.dense())
    mpo,info=factorized_molecular_mpo(h,f,max_rank=32,tolerance=1e-12)
    e,psi,_=sector_dmrg(mpo,[1,1,0,0],bond_dim=8)
    ref,_,_=sector_dmrg(terms,[1,1,0,0],bond_dim=8)
    torch.testing.assert_close(e,ref,atol=1e-8,rtol=1e-8)
    torch.testing.assert_close(mpo.expectation(psi).real,expectation(psi,terms).real,atol=1e-8,rtol=1e-8)
    assert abs(sum(rdm_element(psi,(i,),(i,)) for i in (0,2))-1)<1e-8
    assert info["parameters"]>0


def test_arbitrary_order_fermionic_observable():
    psi=[]
    for occ in [1,0,1,1,0,1]:
        a=torch.zeros(1,2,1,dtype=D);a[0,occ,0]=1;psi.append(a)
    p=(0,2,3,5)
    val=rdm_element(psi,p,p)
    assert val.item()==pytest.approx(1.)
    m,error=nbody_mpo(6,[(2.,p,p)],max_rank=8)
    assert m.expectation(psi).item()==pytest.approx(2.)
    assert observable(psi,[(2.,p,p)]).item()==pytest.approx(2.)
    assert abs(cumulant2(psi,0,2,0,2))<1e-12


def test_tt_sparse_and_hasse():
    tt,error=tt_from_sparse((3,)*6,[((0,)*6,2.),((1,)*6,-3.)],max_rank=4)
    assert error<1e-10
    assert tt.entry((0,)*6).item()==pytest.approx(2.)
    assert tt.entry((1,)*6).item()==pytest.approx(-3.)
    assert tt.entry((0,1,0,1,0,1)).abs()<1e-10
    assert tt.contract([torch.ones(3,dtype=D)]*6).item()==pytest.approx(-1.)
    net=HasseNetwork([(0,),(1,),(0,1)])
    a=torch.tensor([1.,2.],dtype=D);b=torch.tensor([3.,4.],dtype=D)
    v,diag=net.contract([a,b,torch.eye(2,dtype=D)])
    torch.testing.assert_close(v,a@b)
    # The shared hyperedge index must survive until its final use.
    t,_=contract_network([Factor(a,("i",)),Factor(b,("i",)),Factor(b,("i",))])
    torch.testing.assert_close(t,(a*b*b).sum())


def test_gauge_and_warm_start():
    c=torch.eye(2,dtype=D);rot=torch.diag(torch.tensor([-1.,1.],dtype=D))
    a,r,s=orbital_residual(c,c@rot,c,[(0,),(1,)])
    torch.testing.assert_close(a,c);torch.testing.assert_close(r,torch.zeros_like(r))
    old=molecular_integrals([1,1],R)
    hf=molecular_rhf([1,1],R)
    newR=R+torch.tensor([[0.,0.,0.],[0.,0.,.02]],dtype=D)
    new=molecular_integrals([1,1],newR,eri_format="cholesky")
    out,s,used=warm_start_rhf(hf,old,R,new,newR)
    ref=molecular_rhf([1,1],newR)
    torch.testing.assert_close(out.energy,ref.energy,atol=1e-7,rtol=1e-7)


def test_adaptive_budget_and_hierarchical_motion():
    choices,report=allocate([Candidate((0,),2,1,1.,1.),Candidate((0,),3,2,3.,.05),
                             Candidate((1,),2,1,1.,.1)],.2)
    assert report["met_budget"] and choices[(0,)].order==3
    _,report=allocate([Candidate((0,),2,1,1.,1.)],.1)
    assert not report["met_budget"]
    h=MassHierarchy.from_partitions([1.,2.,3.],[[(0,1),(2,)],[(0,1)]])
    p=h.embedding(2)
    torch.testing.assert_close(p.T@p,torch.eye(1,dtype=D))
    r=torch.tensor([[1.,0.,0.],[1.,0.,0.],[1.,0.,0.]],dtype=D)
    q,u,residual,lost=h.project(r,torch.zeros_like(r),2)
    torch.testing.assert_close(h.lift(q,residual,2),r)
    def force(x):
        m=h.masses[:,None]
        return .5*(m*x.square()).sum(),-m*x
    E,_=force(r)
    for _ in range(100):
        q,u,e,err=h.step(q,u,residual,2,.005,force)
    assert abs(e-E)<1e-4
    assert err<1e-12
    a=torch.tensor([[4.]],dtype=D);b=torch.tensor([[1.]],dtype=D)
    torch.testing.assert_close(schur_action(a,b,a,b,torch.ones(1,dtype=D)),torch.tensor([3.75],dtype=D))
