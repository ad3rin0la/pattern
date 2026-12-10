"""Reference tests for native PERC quantum extensions."""
import pytest
import torch
from tope.quantum.perc import (lda_xc,molecular_rks,molecular_rhf,rhf_analytic_forces,
    finite_difference_forces,molecular_integrals,molecular_terms,ao_to_mo,sector_dmrg,
    reduced_density_matrices,polarizable_rhf,DiabaticCCANN,pair_candidates)
from tope.quantum.perc.mps_solver import expectation

DT=torch.float64
R=torch.tensor([[0.,0.,0.],[0.,0.,1.4]],dtype=DT)


def test_lda_functional_derivative():
    rho=torch.tensor([.01,.1,.7,1.3],dtype=DT,requires_grad=True)
    for corr in (False,True):
        e,v=lda_xc(rho,corr)
        derivative=torch.autograd.grad(e.sum(),rho)[0]
        torch.testing.assert_close(v,derivative)


def test_native_lda_h2():
    a=molecular_rks([1,1],R,spacing=.4,padding=6.)
    b=molecular_rks([1,1],R,spacing=.25,padding=7.)
    assert -1.2<b.energy.item()<-1.0
    assert abs(a.energy-b.energy)<.015


def test_analytic_h2_gradient_and_mm_reaction_force():
    mm=torch.tensor([[2.,.3,.1]],dtype=DT)
    kw=dict(mm_positions=mm,mm_charges=[.2])
    res,f,fm=rhf_analytic_forces([1,1],R,**kw)
    numeric=finite_difference_forces([1,1],R,step=1e-4,**kw)
    torch.testing.assert_close(f,numeric,atol=3e-6,rtol=1e-4)
    torch.testing.assert_close(f.sum(0)+fm.sum(0),torch.zeros(3,dtype=DT),atol=1e-8,rtol=0)
    d=torch.tensor([[1e-4,0.,0.]],dtype=DT)
    ep=molecular_rhf([1,1],R,mm_positions=mm+d,mm_charges=[.2]).energy
    em=molecular_rhf([1,1],R,mm_positions=mm-d,mm_charges=[.2]).energy
    torch.testing.assert_close(fm[0,0],-(ep-em)/2e-4,atol=3e-6,rtol=1e-4)


def test_sector_h2_fci_and_rdms():
    ints=molecular_integrals([1,1],R)
    hf=molecular_rhf([1,1],R)
    h,g=ao_to_mo(ints.core,ints.eri,hf.orbitals)
    terms=molecular_terms(h,g)
    e,psi,_=sector_dmrg(terms,[1,1,0,0],bond_dim=8)
    assert e.item()+ints.constant.item()==pytest.approx(-1.1372759,abs=3e-5)
    torch.testing.assert_close(e,expectation(psi,terms).real)
    one,two=reduced_density_matrices(psi)
    assert one.trace().item()==pytest.approx(2.)
    assert one.diag()[::2].sum().item()==pytest.approx(1.)
    assert one.diag()[1::2].sum().item()==pytest.approx(1.)
    torch.testing.assert_close(torch.einsum("pqrq->pr",two),one,atol=1e-9,rtol=1e-8)
    torch.testing.assert_close(two,-two.transpose(0,1))


def test_polarizable_embedding_variational_energy():
    sites=torch.tensor([[3.,0.,0.]],dtype=DT)
    baseline=molecular_rhf([1,1],R)
    e,_,mu,r=polarizable_rhf([1,1],R,sites,[.5])
    assert e<=baseline.energy
    assert r<1e-8 and torch.isfinite(mu).all()
    with pytest.raises(ValueError,match="polarization catastrophe"):
        polarizable_rhf([1,1],R,[[3.,0.,0.],[3.1,0.,0.]],[100.,100.])


def test_diabatic_adiabatic_forces():
    torch.manual_seed(5)
    model=DiabaticCCANN(2,width=8).double()
    z=torch.tensor([1,1]);cells=pair_candidates(2)
    e,H,v,f=model.energy_forces(z,R,cells)
    torch.testing.assert_close(H,H.T)
    d=torch.zeros_like(R);d[1,2]=1e-5
    ep=torch.linalg.eigvalsh(model(z,R+d,cells))[0]
    em=torch.linalg.eigvalsh(model(z,R-d,cells))[0]
    torch.testing.assert_close(f[1,2],-(ep-em)/2e-5,atol=1e-7,rtol=1e-5)
