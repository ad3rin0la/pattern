import math
import pytest
import torch
from tope.quantum.perc.integrals import (
    Shell, BOHR_PER_ANGSTROM, boys, molecular_integrals, molecular_rhf,
    finite_difference_forces, shells_from_bse
)


def test_boys_zero():
    for n in range(8):
        assert boys(n,0)==pytest.approx(1/(2*n+1))


def test_normalized_primitive_s():
    a=.7
    s=molecular_integrals([2],[[0.,0.,0.]],shells=[Shell(0,0,(a,),(1.,))])
    assert s.overlap.item()==pytest.approx(1.)
    assert s.kinetic.item()==pytest.approx(1.5*a)
    assert s.attraction.item()==pytest.approx(-4*math.sqrt(2*a/math.pi))
    assert s.eri.item()==pytest.approx(2*math.sqrt(a/math.pi))


def test_cartesian_p_and_d_normalization():
    s=molecular_integrals([2],[[0.,0.,0.]],shells=[Shell(0,1,(.8,),(1.,)),Shell(0,2,(.5,),(1.,))])
    assert len(s.aos)==9
    torch.testing.assert_close(s.overlap.diag(),torch.ones(9,dtype=torch.double))
    torch.testing.assert_close(s.overlap[:3,3:],torch.zeros((3,6),dtype=torch.double))
    torch.testing.assert_close(s.eri,s.eri.transpose(0,1))
    torch.testing.assert_close(s.eri,s.eri.permute(2,3,0,1))


def test_h2_sto3g():
    r=[[0.,0.,0.],[0.,0.,.74*BOHR_PER_ANGSTROM]]
    s=molecular_integrals([1,1],r)
    assert s.constant.item()==pytest.approx(1/r[1][2])
    e=molecular_rhf([1,1],r)
    assert e.energy.item()==pytest.approx(-1.1167593,abs=2e-6)
    assert torch.trace(e.density@s.overlap).item()==pytest.approx(2.)
    f=finite_difference_forces([1,1],r)
    torch.testing.assert_close(f.sum(0),torch.zeros(3,dtype=torch.double),atol=1e-8,rtol=0)


def test_point_charge_sign_and_translation():
    r=torch.tensor([[0.,0.,0.],[0.,0.,1.4]],dtype=torch.double)
    m=torch.tensor([[3.,0.,0.]],dtype=torch.double)
    a=molecular_integrals([1,1],r)
    b=molecular_integrals([1,1],r,mm_positions=m,mm_charges=[.2])
    c=molecular_integrals([1,1],r+4,mm_positions=m+4,mm_charges=[.2])
    assert (b.attraction-a.attraction).diag().max()<0
    assert b.constant>a.constant
    torch.testing.assert_close(b.core,c.core)
    torch.testing.assert_close(b.constant,c.constant)


def test_water_and_basis_loader():
    # Standard water geometry, approximate published STO-3G RHF energy.
    r=[[0.,0.,0.],[0.,1.43233673,1.10715266],[0.,-1.43233673,1.10715266]]
    e=molecular_rhf([8,1,1],r)
    assert e.energy.item()==pytest.approx(-74.96,abs=.03)
    data={"elements":{"1":{"electron_shells":[{"angular_momentum":[0],
           "exponents":["1.0"],"coefficients":[["1.0"]]}]}}}
    assert shells_from_bse(data,[1])==(Shell(0,0,(1.,),(1.,)),)
