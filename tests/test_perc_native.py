"""Native CPU parity tests, with independent primitive and finite-difference checks."""
import os
import math
import numpy as np
import pytest
import torch
from tope.quantum.perc import (Shell, molecular_integrals, molecular_rhf,
                              molecular_rks, rhf_analytic_forces, finite_difference_forces)
from tope.quantum.perc.integrals import boys
from tope.quantum.perc.native.gaussian import build, library
from tope.quantum.perc.compression import fit_thc,select_thc_points,pivoted_cholesky
from tope.quantum.perc.dft import ao_values

DT=torch.float64
R=torch.tensor([[0.,0.,0.],[.2,.1,1.4]],dtype=DT)

@pytest.fixture(scope="session")
def native(tmp_path_factory):
    path=tmp_path_factory.mktemp("perc-native")/"gaussian.so"
    return build(output=path,openmp=os.environ.get("PERC_TEST_OPENMP")=="1")


def test_boys_parity(native):
    lib=library(native)
    for n in range(19):
        for t in (0.,1e-9,.2,1.,8.,39.9,40.,100.,1000.):
            assert lib.perc_boys(n,t)==pytest.approx(boys(n,t),rel=2e-12,abs=1e-30)


@pytest.mark.parametrize("custom",[False,True])
def test_integrals_parity(native,custom):
    kw={"shells":[Shell(0,0,(.8,.2),(.3,.7)),Shell(1,1,(.5,),(1.,)),
                  Shell(0,2,(.7,),(1.,))]} if custom else {}
    kw.update(mm_positions=[[2.,1.,.3]],mm_charges=[.2])
    a=molecular_integrals([1,1],R,**kw)
    b=molecular_integrals([1,1],R,backend="cpp",native_library=native,**kw)
    for name in ("overlap","kinetic","attraction","eri","constant"):
        torch.testing.assert_close(getattr(a,name),getattr(b,name),atol=2e-10,rtol=2e-10)


def test_cpp_rhf_forces_and_mm(native):
    opts=dict(mm_positions=[[2.,1.,.3]],mm_charges=[.2])
    a,f,m=rhf_analytic_forces([1,1],R,**opts)
    b,g,n=rhf_analytic_forces([1,1],R,backend="cpp",native_library=native,**opts)
    torch.testing.assert_close(a.energy,b.energy,atol=1e-10,rtol=1e-10)
    torch.testing.assert_close(f,g,atol=1e-9,rtol=1e-8)
    torch.testing.assert_close(m,n,atol=1e-9,rtol=1e-8)
    fd=finite_difference_forces([1,1],R,backend="cpp",native_library=native,step=1e-4,**opts)
    torch.testing.assert_close(g,fd,atol=3e-6,rtol=1e-4)
    torch.testing.assert_close(g.sum(0)+n.sum(0),torch.zeros(3,dtype=DT),atol=1e-9,rtol=0)


def test_cpp_cholesky_rhf_rks(native):
    kw=dict(backend="cpp",native_library=native,eri_format="cholesky",cholesky_tolerance=1e-11)
    ints=molecular_integrals([1,1],R,**kw)
    dense=molecular_integrals([1,1],R)
    torch.testing.assert_close(ints.eri.dense(),dense.eri,atol=1e-10,rtol=1e-9)
    assert ints.eri.residual<=1e-11
    torch.testing.assert_close(molecular_rhf([1,1],R,**kw).energy,molecular_rhf([1,1],R).energy)
    a=molecular_rks([1,1],R,spacing=.5,padding=5.,**kw)
    b=molecular_rks([1,1],R,spacing=.5,padding=5.)
    torch.testing.assert_close(a.energy,b.energy,atol=1e-8,rtol=1e-8)


def test_batched_pivots_and_thc(native):
    g=torch.tensor([[2.,.1,.4],[.1,1.,.2],[.4,.2,1.]],dtype=DT)
    a=pivoted_cholesky(2,lambda i,j:g[i,j].item())
    b=pivoted_cholesky(2,diagonal=lambda:g.diag(),column=lambda j:g[:,j])
    torch.testing.assert_close(a.packed,b.packed)
    ints=molecular_integrals([1,1],R,backend="cpp",native_library=native,eri_format="cholesky")
    pts=torch.tensor([[0.,0.,0.],[0.,0.,.7],[0.,0.,1.4],[1.,0.,0.]],dtype=DT)
    X,ids=select_thc_points(ao_values(ints.aos,R,pts),3)
    assert len(ids)==3
    p=fit_thc(ints.eri,X,solver="pinv")
    q=fit_thc(ints.eri,X,solver="lstsq",tolerance=1e-8)
    torch.testing.assert_close(p.Z,q.Z,atol=1e-8,rtol=1e-8)
    torch.testing.assert_close(q.dense(),ints.eri.dense(),atol=1e-8,rtol=1e-8)
