import numpy as np
import pytest
import torch

from tope.quantum.perc.global_field import (
    CollectiveDensity, CompressionBudget, FactorizedField, GlobalCCANN,
    GlobalFieldEngine, OperatorMemory, THCDensity, spectral_grid,
)
from tope.quantum.perc.complex import ChainComplex, MatrixFreeHodge
from tope.quantum.perc.global_complex import GlobalComplex
from tope.quantum.perc.global_tensor_operators import HierarchicalOperator
from tope.quantum.perc.mlip import PERCCCANN, PERCEN, PERCMLIP
from tope.quantum.perc.electronic import rhf


def test_df_thc_rhf():
    g = torch.Generator().manual_seed(5)
    x = torch.randn(4, 3, generator=g, dtype=torch.double)
    b = torch.randn(3, 2, generator=g, dtype=torch.double)*.05
    df = CollectiveDensity.thc(x, b)
    thc = THCDensity(x, b)
    eri = torch.einsum("xpq,xrs->pqrs", df.factors, df.factors)
    p = torch.eye(4, dtype=x.dtype)
    j, k = df.jk(p)
    torch.testing.assert_close(j, torch.einsum("pqrs,rs->pq", eri, p))
    torch.testing.assert_close(k, torch.einsum("prqs,rs->pq", eri, p))
    for a, c in zip((j,k), thc.jk(p)):
        torch.testing.assert_close(a,c)
    h = torch.diag(torch.tensor([-4.,-2.,1.,3.], dtype=x.dtype))
    ref = rhf(h, eri, p, 2)
    for factors in (df, thc):
        torch.testing.assert_close(rhf(h,factors,p,2).energy,ref.energy)


def test_collective_fermion_actions_and_cumulants():
    # Two fermions in four spin orbitals; independently build tiny CAR matrices.
    n = 4
    a = torch.zeros(n, 2**n, 2**n, dtype=torch.double)
    for p in range(n):
        for s in range(2**n):
            if s & (1<<p):
                a[p,s^(1<<p),s] = (-1)**(bin(s & ((1<<p)-1)).count("1"))
    g = torch.Generator().manual_seed(23)
    l = torch.randn(2,n,n,generator=g,dtype=a.dtype)
    l = (l+l.mT)/2
    h = torch.eye(n,dtype=a.dtype)
    df = CollectiveDensity(l)
    def one(m, psi):
        return sum((m[p,q]*(a[p].T@a[q]@psi) for p in range(n) for q in range(n)))
    psi = torch.zeros(2**n,dtype=a.dtype)
    psi[3],psi[12] = .6,.8
    expected = one(h,psi)
    for p,q,r,s in np.ndindex(n,n,n,n):
        expected += .5*(l[:,p,q]@l[:,r,s])*(a[p].T@a[r].T@a[s]@a[q]@psi)
    torch.testing.assert_close(df.hamiltonian_action(h,one,psi),expected)
    means,cov = GlobalFieldEngine.cumulants(df.actions(one),psi)
    assert torch.linalg.eigvalsh(cov).min() >= -1e-10
    energy = psi@one(df.normal_order_core(h),psi)+.5*(means.square()+cov.diagonal()).sum()
    torch.testing.assert_close(energy,psi@expected)


def test_hodge_and_spectral():
    chain = ChainComplex.simplicial({0:[(0,),(1,),(2,)],1:[(0,1),(0,2),(1,2)],2:[(0,1,2)]})
    metric = np.array([1.,2.,3.])
    h = MatrixFreeHodge(chain,1,{1:metric})
    s = np.array([1.,-2.,.5])
    x,err = GlobalFieldEngine.hodge(h,s,shift=.5)
    assert err < 1e-8
    np.testing.assert_allclose(h.apply(x)+.5*x,s,atol=1e-8)
    source = torch.arange(8.,dtype=torch.double)
    torch.testing.assert_close(spectral_grid(source,torch.ones_like(source)),source)


def test_multipole_and_factorized():
    r = torch.arange(32.,dtype=torch.double)[:,None]*torch.tensor([[1.,0.,0.]])
    q = torch.ones(len(r),dtype=r.dtype)
    op = HierarchicalOperator(GlobalComplex.from_geometry(r,leaf_size=4),r,opening=.2)
    got = GlobalFieldEngine.multipole(op,r,q)
    exact = op.apply(r,q,dense=True)
    assert (got-exact).norm()/exact.norm()<.01
    u = torch.stack((q,q*r[:,0]),1)
    f = FactorizedField(u,torch.tensor([1.,2.],dtype=r.dtype))
    torch.testing.assert_close(f.apply(q),(u@torch.diag(f.kernel)@u.T)@q)


def test_memory_closure_and_rank_cap():
    x = torch.tensor([[0.,1.],[1.,0.]],dtype=torch.double)
    z = torch.diag(torch.tensor([1.,-1.],dtype=x.dtype))
    bank = OperatorMemory(max_channels=3)
    report = bank.lie_closure("frame1",[x,z],5)
    assert len(bank.banks["frame1"])==3 and report[-1][1]<1e-9
    limited = OperatorMemory(max_channels=2)
    assert limited.lie_closure("frame2",[x,z],3)[-1][1]>1
    assert len(limited.banks["frame2"])==2
    k,r = CompressionBudget(1.,1.,1.,1,2).rank_bound(1e-6)
    assert r==(k+1)*(k+2)//2


def test_global_model_forces_and_switch():
    torch.manual_seed(11)
    z = torch.tensor([1,8,1])
    r = torch.tensor([[0.,0.,0.],[.9,0.,0.],[-.2,.8,0.]],dtype=torch.double)
    g = GlobalCCANN(width=8).double()
    m = PERCCCANN(width=8,global_field=g).double()
    engine = PERCMLIP(m)
    e,f = engine.evaluate(z,r)
    d = torch.zeros_like(r); d[1,0] = 1e-5
    fd = (engine.evaluate(z,r-d)[0]-engine.evaluate(z,r+d)[0])/2e-5
    torch.testing.assert_close(f[1,0],fd,atol=1e-8,rtol=1e-6)
    torch.testing.assert_close(f.sum(0),torch.zeros(3,dtype=r.dtype),atol=1e-12,rtol=0)
    perm = torch.tensor([2,0,1])
    torch.testing.assert_close(e,engine.evaluate(z[perm],r[perm]+3)[0])
    m.loss((z,r,e+1,f+.1)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in g.parameters())
    # A matched-form artificial reference isolates quintic switch differentiation.
    def ref(z,x):
        return 2*g.predict(z,x)[0],2*g.predict(z,x)[1]
    blend = PERCMLIP(m,reference=ref,score=lambda z,x: (x[1]-x[0]).norm()/2)
    e,f = blend.evaluate(z,r)
    fd = (blend.evaluate(z,r-d)[0]-blend.evaluate(z,r+d)[0])/2e-5
    torch.testing.assert_close(f[1,0],fd,atol=1e-8,rtol=1e-6)
    with pytest.raises(ValueError):
        PERCEN(global_engine=GlobalFieldEngine())


def test_native_fixed_chart_energies_and_forces(tmp_path):
    import shutil
    if shutil.which("c++") is None:
        pytest.skip("optional native C++ build unavailable")
    from tope.quantum.perc.native.gaussian import build
    from tope.quantum.perc.integrals import molecular_integrals, BOHR_PER_ANGSTROM
    library = build(output=tmp_path / "gaussian.so")
    z = torch.tensor([1,1])
    r = torch.tensor([[0.,0.,0.],[.74,0.,0.]],dtype=torch.double)
    ints = molecular_integrals(z.tolist(),r.numpy()*BOHR_PER_ANGSTROM,
                               eri_format="cholesky",backend="cpp",native_library=library)
    en = PERCEN(global_engine=GlobalFieldEngine(),fixed_pivots=ints.eri.pivots,
                native_library=library)
    e,f = en(z,r)
    de,df = PERCEN()(z,r)
    torch.testing.assert_close(e,de,atol=1e-6,rtol=1e-7)
    torch.testing.assert_close(f,df,atol=1e-6,rtol=1e-7)
    d = torch.zeros_like(r); d[1,0]=1e-5
    fd = (en(z,r-d)[0]-en(z,r+d)[0])/2e-5
    torch.testing.assert_close(f[1,0],fd,atol=1e-6,rtol=1e-6)
