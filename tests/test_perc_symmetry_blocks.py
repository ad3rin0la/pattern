"""Native symmetry-block integration tests, CPU reference and independent oracle."""
import unittest
import numpy as np
try:
    from tope.quantum.perc.correlation_field import (ChargeMPO,ChargeMPS,
        solve_correlation_field,_apply,mpo_expectation)
    from tope.quantum.perc.symmetry_blocks import (CompiledMPO,SweepCache,
        fusion_recoupling,recouple_reduced,sector_svd)
    from tope.quantum.perc.block_response import (solve_block_response,
        density_sources,transfer_sources,ResponseMemory)
    from tope.quantum.perc.density_fitted_blocks import density_fitted_charge_mpo,one_body_automaton
except ModuleNotFoundError as exc:
    if exc.name!="tope":raise
    from correlation_field import ChargeMPO,ChargeMPS,solve_correlation_field,_apply,mpo_expectation
    from symmetry_blocks import CompiledMPO,SweepCache,fusion_recoupling,recouple_reduced,sector_svd
    from block_response import solve_block_response,density_sources,transfer_sources,ResponseMemory
    from density_fitted_blocks import density_fitted_charge_mpo,one_body_automaton
try:
    from tests.test_perc_correlation_field import (
        sector_matrix, hubbard_terms, hydrogen_integrals, integral_terms)
except ModuleNotFoundError as exc:
    if exc.name not in {"tests", "tests.test_perc_correlation_field"}:
        raise
    from test_perc_correlation_field import (
        sector_matrix, hubbard_terms, hydrogen_integrals, integral_terms)


def dense_local_mpo(m):
    # Tiny independent oracle only.
    a=m.cores[0][0]
    for w in m.cores[1:]:
        a=np.tensordot(a,w,axes=(0,0));a=np.moveaxis(a,-3,0)
    a=a[0]
    n=m.n
    return a.transpose(tuple(range(0,2*n,2))+tuple(range(1,2*n,2))).reshape(4**n,4**n)


def test_mpo_apply_and_cache():
    h=ChargeMPO.hubbard(4,hopping=[1.,.7+.2j,.8])
    state=solve_correlation_field(h,[1,2]*2,max_rank=16,sweeps=2).state
    compiler=CompiledMPO(h)
    tensors,charges=compiler.apply(state,1_000_000)
    ChargeMPS(tensors,charges).validate()
    for x,w,y in zip(state.tensors,h.cores,tensors):
        expected=np.einsum("wxpq,bqj->wbpxj",w,x).reshape(y.shape)
        assert np.allclose(y,expected)
    c=SweepCache(h,state);c.prefix(3);c.suffix(2);before=c.builds
    c.prefix(3);c.suffix(2);assert c.builds==before
    changed=state.copy();changed.tensors[1]*=1.2
    c.update_pair(1,changed)
    expected=SweepCache(h,changed)
    for k,v in c.prefix(4).items():assert np.allclose(v,expected.prefix(4)[k])
    for k,v in c.suffix(0).items():assert np.allclose(v,expected.suffix(0)[k])


def test_reduced_f_move():
    from sympy import Rational
    from sympy.physics.wigner import clebsch_gordan
    r=lambda n:Rational(n,2)
    def cg(a,b,c,m,n,k):
        return float(clebsch_gordan(r(a),r(b),r(c),r(m),r(n),r(k)))
    for j1,j2,j3,J in [(1,1,1,1),(2,1,3,2),(2,2,2,2)]:
        aa,bb,F=fusion_recoupling(j1,j2,j3,J)
        direct=np.zeros_like(F)
        for i,b in enumerate(bb):
            for j,a in enumerate(aa):
                for m in range(-j1,j1+1,2):
                    for n in range(-j2,j2+1,2):
                        k=J-m-n
                        if abs(k)>j3 or (k+j3)%2:continue
                        direct[i,j]+=cg(j1,j2,a,m,n,m+n)*cg(a,j3,J,m+n,k,J)*cg(j2,j3,b,n,k,n+k)*cg(j1,b,J,m,n+k,J)
        assert np.allclose(F,direct,atol=1e-13)
        assert np.allclose(F.T@F,np.eye(len(aa)))
        out=recouple_reduced({a:np.array([i+1.]) for i,a in enumerate(aa)},j1,j2,j3,J)
        assert np.allclose(np.stack(list(out.values())).ravel(),F@np.arange(1,len(aa)+1))


def test_charge_svd():
    q=np.array([[0,0],[1,0],[0,0],[1,0]])
    a=np.array([[2.,0,1,0],[0,3,0,2],[4,0,5,0],[0,2,0,1]])
    rebuilt=np.zeros_like(a)
    for s,charge,i,j,u,v in sector_svd(a,q,q):
        rebuilt[np.ix_(i,j)]+=s*np.outer(u,v)
    assert np.allclose(a,rebuilt)


def test_df_hydrogen():
    h,eri,c=hydrogen_integrals()
    d,U=np.linalg.eigh(eri.reshape(4,4))
    L=(np.sqrt(d[d>1e-12])[:,None]*U[:,d>1e-12].T).reshape(-1,2,2)
    op=density_fitted_charge_mpo(h,L,constant=c,max_rank=16)
    H,_=sector_matrix(2,1,1,list(integral_terms(h,eri,c)))
    exact=np.linalg.eigvalsh(H)[0]
    result=solve_correlation_field(op,[1,2],max_rank=4,sweeps=3,ground_lower_bound=exact)
    assert result.certificate.ground_certified
    assert abs(result.certificate.energy-exact)<1e-10
    assert op.operator_error_bound<1e-9
    h3=np.array([[.5,-.4,.2],[-.4,.2,.6],[.2,.6,-.1]])
    auto=one_body_automaton(h3)
    terms=[(h3[i,j],((i,s,True),(j,s,False))) for i in range(3) for j in range(3) for s in range(2)]
    assert np.allclose(dense_local_mpo(auto),dense_local_mpo(ChargeMPO.fermionic(3,terms)))


def test_adaptive_response():
    n=4;h=ChargeMPO.hubbard(n)
    H,states=sector_matrix(n,2,2,list(hubbard_terms(n,[1.]*3,4.)))
    e,V=np.linalg.eigh(H)
    ground=solve_correlation_field(h,[1,2]*2,max_rank=16,sweeps=3,ground_lower_bound=e[0]).state
    sources=density_sources(n)+transfer_sources(n,[(0,1),(2,3)])
    obs=[]
    for o in sources:
        M=dense_local_mpo(o)
        ids=[sum(((st>>(2*i))&3)*4**(n-i-1) for i in range(n)) for st in states]
        obs.append(M[np.ix_(ids,ids)])
    B=np.column_stack([v@V[:,0] for v in obs]);W=V[:,1:].conj().T@B
    exact=2*(W.conj().T@(W/(e[1:]-e[0])[:,None])).real
    gap=(e[1]-e[0])*.999
    r=solve_block_response(h,ground,sources,max_rank=16,max_basis=28,
                           gap_lower_bound=gap,max_elements=15_000_000)
    assert r.converged and len(r.history)>1
    err=np.linalg.norm(r.susceptibility-exact,2)
    assert err<1e-8 and err<=r.susceptibility_error_bound+1e-10
    mem=ResponseMemory();mem.retain("fixed frame",ground,r)
    assert mem.retrieve("other",ground)==[]
    # Memory is a warm start, not an acceptance certificate.
    warm=solve_block_response(h,ground,sources,max_rank=16,max_basis=28,
               warm_generators=mem.retrieve("fixed frame",ground),max_elements=15_000_000)
    assert warm.converged and len(warm.history)==1
    print("response:",r.history,"residual",max(r.residuals),"oracle error",err,
          "conditional bound",r.susceptibility_error_bound)


if __name__=="__main__":
    suite=unittest.TestSuite(unittest.FunctionTestCase(fn) for name,fn in
                            list(globals().items()) if name.startswith("test_"))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
