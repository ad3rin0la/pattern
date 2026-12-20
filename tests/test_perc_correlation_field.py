"""Independent small-sector oracles and manufactured-rank tests."""
import itertools
import math
import unittest
import numpy as np
from scipy.linalg import expm

try:
    from tope.quantum.perc.correlation_field import (
        ChargeMPO, ChargeMPS, solve_correlation_field, certify, current_field,
        one_rdm, expectation, CorrelationMemory, hubbard_step, hubbard_trajectory,
        round_charge_mpo, molecular_operator, mpo_expectation)
except ModuleNotFoundError as exc:
    if exc.name != "tope":raise
    from correlation_field import (
        ChargeMPO, ChargeMPS, solve_correlation_field, certify, current_field,
        one_rdm, expectation, CorrelationMemory, hubbard_step, hubbard_trajectory,
        round_charge_mpo, molecular_operator, mpo_expectation)


def sector_matrix(n,nu,nd,terms):
    """Independent determinant oracle for small tests only."""
    states=[sum(1<<(2*i) for i in u)+sum(1<<(2*i+1) for i in d)
            for u in itertools.combinations(range(n),nu)
            for d in itertools.combinations(range(n),nd)]
    lookup={s:i for i,s in enumerate(states)}
    H=np.zeros((len(states),)*2,complex)
    for j,s0 in enumerate(states):
        for c,factors in terms:
            s=s0;v=c
            for i,spin,create in reversed(factors):
                p=2*i+spin;occ=(s>>p)&1
                if bool(occ)==bool(create):
                    v=0;break
                v*=(-1)**((s&((1<<p)-1)).bit_count())
                s^=1<<p
            if v:H[lookup[s],j]+=v
    return H,states


def hubbard_terms(n,t,u):
    for i in range(n):yield u,((i,0,True),(i,0,False),(i,1,True),(i,1,False))
    for i,hop in enumerate(t):
        for s in range(2):
            yield -hop,((i,s,True),(i+1,s,False))
            yield -np.conj(hop),((i+1,s,True),(i,s,False))


def hydrogen_integrals(distance=1.4):
    """Independent normalized contracted 1s Gaussian H2/STO-3G, atomic units.

    Uses the H basis data already present in Pattern integrals.py.
    """
    alpha=np.array([3.42525091,.62391373,.16885540])
    weights=np.array([.15432897,.53532814,.44463454])*(2*alpha/np.pi)**.75
    centers=np.array([0.,distance])
    def primitive(a,b,A,B):
        p=a+b;mu=a*b/p;P=(a*A+b*B)/p;K=np.exp(-mu*(A-B)**2)
        return p,mu,P,K
    def boys0(t):
        return 1. if t<1e-14 else .5*np.sqrt(np.pi/t)*math.erf(np.sqrt(t))
    norm=sum(weights[i]*weights[j]*(np.pi/(a+b))**1.5 for i,a in enumerate(alpha) for j,b in enumerate(alpha))
    weights/=np.sqrt(norm)
    S=np.zeros((2,2));h=np.zeros((2,2));eri=np.zeros((2,2,2,2))
    for i,j in itertools.product(range(2),repeat=2):
        for a,b,wa,wb in ((a,b,weights[k],weights[l]) for k,a in enumerate(alpha) for l,b in enumerate(alpha)):
            p,mu,P,K=primitive(a,b,centers[i],centers[j])
            overlap=(np.pi/p)**1.5*K;S[i,j]+=wa*wb*overlap
            kin=mu*(3-2*mu*(centers[i]-centers[j])**2)*overlap
            attr=-2*np.pi/p*K*sum(boys0(p*(P-C)**2) for C in centers)
            h[i,j]+=wa*wb*(kin+attr)
            for r,s in itertools.product(range(2),repeat=2):
                for k,c in enumerate(alpha):
                    for l,d in enumerate(alpha):
                        q,_,R,K2=primitive(c,d,centers[r],centers[s])
                        eri[i,j,r,s]+=wa*wb*weights[k]*weights[l]*2*np.pi**2.5/(p*q*np.sqrt(p+q))*K*K2*boys0(p*q/(p+q)*(P-R)**2)
    values,vectors=np.linalg.eigh(S);X=(vectors/np.sqrt(values))@vectors.T
    return X.T@h@X,np.einsum("pa,qb,rc,sd,pqrs->abcd",X,X,X,X,eri,optimize=True),1/distance


def integral_terms(h,eri,constant):
    n=len(h);yield constant,()
    for p,q in itertools.product(range(n),repeat=2):
        for a in range(2):yield h[p,q],((p,a,True),(q,a,False))
    for p,q,r,s in itertools.product(range(n),repeat=4):
        for a,b in itertools.product(range(2),repeat=2):
            yield .5*eri[p,q,r,s],((p,a,True),(r,b,True),(s,b,False),(q,a,False))


def test_molecular_h2():
    h,v,c=hydrogen_integrals()
    H,_=sector_matrix(2,1,1,list(integral_terms(h,v,c)))
    exact=np.linalg.eigvalsh(H)[0]
    op=round_charge_mpo(molecular_operator(h,v,constant=c),16,1e-12)
    r=solve_correlation_field(op,[1,2],ground_lower_bound=exact,max_rank=4,sweeps=2)
    assert r.certificate.ground_certified and r.certificate.eigenpair_converged
    assert abs(r.certificate.energy-exact)<1e-9
    assert -1.14<exact<-1.13
    gamma=one_rdm(r.state)
    assert np.allclose(gamma,gamma.conj().T)
    assert abs(np.trace(gamma)-2)<1e-12
    assert np.min(np.linalg.eigvalsh(gamma))>=-1e-12 and np.max(np.linalg.eigvalsh(gamma))<=1+1e-12
    # Selected 2-RDM entry is a genuine pair occupancy.
    pair=expectation(r.state,[(0,0,True),(0,1,True),(0,1,False),(0,0,False)])
    assert 0<=pair.real<=1


def test_complex_hubbard():
    t=[.5+.3j,.8,1.]
    H,_=sector_matrix(4,2,2,list(hubbard_terms(4,t,4.)))
    exact=np.linalg.eigvalsh(H)[0]
    r=solve_correlation_field(ChargeMPO.hubbard(4,t),[1,2,1,2],
                              max_rank=16,sweeps=3,tolerance=1e-8,ground_lower_bound=exact)
    assert r.certificate.ground_certified and r.certificate.eigenpair_converged
    assert abs(r.certificate.energy-exact)<1e-9


def test_stationary_excited_not_ground():
    h=ChargeMPO.hubbard(2,hopping=0.,interaction=4.)
    c=certify(h,ChargeMPS.product([3,0]),tolerance=1e-8,ground_lower_bound=0.)
    assert c.eigenpair_converged and not c.ground_certified and c.ground_error_bound==4.


def test_rank_scaling():
    n=16;t=[float(i%2==0) for i in range(n-1)]
    exact=n/4*(4-np.sqrt(32))
    r=solve_correlation_field(ChargeMPO.hubbard(n,t),[1,2]*(n//2),
                              max_rank=8,sweeps=2,ground_lower_bound=exact)
    assert r.certificate.ground_certified and r.certificate.state_rank==4


def test_memory_and_frame():
    h=ChargeMPO.hubbard(2);m=CorrelationMemory()
    r=solve_correlation_field(h,[1,2],max_rank=4,sweeps=2,memory=m,frame="localized A")
    assert r.certificate.eigenpair_converged
    assert m.retrieve("other frame",2,(1,1)) is None
    h2=ChargeMPO.hubbard(2,hopping=.9)
    a=solve_correlation_field(h2,[1,2],memory=m,frame="localized A",max_rank=4,sweeps=2)
    assert a.certificate.eigenpair_converged
    assert a.history[0]["rank_budget"]==4


def test_current_and_spacetime():
    s=ChargeMPS.product([1,2,1,2])
    r=hubbard_step(s,.1,max_rank=16)
    assert r["accepted"]
    field=current_field(ChargeMPO.hubbard(4),r["state"])
    assert field["continuity_residual"]<1e-12 and field["global_charge_defect"]<1e-12
    assert np.max(np.abs(field["flux"]))>.01
    bad=hubbard_step(s,.1,max_rank=1)
    assert not bad["accepted"] and bad["continuity_residual"]>1e-4
    traj=hubbard_trajectory(s,.05,5,initial_rank=1,max_rank=16)
    assert traj["stokes_residual"]<1e-9 and traj["rejected_trials"]>0
    assert traj["state"].sector==(2,2)


def test_operator_rounding():
    # Independently materialize only tiny 2-site operator for this test.
    h=ChargeMPO.hubbard(2,hopping=.7+.2j)
    a=round_charge_mpo(h,2,1e-12)
    b=round_charge_mpo(h,6,1e-12)
    def dense(m):
        return np.einsum("xpq,xrs->prqs",m.cores[0][0],m.cores[1][:,0]).reshape(16,16)
    assert np.linalg.norm(dense(h)-dense(a))<=a.operator_error_bound+1e-10
    assert np.linalg.norm(dense(h)-dense(b))<=b.operator_error_bound+1e-10
    assert np.allclose(dense(a),dense(a).conj().T)
    cert=certify(a,ChargeMPS.product([1,2],complex),tolerance=1e-8)
    assert cert.residual>=a.operator_error_bound and not cert.eigenpair_converged


def test_integral_stream_cap():
    with np.testing.assert_raises(ValueError):
        ChargeMPO.fermionic(4,hubbard_terms(4,[1.,1.,1.],4.),max_elements=16)
    with np.testing.assert_raises(ValueError):
        ChargeMPO.fermionic(2,[(1.,((0,0,True),))])

def test_adaptive_operator_and_state():
    try:
        from tope.quantum.perc.correlation_field import solve_adaptive_tensor_field
    except ModuleNotFoundError as exc:
        if exc.name!="tope":raise
        from correlation_field import solve_adaptive_tensor_field
    h,v,c=hydrogen_integrals()
    original=molecular_operator(h,v,constant=c)
    H,_=sector_matrix(2,1,1,list(integral_terms(h,v,c)))
    exact=np.linalg.eigvalsh(H)[0]
    ans,rows=solve_adaptive_tensor_field(original,[1,2],operator_ranks=(1,2,4,8,16),
                         max_rank=4,sweeps=2,ground_lower_bound=exact)
    assert ans.certificate.ground_certified and ans.certificate.eigenpair_converged
    assert any(not r["accepted"] for r in rows)
    assert ans.certificate.operator_rank<=original.rank


def test_streaming_molecular_operator():
    h,v,c=hydrogen_integrals()
    a=molecular_operator(h,v,constant=c,streaming_rank=16,batch_terms=8)
    H,_=sector_matrix(2,1,1,list(integral_terms(h,v,c)))
    lower=np.linalg.eigvalsh(H)[0]
    r=solve_correlation_field(a,[1,2],max_rank=4,sweeps=2,ground_lower_bound=lower)
    assert r.certificate.ground_certified and r.certificate.eigenpair_converged
    assert a.operator_error_bound<1e-9


def test_unitary_and_time_accuracy():
    # Dense oracle only in this tiny test; production never forms this vector.
    n=4;H,states=sector_matrix(n,2,2,list(hubbard_terms(n,[1.]*3,4.)))
    seed=ChargeMPS.product([1,2,1,2])
    def vector(state):
        a=state.tensors[0]
        for b in state.tensors[1:]:a=np.tensordot(a,b,axes=(-1,0))
        a=a.reshape([4]*n)
        return np.array([a[tuple((s>>(2*i))&3 for i in range(n))] for s in states])
    x=vector(seed);errors=[]
    for dt in (.12,.06):
        step=hubbard_step(seed,dt,max_rank=16)
        assert step["accepted"]
        errors.append(np.linalg.norm(vector(step["state"])-expm(-1j*dt*H)@x))
    assert errors[0]/errors[1]>6
    dimer=ChargeMPS.product([1,2])
    op=ChargeMPO.hubbard(2)
    new=hubbard_step(dimer,.2,max_rank=4)["state"]
    assert abs(mpo_expectation(dimer,op)-mpo_expectation(new,op))<1e-12



if __name__=="__main__":
    suite=unittest.TestSuite(unittest.FunctionTestCase(fn) for name,fn in
                            list(globals().items()) if name.startswith("test_"))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
