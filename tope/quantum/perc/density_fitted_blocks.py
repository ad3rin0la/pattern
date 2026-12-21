"""Charge-conserving density-fitted MPO automata, no four-index ERI enumeration."""
import numpy as np
try:
    from .correlation_field import (ChargeMPO,ID,PARITY,ANN,NUMBER,
        add_charge_mpo,round_charge_mpo)
except ImportError:
    from correlation_field import (ChargeMPO,ID,PARITY,ANN,NUMBER,
        add_charge_mpo,round_charge_mpo)


def one_body_automaton(h,constant=0.,max_elements=5_000_000):
    """Exact O(K)-bond fermion automaton for a real symmetric spatial h.

    Each open channel records the originating orbital, spin and charge.
    All possible terminal orbitals share that channel.
    """
    h=np.asarray(h);n=len(h)
    if n<2 or h.shape!=(n,n) or not np.isrealobj(h) or not np.isfinite(h).all() or not np.allclose(h,h.T,rtol=0,atol=1e-14):
        raise ValueError("expected finite real symmetric h, >=2 orbitals")
    if not np.isfinite(constant):raise ValueError("invalid constant")
    start=("start",);finish=("finish",)
    labels=[[start]]+[[start,finish]+[(p,s,d) for p in range(i)
              for s in range(2) for d in (1,-1) if np.any(h[p,i:]!=0)]
              for i in range(1,n)]+[[finish]]
    def charge(k):
        if len(k)==1:return (0,0)
        _,s,d=k
        return (d,0) if s==0 else (0,d)
    q=tuple(np.array([charge(k) for k in row],int) for row in labels)
    if sum(16*len(l)*len(r) for l,r in zip(labels,labels[1:]))>max_elements:
        raise ValueError("automaton allocation cap exceeded")
    cores=[]
    for i,(ll,rr) in enumerate(zip(labels,labels[1:])):
        w=np.zeros((len(ll),len(rr),4,4),dtype=np.result_type(h,float))
        left={k:j for j,k in enumerate(ll)};right={k:j for j,k in enumerate(rr)}
        def put(a,b,o):
            if a in left and b in right:w[left[a],right[b]]+=o
        put(start,start,ID);put(finish,finish,ID)
        put(start,finish,h[i,i]*(NUMBER[0]+NUMBER[1])+(constant*ID if i==0 else 0))
        for s,c in enumerate(ANN):
            put(start,(i,s,1),c.T@PARITY)
            put(start,(i,s,-1),PARITY@c)
            for p in range(i):
                for d,op in ((1,c),(-1,c.T)):
                    put((p,s,d),(p,s,d),PARITY)
                    put((p,s,d),finish,h[p,i]*op)
        cores.append(w)
    return ChargeMPO(tuple(cores),q)


def square(op,max_elements=5_000_000):
    """Exact represented square of a Hermitian MPO; carry no input-error claim."""
    q=tuple((v[:,None,:]+v[None,:,:]).reshape(-1,2) for v in op.charges)
    if sum(16*len(l)*len(r) for l,r in zip(q,q[1:]))>max_elements:
        raise ValueError("squared MPO allocation cap exceeded")
    w=tuple(np.einsum("abpq,cdqr->acbdpr",x,x,optimize=True).reshape(
                    x.shape[0]**2,x.shape[1]**2,4,4) for x in op.cores)
    return ChargeMPO(w,q)


def density_fitted_charge_mpo(h,factors,*,constant=0.,max_rank=32,
                              tolerance=1e-10,max_elements=5_000_000):
    """Build hbar + 1/2 sum rho_Q^2 by factor automata and charge-block rounding.

    Returned operator_error_bound covers MPO truncation relative to the
    supplied real symmetric factors, not the upstream DF integral error.
    The cap limits dense local MPO compatibility storage, not just final rank.
    """
    h=np.asarray(h);L=np.asarray(factors)
    if L.ndim!=3 or L.shape[1:]!=h.shape or not np.isrealobj(L) or not np.isfinite(L).all() or not np.allclose(L,L.swapaxes(1,2),rtol=0,atol=1e-14):
        raise ValueError("invalid density-fitting factors")
    hbar=h-.5*np.einsum("Qpr,Qrq->pq",L,L)
    out=one_body_automaton(hbar,constant,max_elements)
    budget=tolerance/max(1,3*len(L))
    for l in L:
        exact=one_body_automaton(l,max_elements=max_elements)
        op=round_charge_mpo(exact,max_rank,budget) if exact.rank>max_rank else exact
        delta=op.operator_error_bound
        # ||rho|| <= 2 sum |eigenvalues(l)| on full Fock space.
        rho_bound=2*np.sum(np.abs(np.linalg.eigvalsh(l)))
        sq=square(op,max_elements)
        core=list(sq.cores);core[0]=core[0]*.5
        sq=ChargeMPO(tuple(core),sq.charges,float(.5*delta*(2*rho_bound+delta)))
        sq=round_charge_mpo(sq,max_rank,budget)
        out=round_charge_mpo(add_charge_mpo(out,sq,max_elements=max_elements),max_rank,budget)
    return out
