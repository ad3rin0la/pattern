"""Charge-resolved, matrix-free electronic tensor-field reference computer.

Spinful spatial sites use the Fock basis |0>, |up>, |down>, |up down>.
The physical coefficient channels are virtual Schmidt states and MPO bonds.
No full determinant vector or Hamiltonian is constructed by the solver.
NumPy/SciPy CPU reference backend.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh, ArpackError

try:
    from .symmetry_blocks import SweepCache, TwoSiteAction, sector_svd, matrix_element, CompiledMPO
except ImportError:  # standalone reference tests
    from symmetry_blocks import SweepCache, TwoSiteAction, sector_svd, matrix_element, CompiledMPO

Q = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=int)
ID = np.eye(4)
PARITY = np.diag([1., -1., -1., 1.])
UP = np.zeros((4, 4))
UP[0, 1] = UP[2, 3] = 1
DOWN = np.zeros((4, 4))
DOWN[0, 2] = 1
DOWN[1, 3] = -1
ANN = (UP, DOWN)
NUMBER = tuple(a.T @ a for a in ANN)


def _positive_int(value, name):
    if not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _finite(x):
    return np.isfinite(x).all()


def fermion_product(n, factors):
    """Jordan-Wigner product of ordered (spatial site, spin 0/1, create) factors."""
    ops = [ID.copy() for _ in range(n)]
    for site, spin, create in factors:
        if not 0 <= site < n or spin not in (0, 1):
            raise ValueError("invalid fermion index")
        for i in range(site):
            ops[i] = ops[i] @ PARITY
        ops[site] = ops[site] @ (ANN[spin].T if create else ANN[spin])
    return tuple(ops)


@dataclass(frozen=True)
class ChargeMPO:
    """Hermitian, number/spin-preserving MPO on an orbital path.

    Constructor validates charge selection. Directly supplied cores must be
    Hermitian as a global operator (the factories guarantee this). Charge
    selection alone does not imply Hermiticity.
    """
    cores: tuple
    charges: tuple
    operator_error_bound: float = 0.

    def __post_init__(self):
        if not np.isfinite(self.operator_error_bound) or self.operator_error_bound<0:
            raise ValueError("invalid operator error bound")
        if len(self.cores) < 2 or len(self.charges) != len(self.cores)+1:
            raise ValueError("invalid MPO length")
        for q in self.charges:
            if q.ndim != 2 or q.shape[1] != 2 or not np.issubdtype(q.dtype, np.integer):
                raise ValueError("virtual charges must be integer pairs")
        if self.charges[0].shape != (1, 2) or self.charges[-1].shape != (1, 2):
            raise ValueError("open MPO boundaries required")
        if np.any(self.charges[0]) or np.any(self.charges[-1]):
            raise ValueError("operator must conserve both charges")
        for i, w in enumerate(self.cores):
            if w.shape != (len(self.charges[i]), len(self.charges[i+1]), 4, 4) or not _finite(w):
                raise ValueError("invalid MPO tensor")
            a, b, p, q = np.nonzero(w)
            if np.any(Q[p]-Q[q] != self.charges[i+1][b]-self.charges[i][a]):
                raise ValueError("MPO breaks particle/spin conservation")

    @property
    def n(self):
        return len(self.cores)

    @property
    def rank(self):
        return max(len(q) for q in self.charges)

    @property
    def elements(self):
        return sum(w.size for w in self.cores)

    @staticmethod
    def hubbard(n, hopping=1., interaction=4., onsite=0.):
        """Open spinful Hubbard chain, including bond-dependent complex hopping.

        H = -sum_{i,s} (t_i c_i† c_{i+1} + conj(t_i) h.c.)
            + sum_i U_i n_up n_down + sum_i v_i (n_up+n_down).
        """
        if n < 2:
            raise ValueError("need at least two sites")
        t = np.broadcast_to(np.asarray(hopping), (n-1,))
        u = np.broadcast_to(np.asarray(interaction), (n,))
        v = np.broadcast_to(np.asarray(onsite), (n,))
        if not all(_finite(x) for x in (t, u, v)) or np.iscomplexobj(u) or np.iscomplexobj(v):
            raise ValueError("invalid Hubbard parameters")
        dtype = np.result_type(t, u, v, float)
        # Channels: start, create/annihilate up/down, finish.
        charge = np.array([[0,0],[1,0],[-1,0],[0,1],[0,-1],[0,0]])
        cores = []
        for i in range(n):
            w = np.zeros((6,6,4,4), dtype=dtype)
            w[0,0] = w[5,5] = ID
            w[0,5] = u[i]*NUMBER[0]@NUMBER[1]+v[i]*(NUMBER[0]+NUMBER[1])
            for s, c in enumerate(ANN):
                a = 1+2*s
                if i < n-1:
                    w[0,a] = -t[i]*(c.T@PARITY)
                    w[0,a+1] = -np.conj(t[i])*(PARITY@c)
                w[a,5] = c
                w[a+1,5] = c.T
            cores.append(w[:1] if i == 0 else w[:,5:] if i == n-1 else w)
        return ChargeMPO(tuple(cores), (charge[:1],)+(charge,)*(n-1)+(charge[-1:],))

    @staticmethod
    def fermionic(n, terms, *, max_elements=5_000_000):
        """Small/medium integral-stream adapter; never enumerates determinants.

        Each term is (coefficient, ordered factors). Explicitly constructs the
        Hermitian part of the supplied sum, (H+H†)/2. Exact for a Hermitian
        integral stream. Builds an exact product-string MPO without rounding.
        Large streams must use a native compact MPO;
        the allocation cap prevents accidental dense operator-bond blowup.
        """
        if n < 2:
            raise ValueError("need at least two sites")
        merged = {}
        for coefficient, factors in terms:
            if not np.isfinite(coefficient):
                raise ValueError("nonfinite term")
            factors = tuple(factors)
            charge = np.zeros(2, dtype=int)
            for _, s, create in factors:
                if s not in (0, 1):
                    raise ValueError("invalid spin")
                charge[s] += 1 if create else -1
            if np.any(charge):
                raise ValueError("term violates conserved charges")
            ops = fermion_product(n, factors)
            if any(not np.any(o) for o in ops):
                continue
            for c, seq in ((coefficient/2,ops),(np.conj(coefficient)/2,tuple(o.T for o in ops))):
                key = tuple(o.tobytes() for o in seq)
                if key in merged:
                    merged[key][0] += c
                else:
                    merged[key] = [c, seq]
                m = len(merged)
                if 16*(2*m+max(0,n-2)*m*m) > max_elements:
                    raise ValueError("integral-stream MPO allocation cap; use compact charge MPO")
        rows = [(c, ops) for c,ops in merged.values() if c != 0]
        if not rows:
            rows = [(0., tuple(ID for _ in range(n)))]
        m = len(rows)
        if 16*(2*m+max(0,n-2)*m*m) > max_elements:
            raise ValueError("integral-stream MPO allocation cap; use compact charge MPO")
        dtype = np.result_type(*(type(c) for c,_ in rows), float)
        cores, charges = [], [np.zeros((1,2), dtype=int)]
        running = np.zeros((m,2), dtype=int)
        for i in range(n):
            w = np.zeros((1 if i==0 else m, 1 if i==n-1 else m,4,4), dtype=dtype)
            for j,(c,ops) in enumerate(rows):
                o = ops[i]
                pairs = np.argwhere(o)
                delta = Q[pairs[0,0]]-Q[pairs[0,1]]
                if np.any(Q[pairs[:,0]]-Q[pairs[:,1]] != delta):
                    raise ValueError("product operator lacks definite charge")
                running[j] += delta
                w[0 if i==0 else j,0 if i==n-1 else j] += o*(c if i==0 else 1)
            cores.append(w)
            charges.append(running.copy() if i<n-1 else np.zeros((1,2), dtype=int))
        # Exact product MPO. Do not silently truncate the electronic operator.
        return ChargeMPO(tuple(cores),tuple(charges))


@dataclass
class ChargeMPS:
    tensors: list
    charges: list

    @classmethod
    def product(cls, occupations, dtype=float):
        if len(occupations)<2 or any(o not in (0,1,2,3) for o in occupations):
            raise ValueError("invalid occupation string")
        tensors, charges = [], [np.zeros((1,2), dtype=int)]
        for o in occupations:
            a = np.zeros((1,4,1), dtype=dtype)
            a[0,o,0] = 1
            tensors.append(a)
            charges.append(charges[-1]+Q[o])
        return cls(tensors, charges)

    def copy(self):
        return ChargeMPS([a.copy() for a in self.tensors],[q.copy() for q in self.charges])

    @property
    def sector(self):
        return tuple(int(x) for x in self.charges[-1][0])

    @property
    def rank(self):
        return max(len(q) for q in self.charges)

    @property
    def elements(self):
        return sum(a.size for a in self.tensors)

    def validate(self):
        if len(self.charges)!=len(self.tensors)+1:
            raise ValueError("invalid MPS charges")
        if self.charges[0].shape!=(1,2) or self.charges[-1].shape!=(1,2) or np.any(self.charges[0]):
            raise ValueError("invalid MPS boundaries")
        for i,a in enumerate(self.tensors):
            if a.shape!=(len(self.charges[i]),4,len(self.charges[i+1])) or not _finite(a):
                raise ValueError("invalid MPS tensor")
            l,p,r=np.nonzero(a)
            if np.any(self.charges[i][l]+Q[p]!=self.charges[i+1][r]):
                raise ValueError("state violates sector")
        return self


def _left(env,a,w):
    return np.einsum("wab,api,wxpq,bqj->xij",env,a.conj(),w,a,optimize=True)


def _right(env,a,w):
    return np.einsum("api,wxpq,bqj,xij->wab",a.conj(),w,a,env,optimize=True)


def mpo_expectation(state, mpo):
    return matrix_element(state,mpo,state)

def _overlap(a,b,ops=None):
    env=np.ones((1,1),dtype=np.result_type(*a,*b))
    for i,(x,y) in enumerate(zip(a,b)):
        if ops is None or i not in ops:
            env=np.einsum("ab,api,bpj->ij",env,x.conj(),y,optimize=True)
        else:
            env=np.einsum("ab,api,pq,bqj->ij",env,x.conj(),ops[i],y,optimize=True)
    return env.item()


def _apply(mpo,state,max_elements):
    return CompiledMPO(mpo).apply(state,max_elements)[0]


def _sum_mps(a,b,scale):
    # Direct-sum exact representation of a + scale*b (open boundaries).
    out=[np.concatenate([a[0],scale*b[0]],axis=2)]
    for x,y in zip(a[1:-1],b[1:-1]):
        z=np.zeros((x.shape[0]+y.shape[0],4,x.shape[2]+y.shape[2]),dtype=np.result_type(x,y))
        z[:x.shape[0],:,:x.shape[2]]=x
        z[x.shape[0]:,:,x.shape[2]:]=y
        out.append(z)
    out.append(np.concatenate([a[-1],b[-1]],axis=0))
    return out


def _stable_norm(tensors):
    # Canonical QR of a general MPS. No truncation. More stable than subtracting
    # <H^2>-E^2 when the residual is tiny.
    current=tensors[0]
    for nxt in tensors[1:]:
        _,r=np.linalg.qr(current.reshape(-1,current.shape[2]),mode="reduced")
        current=np.einsum("ab,bpc->apc",r,nxt,optimize=True)
    return float(np.linalg.norm(current))


def _split(theta, ql, qr, rank, forward, sector_hint=None):
    """SVD independently in each exact charge block; select global Schmidt tail."""
    dl,_,_,dr=theta.shape
    rows=(ql[:,None,:]+Q[None,:,:]).reshape(-1,2)
    cols=(qr[None,:,:]-Q[:,None,:]).reshape(-1,2)
    mat=theta.reshape(dl*4,4*dr)
    blocks=sector_svd(mat,rows,cols)
    if not blocks or blocks[0][0]==0:
        raise ValueError("zero local state")
    eligible=[b for b in blocks if b[0]>np.finfo(float).eps*blocks[0][0]]
    if sector_hint:
        # First-sweep advisory quota; unused slots fall back to ordinary SVD.
        counts={};preferred=[];rest=[]
        for b in eligible:
            q=tuple(b[1]);n=counts.get(q,0)
            (preferred if n<sector_hint.get(q,0) else rest).append(b)
            counts[q]=n+1
        eligible=preferred+rest
    keep=eligible[:rank]
    total=sum(b[0]**2 for b in blocks)
    omitted=max(0.,total-sum(b[0]**2 for b in keep))
    k=len(keep);norm=np.sqrt(sum(b[0]**2 for b in keep))
    a=np.zeros((dl*4,k),dtype=theta.dtype)
    b=np.zeros((k,4*dr),dtype=theta.dtype)
    charges=[]
    for j,(s,q,ii,jj,u,vh) in enumerate(keep):
        a[ii,j]=u if forward else u*s/norm
        b[j,jj]=vh*s/norm if forward else vh
        charges.append(q)
    return a.reshape(dl,4,k),b.reshape(k,4,dr),np.asarray(charges),omitted/total


def _local(a,b,ql,qr,l,r,w,z,rank,forward,tolerance,max_local):
    theta=np.einsum("apb,bqc->apqc",a,b,optimize=True)
    shape=theta.shape
    allowed=(ql[:,None,None,None,:]+Q[None,:,None,None,:]+Q[None,None,:,None,:]
             ==qr[None,None,None,:,:]).all(axis=-1).ravel()
    idx=np.flatnonzero(allowed)
    if not len(idx) or len(idx)>max_local:
        raise ValueError("local symmetry-sector dimension exceeds cap or is empty")
    dtype=np.result_type(theta,l,r,w,z)
    def apply(v):
        x=np.zeros(theta.size,dtype=dtype);x[idx]=v
        # Explicit four-stage contraction: never form a local dense H.
        t=np.einsum("yij,bqsj->ybqsi",r,x.reshape(shape),optimize=True)
        t=np.einsum("xyrs,ybqsi->xbqri",z,t,optimize=True)
        t=np.einsum("wxpq,xbqri->wbpri",w,t,optimize=True)
        t=np.einsum("wab,wbpri->apri",l,t,optimize=True)
        return t.ravel()[idx]
    if len(idx)<=2:
        h=np.column_stack([apply(v) for v in np.eye(len(idx),dtype=dtype)])
        if not np.allclose(h,h.conj().T,atol=1e-10,rtol=1e-10):
            raise ValueError("local Hamiltonian is not Hermitian")
        _,v=np.linalg.eigh(h);v=v[:,0]
    else:
        # Deterministic perturbation avoids an exact symmetry-allowed zero-overlap seed.
        rng=np.random.default_rng(71)
        v0=theta.ravel()[idx].astype(dtype,copy=True)+1e-4*rng.normal(size=len(idx))
        if np.issubdtype(dtype,np.complexfloating):
            v0=v0+1e-4j*rng.normal(size=len(idx))
        op=LinearOperator((len(idx),len(idx)),matvec=apply,dtype=dtype)
        try:
            _,vectors=eigsh(op,k=1,which="SA",v0=v0,tol=tolerance)
            v=vectors[:,0]
        except ArpackError:
            # A zero/degenerate local operator can break ARPACK's Krylov
            # initialization. Only bounded tiny local sectors may fall back;
            # a larger failed local solve is never misreported as converged.
            if len(idx)>64:raise
            h=np.column_stack([apply(x) for x in np.eye(len(idx),dtype=dtype)])
            if not np.allclose(h,h.conj().T,atol=1e-10,rtol=1e-10):
                raise ValueError("local Hamiltonian is not Hermitian")
            _,vectors=np.linalg.eigh(h);v=vectors[:,0]
    full=np.zeros(theta.size,dtype=dtype);full[idx]=v
    return (*_split(full.reshape(shape),ql,qr,rank,forward),len(idx))


def _sweep(mpo,state,rank,tolerance,max_local,compiled=None,sector_hints=None):
    cache=SweepCache(mpo,state,compiled)
    dtype=np.result_type(*state.tensors,*mpo.cores)
    tail=0.;maximum=0
    for forward in (True,False):
        schedule=range(mpo.n-1) if forward else range(mpo.n-2,-1,-1)
        for i in schedule:
            action=TwoSiteAction(state.charges[i],state.charges[i+2],
                cache.prefix(i),cache.suffix(i+2),*cache.w[i:i+2],dtype)
            if not 0<action.size<=max_local:
                raise ValueError("local symmetry-sector dimension exceeds cap or is empty")
            theta=np.einsum("apb,bqc->apqc",*state.tensors[i:i+2],optimize=True)
            rng=np.random.default_rng(71)
            v0=action.pack(theta)+1e-4*rng.normal(size=action.size)
            if np.issubdtype(dtype,np.complexfloating):v0=v0+1e-4j*rng.normal(size=action.size)
            op=LinearOperator((action.size,)*2,matvec=action,dtype=dtype)
            def tiny():
                h=np.column_stack([action(v) for v in np.eye(action.size,dtype=dtype)])
                if not np.allclose(h,h.conj().T,atol=1e-10,rtol=1e-10):
                    raise ValueError("local Hamiltonian is not Hermitian")
                return np.linalg.eigh(h)[1][:,0]
            if action.size<=2:v=tiny()
            else:
                try:v=eigsh(op,k=1,which="SA",v0=v0,tol=tolerance)[1][:,0]
                except ArpackError:
                    if action.size>64:raise
                    v=tiny()
            a,b,q,err=_split(action.unpack(v),state.charges[i],state.charges[i+2],rank,forward,
                None if sector_hints is None else sector_hints[i])
            state.tensors[i:i+2]=[a,b];state.charges[i+1]=q
            cache.update_pair(i,state)
            tail=max(tail,err);maximum=max(maximum,action.size)
    return tail,maximum


@dataclass(frozen=True)
class ElectronicCertificate:
    energy: float
    residual: float
    represented_residual: float
    operator_error_bound: float
    norm_defect: float
    sector: tuple
    state_rank: int
    operator_rank: int
    state_elements: int
    operator_elements: int
    ground_error_bound: object
    eigenpair_converged: bool
    ground_certified: bool


def certify(mpo,state,*,tolerance,ground_lower_bound=None,max_elements=10_000_000):
    """Residual certifies proximity to some sector eigenvalue, not ground state.

    An independent rigorous sector lower bound is needed to certify the
    variational ground energy. All certificates are floating-point estimates.
    """
    state.validate()
    norm=_overlap(state.tensors,state.tensors).real
    if not np.isfinite(norm) or abs(norm-1)>1e-8:
        raise ValueError("state is not normalized")
    e=mpo_expectation(state,mpo)
    if abs(e.imag)>1e-8:
        raise ValueError("nonreal energy")
    e=float(e.real)
    hpsi=_apply(mpo,state,max_elements)
    # Cap exact residual sum storage too.
    combined=sum((x.shape[0]+y.shape[0])*4*(x.shape[2]+y.shape[2])
                 for x,y in zip(hpsi,state.tensors))
    if combined>max_elements:
        raise ValueError("residual sum allocation cap exceeded")
    raw_residual=_stable_norm(_sum_mps(hpsi,state.tensors,-e))
    residual=raw_residual+mpo.operator_error_bound
    bound=None
    if ground_lower_bound is not None:
        if not np.isfinite(ground_lower_bound) or ground_lower_bound>e+mpo.operator_error_bound+1e-9:
            raise ValueError("inconsistent supplied ground lower bound")
        bound=float(max(0.,e+mpo.operator_error_bound-ground_lower_bound))
    return ElectronicCertificate(e,residual,raw_residual,mpo.operator_error_bound,abs(norm-1),state.sector,state.rank,mpo.rank,
        state.elements,mpo.elements,bound,residual<=tolerance,bound is not None and bound<=tolerance)


@dataclass
class CorrelationFieldResult:
    state: ChargeMPS
    certificate: ElectronicCertificate
    history: list


class CorrelationMemory:
    """In-process warm-start cache, keyed by explicit orbital frame and sector.

    No reuse across mismatched orbital gauge/order. Reused states are audited
    against the current full MPO, never accepted from a learned score alone.
    """
    def __init__(self):
        self._states={}
        self._certificates={}

    def retrieve(self,key,n,sector):
        state=self._states.get((key,n,tuple(sector)))
        return None if state is None else state.copy()

    def retain(self,key,state,certificate=None):
        address=(key,len(state.tensors),state.sector)
        self._states[address]=state.copy()
        self._certificates[address]=certificate

    def certificate(self,key,n,sector):
        """Historical audit only; never substitutes for current operator audit."""
        return self._certificates.get((key,n,tuple(sector)))


def solve_correlation_field(mpo,occupations,*,tolerance=1e-8,max_rank=32,
                            sweeps=4,initial_rank=1,local_limit=8192,
                            residual_elements=10_000_000,ground_lower_bound=None,
                            memory=None,frame=None,initial_state=None,operator_cache=None,sector_hints=None):
    """Adaptive matrix-free variational solve with hard sector constraints.

    Increase the retained Schmidt rank when the full-MPO residual fails.
    A converged eigenpair is not called a ground state unless an independent
    sector lower bound closes the energy interval. Unresolved returns history.
    """
    from .spinor import SpinorHamiltonian
    if isinstance(mpo, SpinorHamiltonian):
        mpo = mpo.charge_mpo()
    for value,name in ((initial_rank,"initial rank"),(max_rank,"max rank"),
                       (sweeps,"sweeps"),(local_limit,"local limit"),
                       (residual_elements,"residual elements")):
        _positive_int(value,name)
    if len(occupations)!=mpo.n or not np.isfinite(tolerance) or tolerance<=0 or initial_rank>max_rank:
        raise ValueError("invalid solver controls")
    if memory is not None and frame is None:
        raise ValueError("explicit orbital frame required for continuation")
    if initial_state is not None and memory is not None:
        raise ValueError("supply only one warm-start source")
    seed=ChargeMPS.product(occupations,dtype=np.result_type(*mpo.cores))
    state=initial_state.copy() if initial_state is not None else None
    if memory is not None:state=memory.retrieve(frame,mpo.n,seed.sector)
    if state is None:state=seed.copy()
    state.validate()
    if state.sector!=seed.sector or len(state.tensors)!=mpo.n or state.rank>max_rank:
        raise ValueError("incompatible warm-start state")
    state=_right_canonical(state)
    history=[]
    rank=max(initial_rank,state.rank)
    cert=None
    compiled=None if operator_cache is None else operator_cache.compile(mpo)
    if sector_hints is not None and len(sector_hints)!=mpo.n-1:
        raise ValueError("sector hint length mismatch")
    # A cached stationary state still needs auditing on this Hamiltonian.
    while True:
        for _ in range(sweeps+(1 if sector_hints is not None and not history else 0)):
            guided=sector_hints is not None and not history
            tail,local_dim=_sweep(mpo,state,rank,min(tolerance*.02,1e-11),local_limit,compiled,sector_hints if guided else None)
            cert=certify(mpo,state,tolerance=tolerance,ground_lower_bound=ground_lower_bound,max_elements=residual_elements)
            history.append({"rank_budget":rank,"rank":cert.state_rank,"max_local_dimension":local_dim,
                            "discarded_schmidt_weight":tail,"energy":cert.energy,"residual":cert.residual,"guided":guided})
            if not guided and cert.eigenpair_converged and (ground_lower_bound is None or cert.ground_certified):
                if memory is not None:memory.retain(frame,state,cert)
                return CorrelationFieldResult(state,cert,history)
        if rank==max_rank:break
        # A stationary excited state is not rescued merely by allocating rank.
        # Reintroduce the original sector-compatible local charge channels.
        if cert.eigenpair_converged and ground_lower_bound is not None and not cert.ground_certified:
            state=seed.copy()
        rank=min(max_rank,max(rank+1,2*rank))
    if memory is not None and cert.eigenpair_converged and (ground_lower_bound is None or cert.ground_certified):
        memory.retain(frame,state,cert)
    return CorrelationFieldResult(state,cert,history)


def expectation(state,factors):
    """Selected fermionic expectation, directly contracted from common MPS."""
    ops=fermion_product(len(state.tensors),factors)
    return _overlap(state.tensors,state.tensors,dict(enumerate(ops)))


def one_rdm(state):
    """Optional explicit spin-orbital 1-RDM; 2-RDM entries use expectation."""
    n=len(state.tensors)
    return np.array([[expectation(state,[(p//2,p%2,True),(q//2,q%2,False)])
                      for q in range(2*n)] for p in range(2*n)])


def current_field(mpo,state,*,max_elements=10_000_000):
    """Electronic continuity on the orbital path, in hbar=1 units.

    density_dot[i,s] = i <[H,n_i,s]> = 2 Im <n_i,s H>.
    Cut flux is the commutator with total charge left of the cut. Exterior
    fluxes are zero, so the last cell exposes any global conservation defect.
    This measures instantaneous currents, not time-integrated trajectories.
    """
    hpsi=_apply(mpo,state,max_elements)
    density=densities(state)
    derivative=2*_local_expectations(state.tensors,hpsi).imag
    flux=np.zeros((mpo.n+1,2))
    flux[1:-1]=-np.cumsum(derivative,axis=0)[:-1]
    # Net outgoing flux per cell is the oriented interval incidence action.
    balance=derivative+np.diff(flux,axis=0)
    return {"density":density,"density_dot":derivative,"flux":flux,
            "continuity_residual":float(np.max(np.abs(balance))),
            "global_charge_defect":float(np.max(np.abs(density.sum(axis=0)-state.sector)))}


def _local_expectations(a,b):
    """All local number matrix elements via two cached cross environments."""
    n=len(a);left=[None]*(n+1);right=[None]*(n+1)
    left[0]=right[n]=np.ones((1,1),dtype=np.result_type(*a,*b))
    for i,(x,y) in enumerate(zip(a,b)):
        left[i+1]=np.einsum("ab,api,bpj->ij",left[i],x.conj(),y,optimize=True)
    for i in reversed(range(n)):
        x,y=a[i],b[i]
        right[i]=np.einsum("api,bpj,ij->ab",x.conj(),y,right[i+1],optimize=True)
    return np.array([[np.einsum("ab,api,pq,bqj,ij->",left[i],x.conj(),op,y,right[i+1],optimize=True)
                      for op in NUMBER] for i,(x,y) in enumerate(zip(a,b))])


def densities(state):
    """All local spin populations in two cached norm-environment passes."""
    return _local_expectations(state.tensors,state.tensors).real


def _right_canonical(state):
    for i in reversed(range(1,len(state.tensors))):
        theta=np.einsum("apb,bqc->apqc",state.tensors[i-1],state.tensors[i],optimize=True)
        a,b,q,_=_split(theta,state.charges[i-1],state.charges[i+1],
                       len(state.charges[i]),False)
        state.tensors[i-1:i+1]=[a,b];state.charges[i]=q
    return state


def hubbard_step(state, dt, *, hopping=1., interaction=4., onsite=0.,
                 max_rank=32, continuity_tol=1e-9, truncation_tol=1e-10):
    """Second-order bond-gate evolution with a source-free Stokes acceptance test.

    Unit-time convention hbar=1. The oriented interface flux is the actual
    charge transfer of each UNTRUNCATED local unitary, not reconstructed
    after compression. Lost local charge distribution is measured against
    the physical flux ledger. Reject a step when truncation or continuity
    exceeds tolerance; caller must increase rank or reduce dt.
    This does not certify the Strang splitting error (time refinement required).
    """
    from scipy.linalg import expm
    state.validate();_positive_int(max_rank,"max rank")
    if not np.isfinite(dt) or dt==0 or min(continuity_tol,truncation_tol)<0 or not all(
        np.isfinite(v) for v in (continuity_tol,truncation_tol)):
        raise ValueError("invalid temporal controls")
    if state.rank>max_rank:
        raise ValueError("input state exceeds rank budget")
    n=len(state.tensors)
    t=np.broadcast_to(np.asarray(hopping),(n-1,))
    u=np.broadcast_to(np.asarray(interaction),(n,))
    v=np.broadcast_to(np.asarray(onsite),(n,))
    if not all(_finite(x) for x in (t,u,v)) or np.iscomplexobj(u) or np.iscomplexobj(v):
        raise ValueError("invalid Hubbard parameters")
    out=_right_canonical(state.copy())
    before=densities(out);flux=np.zeros((n+1,2));errors=[]
    deg=np.full(n,2.);deg[[0,-1]]=1.
    local=[(u[i]*(NUMBER[0]@NUMBER[1])+v[i]*(NUMBER[0]+NUMBER[1]))/deg[i] for i in range(n)]
    pairq=(Q[:,None,:]+Q[None,:,:]).reshape(16,2)
    gates=[]
    for i in range(n-1):
        h=np.kron(local[i],ID)+np.kron(ID,local[i+1])
        h=h.astype(np.result_type(t,complex))
        for c in ANN:
            o=np.kron(c.T@PARITY,c)
            h-=t[i]*o+np.conj(t[i])*o.T
        gate=np.zeros((16,16),complex)
        for charge in np.unique(pairq,axis=0):
            ids=np.flatnonzero(np.all(pairq==charge,axis=1))
            gate[np.ix_(ids,ids)]=expm(-.5j*dt*h[np.ix_(ids,ids)])
        gates.append(gate.reshape(4,4,4,4))
    for forward in (True,False):
        schedule=range(n-1) if forward else range(n-2,-1,-1)
        for i in schedule:
            theta=np.einsum("apb,bqc->apqc",out.tensors[i],out.tensors[i+1],optimize=True)
            evolved=np.einsum("prqs,aqsi->apri",gates[i],theta,optimize=True)
            for spin,op in enumerate(NUMBER):
                rho0=np.einsum("apri,pq,aqri->",theta.conj(),op,theta,optimize=True).real
                rho1=np.einsum("apri,pq,aqri->",evolved.conj(),op,evolved,optimize=True).real
                flux[i+1,spin]+=rho0-rho1
            a,b,q,tail=_split(evolved,out.charges[i],out.charges[i+2],max_rank,forward)
            out.tensors[i:i+2]=[a,b];out.charges[i+1]=q;errors.append(tail)
    out.validate()
    after=densities(out)
    defect=after-before+np.diff(flux,axis=0)
    continuity=float(np.max(np.abs(defect)))
    tail=float(sum(errors))
    return {"state":out,"density_before":before,"density_after":after,
            "integrated_flux":flux,"continuity_residual":continuity,
            "discarded_weight_sum":tail,
            "accepted":bool(continuity<=continuity_tol and tail<=truncation_tol)}


def molecular_operator(h, eri, *, constant=0., max_elements=5_000_000,
                       streaming_rank=None, batch_terms=8, round_tolerance=1e-12):
    """Adapter for Pattern's chemists-convention spatial integrals.

    eri may be a callable eri(p,q,r,s) or an array. No 4-index array is
    constructed from a callable. The exact product MPO is capped. With
    streaming_rank, round bounded batches and accumulate all error bounds;
    the term stream still scales with integral input size.
    """
    h=np.asarray(h)
    if h.ndim!=2 or h.shape[0]!=h.shape[1] or not _finite(h):
        raise ValueError("invalid one-body integrals")
    n=len(h)
    if not callable(eri):
        eri=np.asarray(eri)
        if eri.shape!=(n,)*4 or not _finite(eri):raise ValueError("invalid ERIs")
        get=lambda p,q,r,s: eri[p,q,r,s]
    else:get=eri
    def terms():
        if constant:yield constant,()
        for p in range(n):
            for q in range(n):
                if h[p,q]:
                    for s in range(2):yield h[p,q],((p,s,True),(q,s,False))
                for r in range(n):
                    for s in range(n):
                        v=.5*get(p,q,r,s)
                        if v:
                            for a in range(2):
                                for b in range(2):
                                    yield v,((p,a,True),(r,b,True),(s,b,False),(q,a,False))
    if streaming_rank is None:
        return ChargeMPO.fermionic(n,terms(),max_elements=max_elements)
    _positive_int(streaming_rank,"streaming operator rank")
    _positive_int(batch_terms,"batch terms")
    value=None;batch=[]
    def merge(value,batch):
        h=ChargeMPO.fermionic(n,batch,max_elements=max_elements)
        out=h if value is None else add_charge_mpo(value,h,max_elements=max_elements)
        return round_charge_mpo(out,streaming_rank,round_tolerance)
    for term in terms():
        batch.append(term)
        if len(batch)==batch_terms:
            value=merge(value,batch);batch=[]
    if batch or value is None:value=merge(value,batch)
    return value


def hubbard_trajectory(state, dt, steps, *, initial_rank=1, max_rank=32, **options):
    """Adaptive rank retry and actual Stokes audit over accepted temporal cells.

    Returns the full oriented electronic current cochain on the product mesh.
    No rejected trial is included. Time-discretization error is separate.
    """
    try:
        from .stokes import SpaceTimeComplex
    except ImportError:
        from stokes import SpaceTimeComplex
    _positive_int(steps,"steps");_positive_int(initial_rank,"initial rank")
    _positive_int(max_rank,"max rank")
    rank=max(state.rank,initial_rank)
    if rank>max_rank:raise ValueError("state exceeds rank cap")
    history=[];population=[densities(state)];flux=[]
    latest=state.copy();rejected=0
    for _ in range(steps):
        while True:
            result=hubbard_step(latest,dt,max_rank=rank,**options)
            if result["accepted"]:break
            rejected+=1
            if rank==max_rank:
                raise RuntimeError("physical timestep rejected at maximum rank")
            rank=min(max_rank,max(rank+1,2*rank))
        latest=result["state"]
        history.append({"rank_budget":rank,"actual_rank":latest.rank,
                        "continuity_residual":result["continuity_residual"],
                        "discarded_weight_sum":result["discarded_weight_sum"]})
        population.append(result["density_after"]);flux.append(result["integrated_flux"])
    n=len(latest.tensors)
    mesh=SpaceTimeComplex(n+1,steps+1)
    # dx component -population, dt component oriented integrated cut transfer.
    dx=-np.stack(population,axis=1).reshape(-1,2)
    temporal=np.stack(flux,axis=1).reshape(-1,2)
    cochain=np.concatenate([dx,temporal],axis=0)
    d1=mesh.differentials()[1]
    return {"state":latest,"mesh":mesh,"current_cochain":cochain,
            "stokes_residual":float(np.max(np.abs(d1@cochain))),
            "history":history,"rejected_trials":rejected}


def round_charge_mpo(mpo, max_rank, tolerance=1e-10):
    """Charge-block TT rounding, then explicit Hermitian averaging.

    Operator error <= Frobenius tail bound (in exact arithmetic); accumulate
    previous operator errors by triangle inequality. Final Hermitian average
    can double the requested pre-symmetrization rank. A tight cap may fail the
    tolerance; return the actual error bound, never silently certify it.
    """
    _positive_int(max_rank,"operator rank")
    if not np.isfinite(tolerance) or tolerance<0:raise ValueError("invalid rounding tolerance")
    w=[a.copy() for a in mpo.cores];q=[v.copy() for v in mpo.charges]
    dq=(Q[:,None,:]-Q[None,:,:]).reshape(16,2)
    n=len(w)
    # Left QR, with rows and columns grouped by outgoing operator charge.
    for i in range(n-1):
        l,r,_,_=w[i].shape
        mat=w[i].transpose(0,2,3,1).reshape(l*16,r)
        rows=(q[i][:,None,:]+dq[None,:,:]).reshape(-1,2)
        pieces=[]
        for charge in np.unique(q[i+1],axis=0):
            ii=np.flatnonzero(np.all(rows==charge,axis=1))
            jj=np.flatnonzero(np.all(q[i+1]==charge,axis=1))
            if len(ii) and len(jj):
                a,b=np.linalg.qr(mat[np.ix_(ii,jj)],mode="reduced")
                pieces.append((charge,ii,jj,a,b))
        k=sum(a.shape[1] for _,_,_,a,_ in pieces)
        if not k:raise ValueError("empty operator channel")
        left=np.zeros((l*16,k),dtype=mat.dtype);trans=np.zeros((k,r),dtype=mat.dtype)
        new=[];pos=0
        for charge,ii,jj,a,b in pieces:
            ids=np.arange(pos,pos+a.shape[1]);pos+=len(ids)
            left[np.ix_(ii,ids)]=a;trans[np.ix_(ids,jj)]=b
            new.extend([charge]*len(ids))
        w[i]=left.reshape(l,4,4,k).transpose(0,3,1,2)
        w[i+1]=np.einsum("ab,bcij->acij",trans,w[i+1],optimize=True)
        q[i+1]=np.asarray(new)
    # Right SVD with left-isometric prefix and right-isometric suffix.
    err2=0.;budget=tolerance**2/max(1,n-1)
    for i in reversed(range(1,n)):
        l,r,_,_=w[i].shape
        mat=w[i].reshape(l,r*16)
        cols=(q[i+1][:,None,:]-dq[None,:,:]).reshape(-1,2)
        pieces=sector_svd(mat,q[i],cols)
        if not pieces:raise ValueError("empty operator")
        vals=np.array([v[0] for v in pieces]);tails=np.r_[np.cumsum(vals[::-1]**2)[::-1],0.]
        count=max(1,min(max_rank,int(np.flatnonzero(tails<=budget)[0])))
        count=min(count,len(pieces));err2+=tails[count]
        right=np.zeros((count,r*16),dtype=mat.dtype);trans=np.zeros((l,count),dtype=mat.dtype)
        new=[]
        for j,(val,charge,ii,jj,a,b) in enumerate(pieces[:count]):
            trans[ii,j]=val*a;right[j,jj]=b;new.append(charge)
        w[i]=right.reshape(count,r,4,4)
        w[i-1]=np.einsum("abij,bc->acij",w[i-1],trans,optimize=True)
        q[i]=np.asarray(new)
    # Average with adjoint exactly; opposite operator charges on the adjoint.
    h=[];labels=[q[0]]
    for i,a in enumerate(w):
        b=a.conj().swapaxes(-1,-2)
        if i==0:out=np.concatenate([.5*a,.5*b],axis=1)
        elif i==n-1:out=np.concatenate([a,b],axis=0)
        else:
            l,r,_,_=a.shape;out=np.zeros((2*l,2*r,4,4),dtype=a.dtype)
            out[:l,:r]=a;out[l:,r:]=b
        h.append(out)
        labels.append(np.concatenate([q[i+1],-q[i+1]],axis=0) if i<n-1 else q[-1])
    return ChargeMPO(tuple(h),tuple(labels),float(mpo.operator_error_bound+np.sqrt(err2)))


def solve_adaptive_tensor_field(mpo, occupations, *, operator_ranks=(4,8,16,32,64),
                                operator_budget_fraction=.2, tolerance=1e-8, **options):
    """Joint operator/state channel selection with a common physical error budget.

    Reject operator rounds whose certified Frobenius tail exceeds the assigned
    budget before electronic optimization. Choose the first feasible candidate
    or the original MPO if no smaller operator is certified. State rank then
    grows using the full target residual bound. Original MPO formation is
    outside this adaptive solve; its error bound is inherited.
    """
    from .spinor import SpinorHamiltonian
    if isinstance(mpo, SpinorHamiltonian):
        mpo = mpo.charge_mpo()
    if not np.isfinite(tolerance) or tolerance<=0 or not 0<operator_budget_fraction<1:
        raise ValueError("invalid accuracy budget")
    rows=[];budget=tolerance*operator_budget_fraction
    chosen=mpo
    for rank in sorted(set(operator_ranks)):
        _positive_int(rank,"operator rank")
        # Hermitian averaging may double the rank; don't round a smaller exact MPO.
        if 2*rank>=mpo.rank:break
        candidate=round_charge_mpo(mpo,rank,budget)
        accepted=candidate.operator_error_bound<=budget
        rows.append({"requested_rank":rank,"actual_rank":candidate.rank,
                     "operator_error_bound":candidate.operator_error_bound,"accepted":bool(accepted)})
        if accepted:
            chosen=candidate;break
    result=solve_correlation_field(chosen,occupations,tolerance=tolerance,**options)
    return result,rows


def add_charge_mpo(a,b,*,max_elements=5_000_000):
    """Direct-sum operator channels; accumulate target error by triangle inequality."""
    if a.n!=b.n:raise ValueError("incompatible MPO lengths")
    q=[a.charges[0]]+[np.concatenate([x,y],axis=0) for x,y in
         zip(a.charges[1:-1],b.charges[1:-1])]+[a.charges[-1]]
    if sum(16*len(l)*len(r) for l,r in zip(q,q[1:]))>max_elements:
        raise ValueError("MPO addition cap exceeded")
    w=[]
    for i,(x,y) in enumerate(zip(a.cores,b.cores)):
        if i==0:z=np.concatenate([x,y],axis=1)
        elif i==a.n-1:z=np.concatenate([x,y],axis=0)
        else:
            z=np.zeros((len(q[i]),len(q[i+1]),4,4),dtype=np.result_type(x,y))
            z[:x.shape[0],:x.shape[1]]=x
            z[x.shape[0]:,x.shape[1]:]=y
        w.append(z)
    return ChargeMPO(tuple(w),tuple(q),a.operator_error_bound+b.operator_error_bound)
