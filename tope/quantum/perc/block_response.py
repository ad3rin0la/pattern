"""Adaptive shared correction-vector basis, using charge-constrained MPS.

The response is for the represented finite MPO and supplied reference energy.
No determinant vectors. A residual certificate is conditional on an independent
positive spectral lower bound for the orthogonal restricted operator.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh
try:
    from .correlation_field import (ChargeMPO, ChargeMPS, _apply, _sum_mps,
        _stable_norm, Q, NUMBER, ID, _overlap)
    from .symmetry_blocks import matrix_element, sector_svd, CompiledMPO, state_overlap
except ImportError:
    from correlation_field import (ChargeMPO, ChargeMPS, _apply, _sum_mps,
        _stable_norm, Q, NUMBER, ID, _overlap)
    from symmetry_blocks import matrix_element, sector_svd, CompiledMPO, state_overlap


def scale(a,c):
    b=a.copy();b.tensors[0]=b.tensors[0]*c;return b


def add(a,b,c,limit):
    if a.sector!=b.sector or len(a.tensors)!=len(b.tensors):
        raise ValueError("incompatible response sectors")
    q=[a.charges[0]]+[np.concatenate([x,y]) for x,y in
        zip(a.charges[1:-1],b.charges[1:-1])]+[a.charges[-1]]
    if sum(len(x)*4*len(y) for x,y in zip(q,q[1:]))>limit:
        raise ValueError("response sum storage cap exceeded")
    return ChargeMPS(_sum_mps(a.tensors,b.tensors,c),q)


def norm(a):return _stable_norm(a.tensors)

def overlap(a,b):
    if a.sector!=b.sector:return 0.
    return state_overlap(a,b)


def apply(h,a,limit):
    # The local MPO-MPS action and charge addition are the same as the
    # ground-state residual path. Only local compatibility arrays are dense.
    compiled=h if isinstance(h,CompiledMPO) else CompiledMPO(h)
    x,q=compiled.apply(a,limit)
    return ChargeMPS(x,q)


def round_state(a,rank,cutoff=1e-13):
    """Unnormalized charge-block TT compression: right then left canonical."""
    a=a.copy()
    for i in reversed(range(1,len(a.tensors))):
        x=a.tensors[i]; l,_,r=x.shape
        rows=a.charges[i];cols=(a.charges[i+1][None,:,:]-Q[:,None,:]).reshape(-1,2)
        channels=sector_svd(x.reshape(l,4*r),rows,cols)
        kept=[p for p in channels if p[0]>0]
        if not kept:return scale(a,0.)
        R=np.zeros((len(kept),4*r),dtype=x.dtype);T=np.zeros((l,len(kept)),dtype=x.dtype)
        for j,(s,q,ii,jj,u,v) in enumerate(kept):
            R[j,jj]=v;T[ii,j]=s*u
        a.tensors[i]=R.reshape(len(kept),4,r)
        a.tensors[i-1]=np.einsum("apb,bc->apc",a.tensors[i-1],T)
        a.charges[i]=np.array([v[1] for v in kept])
    for i in range(len(a.tensors)-1):
        x=a.tensors[i];l,_,r=x.shape
        rows=(a.charges[i][:,None,:]+Q[None,:,:]).reshape(-1,2)
        channels=sector_svd(x.reshape(l*4,r),rows,a.charges[i+1])
        kept=[v for v in channels[:rank] if v[0]>cutoff]
        if not kept:return scale(a,0.)
        U=np.zeros((l*4,len(kept)),dtype=x.dtype);T=np.zeros((len(kept),r),dtype=x.dtype)
        for j,(s,q,ii,jj,u,v) in enumerate(kept):
            U[ii,j]=u;T[j,jj]=s*v
        a.tensors[i]=U.reshape(l,4,len(kept))
        a.tensors[i+1]=np.einsum("ab,bpc->apc",T,a.tensors[i+1])
        a.charges[i+1]=np.array([v[1] for v in kept])
    return a.validate()


def combination(states,coeff,limit):
    if not states:raise ValueError("empty response basis")
    out=scale(states[0],coeff[0])
    for a,c in zip(states[1:],coeff[1:]):
        if c!=0:
            out=add(out,a,c,limit)
            # Exact-rank canonicalization: no nonzero singular direction discarded.
            out=round_state(out,out.rank,cutoff=0.)
    return out


def deflate(a,refs,limit):
    for v in refs:
        a=add(a,v,-overlap(v,a),limit)
        a=round_state(a,a.rank,cutoff=0.)
    return a


def density_sources(n):
    """Neutral static perturbations n_i and S_z,i in a common MPO interface."""
    def local(i,op):
        w=[(op if k==i else ID).reshape(1,1,4,4).copy() for k in range(n)]
        return ChargeMPO(tuple(w),tuple(np.zeros((1,2),int) for _ in range(n+1)))
    return [local(i,NUMBER[0]+NUMBER[1]) for i in range(n)]+[
            local(i,(NUMBER[0]-NUMBER[1])/2) for i in range(n)]


@dataclass
class ResponseResult:
    generators: list
    coefficients: np.ndarray
    susceptibility: np.ndarray
    residuals: np.ndarray
    history: list
    converged: bool
    susceptibility_error_bound: object
    reference_residual: float


def solve_block_response(mpo,ground,sources,*,energy=None,deflated=(),
                         max_rank=32,max_basis=24,tolerance=1e-7,
                         reference_tolerance=1e-7,gap_lower_bound=None,
                         max_elements=5_000_000,warm_generators=(),
                         seed_sources=True,enrich_residual=True,operator_cache=None):
    """Residual-enriched shared MPS basis; simultaneous neutral responses.

    Deflated states must be orthonormal eigenstates of the represented MPO.
    Returned response excludes their contribution (projected susceptibility).
    seed_sources=False/enrich_residual=False permits an audited warm-only
    projected solve before allocating new generators.
    No gap is inferred from a Ritz spectrum. Gap bound applies only to this
    represented projected problem, not to the exact molecular Hamiltonian.
    """
    if not sources or max_rank<1 or max_basis<1 or tolerance<=0:
        raise ValueError("invalid response parameters")
    if gap_lower_bound is not None and (not np.isfinite(gap_lower_bound) or gap_lower_bound<=0):
        raise ValueError("invalid gap lower bound")
    refs=[ground,*deflated]
    for v in refs:v.validate()
    if len(ground.tensors)!=mpo.n or any(o.n!=mpo.n for o in sources):
        raise ValueError("incompatible response lengths")
    if any(v.sector!=ground.sector for v in refs):raise ValueError("sector mismatch")
    gram=np.array([[overlap(a,b) for b in refs] for a in refs])
    if not np.allclose(gram,np.eye(len(refs)),atol=1e-8):
        raise ValueError("deflation references must be orthonormal")
    compiled=CompiledMPO(mpo) if operator_cache is None else operator_cache.compile(mpo)
    e=float(compiled.element(ground,ground).real) if energy is None else float(energy)
    defects=[]
    for i,v in enumerate(refs):
        ev=e if i==0 else compiled.element(v,v)
        defects.append(norm(add(apply(compiled,v,max_elements),v,-ev,max_elements)))
    if max(defects)>reference_tolerance:
        raise ValueError("reference is not a converged represented eigenstate")
    b=[deflate(apply(o,ground,max_elements),refs,max_elements) for o in sources]
    basis=[]; history=[]

    def enrich(candidate):
        # Repeated orthogonalization + MPS rounding. Projected Gram matrix
        # explicitly handles the remaining nonorthogonality after truncation.
        candidate=round_state(candidate,max_rank)
        for _ in range(2):
            for previous in refs+basis:
                coefficient=overlap(previous,candidate)
                if abs(coefficient)>1e-14:
                    candidate=round_state(add(candidate,previous,-coefficient,max_elements),max_rank)
        size=norm(candidate)
        if size<=1e-10:return False
        v=scale(candidate,1/size)
        if max(abs(overlap(w,v)) for w in refs)>1e-8:return False
        if basis and max(abs(overlap(w,v)) for w in basis)>1e-5:return False
        basis.append(v);return True

    for v in [*warm_generators,*(b if seed_sources else [])]:
        if len(basis)>=max_basis:break
        if norm(v)>1e-12:enrich(v)
    if not basis:
        residual=np.array([norm(v) for v in b])
        return ResponseResult([],np.zeros((0,len(b))),np.zeros((len(b),len(b))),
            residual,[],bool(max(residual)<=tolerance),
            0. if max(residual)==0 else None,max(defects))
    while True:
        S=np.array([[overlap(a,v) for v in basis] for a in basis])
        H=np.array([[compiled.element(a,v) for v in basis] for a in basis])
        B=np.array([[overlap(a,v) for v in b] for a in basis])
        d,U=eigh(S)
        if d[0]<1e-9:raise ValueError("linearly dependent response basis")
        T=U/np.sqrt(d)
        L=T.conj().T@(H-e*S)@T
        if not np.allclose(L,L.conj().T,atol=1e-8):raise ValueError("non-Hermitian response")
        if np.linalg.eigvalsh(L)[0]<=1e-10:
            raise ValueError("nonpositive projected response; deflate near-degenerate states")
        C=T@np.linalg.solve(L,T.conj().T@B)
        G=2*(B.conj().T@C).real
        # Audit uncompressed MPS residual of the represented projected system.
        actions=[deflate(add(apply(compiled,v,max_elements),v,-e,max_elements),refs,max_elements)
                 for v in basis]
        residual=[combination([v,*actions],np.r_[1.,-C[:,j]],max_elements)
                  for j,v in enumerate(b)]
        norms=np.array([norm(v) for v in residual])
        history.append({"basis":len(basis),"max_residual":float(max(norms)),
                        "max_mps_rank":max(v.rank for v in basis)})
        if max(norms)<=tolerance or len(basis)>=max_basis or not enrich_residual:break
        old=len(basis)
        for j in np.argsort(norms)[::-1]:
            if norms[j]<=tolerance or len(basis)>=max_basis:break
            enrich(residual[j])
        if len(basis)==old:break
    # Frobenius norms upper-bound operator norms. Floating-point estimate,
    # conditional on independently supplied gap for projected operator.
    bound=None if gap_lower_bound is None else float(
        2*np.linalg.norm([norm(v) for v in b])*np.linalg.norm(norms)/gap_lower_bound)
    return ResponseResult(basis,C,G,norms,history,bool(max(norms)<=tolerance),bound,max(defects))


class ResponseMemory:
    """DNC-compatible warm-start snapshots; current operator always reaudited."""
    def __init__(self):self._entries={}

    def retain(self,frame,ground,result):
        if frame is None:raise ValueError("explicit frame required")
        if not result.converged:raise ValueError("unconverged response not retained")
        self._entries[(frame,len(ground.tensors),ground.sector)]=[
            v.copy().validate() for v in result.generators]

    def retrieve(self,frame,ground):
        return [v.copy() for v in self._entries.get(
                (frame,len(ground.tensors),ground.sector),())]


def transfer_sources(n,pairs):
    """Hermitian spin-summed bond hopping perturbations, neutral sector."""
    out=[]
    for i,j in pairs:
        if not 0<=i<j<n:raise ValueError("invalid transfer pair")
        terms=[]
        for s in range(2):
            terms.extend([(1.,((i,s,True),(j,s,False))),
                          (1.,((j,s,True),(i,s,False)))])
        out.append(ChargeMPO.fermionic(n,terms))
    return out
