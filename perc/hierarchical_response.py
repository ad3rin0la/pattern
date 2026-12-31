"""Global sparse Green functions with an optional hierarchical coarse solve.

Solves (K - omega^2 M + i omega Gamma + shift I) X = B without
forming a dense Green matrix. K may be a SciPy sparse matrix or a
LinearOperator. The caller specifies consistent frequency units and
the physical damping/boundary conditions. Not an MD force engine.
"""
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator,gmres,aslinearoperator

@dataclass
class ResponseResult:
    action: np.ndarray
    residuals: tuple
    iterations: tuple

def spring_stiffness(R,pairs,k):
    """Central-force harmonic reference Hessian at supplied geometry.

    No prestress or angular interactions. Translation zero modes remain;
    caller must constrain them or introduce an explicit regularizer.
    """
    R=np.asarray(R,dtype=float);pairs=np.asarray(pairs,dtype=int).reshape(-1,2)
    k=np.broadcast_to(np.asarray(k,dtype=float),(len(pairs),))
    n=len(R)
    if R.shape!=(n,3) or n<1 or not np.isfinite(R).all() or not np.isfinite(k).all() or (k<0).any() or (pairs<0).any() or (pairs>=n).any():raise ValueError("invalid spring geometry")
    rows=[];cols=[];vals=[]
    for (i,j),w in zip(pairs,k):
        d=R[i]-R[j];r=np.linalg.norm(d)
        if r==0:raise ValueError("zero spring length")
        H=w*np.outer(d/r,d/r)
        for a,b,s in ((i,i,1),(j,j,1),(i,j,-1),(j,i,-1)):
            for u in range(3):
                for v in range(3):
                    rows.append(3*a+u);cols.append(3*b+v);vals.append(s*H[u,v])
    return sp.coo_matrix((vals,(rows,cols)),shape=(3*n,3*n)).tocsr()

def aggregation(complex,*,dofs=3,max_groups=64):
    """Orthonormal piecewise-constant coarse columns from a tree frontier."""
    if max_groups<1 or dofs<1:raise ValueError("invalid aggregation dimensions")
    nodes=[complex.root]
    while True:
        candidates=[(len(c.sites),i) for i,c in enumerate(nodes) if c.children and len(nodes)+len(c.children)-1<=max_groups]
        if not candidates:break
        _,i=max(candidates);c=nodes.pop(i);nodes[i:i]=list(c.children)
    rr=[];cc=[];vv=[]
    for g,c in enumerate(nodes):
        for i in c.sites:
            for d in range(dofs):
                rr.append(i*dofs+d);cc.append(g*dofs+d);vv.append(1/np.sqrt(len(c.sites)))
    return sp.coo_matrix((vv,(rr,cc)),shape=(complex.natoms*dofs,len(nodes)*dofs)).tocsr()

class HierarchicalResponse:
    def __init__(self,K,*,mass=None,damping=None,coarse=None,diagonal=None,max_coarse=512):
        self.K=aslinearoperator(K);n=self.K.shape[0]
        if self.K.shape!=(n,n) or n<1:raise ValueError("square operator required")
        self.n=n
        self.mass=np.ones(n) if mass is None else np.asarray(mass,dtype=float)
        self.damping=np.zeros(n) if damping is None else np.asarray(damping,dtype=float)
        if self.mass.shape!=(n,) or self.damping.shape!=(n,) or (self.mass<=0).any() or (self.damping<0).any() or not np.isfinite(self.mass).all() or not np.isfinite(self.damping).all():raise ValueError("invalid response coefficients")
        self.diag=np.asarray(diagonal if diagonal is not None else K.diagonal() if hasattr(K,"diagonal") else np.ones(n))
        if self.diag.shape!=(n,) or not np.isfinite(self.diag).all():raise ValueError("invalid diagonal")
        self.P=None if coarse is None else sp.csr_matrix(coarse)
        if self.P is not None and (self.P.shape[0]!=n or self.P.shape[1]>max_coarse):raise ValueError("invalid coarse space")
    def operator(self,omega=0.,shift=0.):
        d=shift-omega**2*self.mass+1j*omega*self.damping
        return LinearOperator((self.n,self.n),matvec=lambda x:self.K@x+d*x,dtype=np.complex128),d
    def solve(self,B,*,omega=0.,shift=0.,rtol=1e-9,maxiter=300):
        if not np.isfinite([omega,shift,rtol]).all() or rtol<=0 or maxiter<1:raise ValueError("invalid solve controls")
        A,d=self.operator(omega,shift)
        diag=self.diag+d;scale=max(1.,float(np.abs(diag).max()))
        safe=np.where(np.abs(diag)>1e-12*scale,diag,scale)
        P=self.P;C=None
        if P is not None:
            AP=np.column_stack([A@P[:,i].toarray().ravel() for i in range(P.shape[1])])
            C=P.conj().T@AP
            # Coarse pseudo-inverse is a preconditioner, not a replacement
            # for the original operator or an alteration of its nullspace.
            C=np.linalg.pinv(C,rcond=1e-12)
        def pre(v):
            y=v/safe
            if P is not None:y=y+P@(C@(P.conj().T@(v-A@y)))
            return y
        M=LinearOperator(A.shape,matvec=pre,dtype=np.complex128)
        B=np.asarray(B,dtype=complex);single=B.ndim==1
        if single:B=B[:,None]
        if B.ndim!=2 or B.shape[0]!=self.n or not np.isfinite(B).all():raise ValueError("invalid sources")
        out=[];res=[];its=[]
        for b in B.T:
            hist=[]
            x,info=gmres(A,b,M=M,rtol=rtol,atol=0.,maxiter=maxiter,callback=hist.append,callback_type="pr_norm")
            err=float(np.linalg.norm(A@x-b)/max(np.linalg.norm(b),1e-30))
            if info or err>max(10*rtol,1e-12):raise RuntimeError(f"response failed: info={info}, residual={err}")
            out.append(x);res.append(err);its.append(len(hist))
        X=np.column_stack(out)
        return ResponseResult(X[:,0] if single else X,tuple(res),tuple(its))
    def susceptibility(self,sources,observables=None,**kwargs):
        B=np.asarray(sources);A=B if observables is None else np.asarray(observables)
        result=self.solve(B,**kwargs)
        return A.conj().T@result.action,result


def nonlinear_response(response,sources,vertices,*,frequencies=None,shift=0.,rtol=1e-9,max_order=6):
    """Mixed response derivatives for A x + sum V_k(x^k)/k! = source.

    vertices[k] is a symmetric k-linear map returning a source vector.
    Recurrence sums set partitions of labelled source indices; frequency
    for each subset is the sum of input frequencies. No dense response
    tensor is constructed; cost grows combinatorially with requested order.
    """
    from itertools import combinations
    from .global_cumulants import set_partitions
    B=tuple(np.asarray(b,dtype=complex) for b in sources);n=len(B)
    if not 1<=n<=max_order or any(b.shape!=(response.n,) for b in B):raise ValueError("invalid source order/shape")
    w=[0.]*n if frequencies is None else list(frequencies)
    if len(w)!=n or not np.isfinite(w).all():raise ValueError("invalid frequencies")
    out={};reports={}
    for k in range(1,n+1):
        for s in combinations(range(n),k):
            if k==1:b=B[s[0]]
            else:
                b=np.zeros(response.n,dtype=complex)
                for p in set_partitions(s):
                    if len(p)<2 or len(p) not in vertices:continue
                    v=np.asarray(vertices[len(p)](*(out[tuple(sorted(t))] for t in p)),dtype=complex)
                    if v.shape!=b.shape or not np.isfinite(v).all():raise ValueError("invalid nonlinear vertex")
                    b=b-v
            ans=response.solve(b,omega=sum(w[i] for i in s),shift=shift,rtol=rtol)
            out[s]=ans.action;reports[s]=ans
    return out,reports


# Native topology-conditioned response preconditioning.
from .hierarchical_partition import correlation_hierarchy

def topology_response(K,affinity,sources,*,dofs=1,max_groups=64,vertices=None,frequencies=None,
                  mass=None,damping=None,shift=0.,rtol=1e-9):
    """Full-operator residual remains checked; hierarchy only preconditions."""
    hierarchy=correlation_hierarchy(affinity)
    coarse=aggregation(hierarchy,dofs=dofs,max_groups=max_groups)
    solver=HierarchicalResponse(K,mass=mass,damping=damping,coarse=coarse)
    if vertices is None:
        return solver.solve(sources,shift=shift,rtol=rtol)
    return nonlinear_response(solver,sources,vertices,frequencies=frequencies,shift=shift,rtol=rtol)


def hodge_response(response,hodge,sources,*,omega=0.,shift=0.,rtol=1e-9,tol=1e-9):
    """Resolve full physical Green action into Hodge source/output sectors.

    response.K and sources are expressed in Hodge-whitened coordinates.
    Neither stiffness nor damping is assumed to commute with projections.
    All three projected sources are solved against the ORIGINAL operator.
    Returned blocks are actions, not a dense inverse; includes residuals.
    """
    from .complex import HodgeOperator
    if not isinstance(response,HierarchicalResponse) or not isinstance(hodge,HodgeOperator) or response.n!=hodge.n:raise ValueError("compatible validated Hodge and response required")
    B=np.asarray(sources,dtype=complex)
    if B.ndim not in (1,2) or B.shape[0]!=response.n or not np.isfinite(B).all():raise ValueError("invalid source")
    basis=hodge.bases(tol=tol)
    project=lambda Q,X:Q@(Q.T@X)
    blocks={};reports={}
    for b,Q in basis.items():
        s=project(Q,B)
        r=response.solve(s,omega=omega,shift=shift,rtol=rtol)
        reports[b]=r
        for a,U in basis.items():blocks[a,b]=project(U,r.action)
    full=response.solve(B,omega=omega,shift=shift,rtol=rtol)
    total=sum(blocks.values(),np.zeros_like(full.action))
    error=float(np.linalg.norm(total-full.action)/max(1e-30,np.linalg.norm(full.action)))
    if error>max(tol*10,rtol*100):raise RuntimeError("Hodge response reconstruction failed")
    return dict(action=full.action,blocks=blocks,responses=reports,full=full,reconstruction_error=error)


def matrix_free_hodge_response(response,hodge,sources,*,omega=0.,shift=0.,rtol=1e-9):
    """Physical response in ORIGINAL chain coordinates, no projector basis.
    K, mass and damping act on original-coordinate vectors (not dual loads).
    """
    from .complex import MatrixFreeHodge
    if not isinstance(hodge,MatrixFreeHodge) or response.n!=hodge.n:raise ValueError("incompatible Hodge response")
    B=np.asarray(sources,dtype=complex);parts=hodge.decompose(B)
    blocks={};reports={}
    for b,s in parts.items():
        r=response.solve(s,omega=omega,shift=shift,rtol=rtol);reports[b]=r
        for a,v in hodge.decompose(r.action).items():blocks[a,b]=v
    full=response.solve(B,omega=omega,shift=shift,rtol=rtol)
    err=float(np.linalg.norm(sum(blocks.values(),np.zeros_like(full.action))-full.action)/max(1e-30,np.linalg.norm(full.action)))
    if err>max(100*rtol,100*hodge.rtol):raise RuntimeError("matrix-free sector reconstruction failed")
    return dict(action=full.action,blocks=blocks,responses=reports,full=full,reconstruction_error=err)
