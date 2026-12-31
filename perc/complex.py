"""Arbitrary-order couplings and their separate simplicial closure."""

from dataclasses import dataclass
from itertools import combinations
from math import exp, inf, isfinite

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class Coupling:
    """A physical subset, coefficient and optional independent excess response."""

    sites: tuple[int, ...]
    energy: float
    excess_response: float = 0.0

    def __post_init__(self):
        if not self.sites or tuple(sorted(set(self.sites))) != self.sites:
            raise ValueError("sites must be a nonempty sorted tuple of distinct IDs")
        if not isfinite(self.energy) or not isfinite(self.excess_response):
            raise ValueError("coupling weights must be finite")


def binary_couplings(energies, sites):
    """Return all Möbius coefficients, including the empty baseline.

    energies[mask] is G with bits set for active sites, relative to the
    reference encoded by all zero bits. Uses O(n 2**n) time and O(2**n) space.
    """
    sites = tuple(sites)
    values = np.array(energies, dtype=float, copy=True)
    if len(set(sites)) != len(sites) or values.shape != (1 << len(sites),):
        raise ValueError("expected distinct site IDs and one energy per bit mask")
    if not np.isfinite(values).all():
        raise ValueError("energies must be finite")
    for index in range(len(sites)):
        blocks = values.reshape(-1, 2, 1 << index)
        blocks[:, 1, :] -= blocks[:, 0, :]
    return {
        tuple(sorted(site for index, site in enumerate(sites) if mask & (1 << index))):
        float(value)
        for mask, value in enumerate(values)
    }


def screened_coulomb(q1, q2, distance, permittivity, kappa=0.0):
    """Pair energy in consistent units with absolute permittivity."""
    if distance <= 0 or permittivity <= 0 or kappa < 0:
        raise ValueError("require positive distance and permittivity, and nonnegative kappa")
    return q1 * q2 * exp(-kappa * distance) / (4 * np.pi * permittivity * distance)


class PERC:
    """Persistent Energetic Response Complex of arbitrary-order couplings."""

    def __init__(self, sites, couplings):
        self.sites = tuple(sorted(set(sites)))
        self.couplings = tuple(couplings)
        known = set(self.sites)
        if any(not known.issuperset(c.sites) for c in self.couplings):
            raise ValueError("coupling contains unknown sites")
        if len({c.sites for c in self.couplings}) != len(self.couplings):
            raise ValueError("expected at most one coupling per subset")

    def adaptive_support(self, min_energy=0.0, min_response=0.0, **options):
        """Return the adaptive interaction complex in contiguous site indices.

        self.sites defines the reversible external-ID to internal-index map.
        Physical active cells remain distinct from required closure faces.
        """
        from .adaptive_complex import AdaptiveComplex
        index={site:i for i,site in enumerate(self.sites)}
        return AdaptiveComplex.build(len(index),
            [tuple(index[i] for i in c.sites) for c in self.active(min_energy,min_response)],**options)

    def active(self, min_energy=0.0, min_response=0.0):
        """Select physical cells by two magnitude thresholds."""
        return tuple(
            c for c in self.couplings
            if abs(c.energy) >= min_energy and abs(c.excess_response) >= min_response
        )

    def closure(self, min_energy=0.0, min_response=0.0, *, max_rank=None):
        """Return deterministic cells by rank. max_rank computes a skeleton."""
        if max_rank is not None and max_rank < 0:
            raise ValueError("max_rank must be nonnegative")
        cells = {0: {(site,) for site in self.sites}}
        for coupling in self.active(min_energy, min_response):
            size = len(coupling.sites)
            if max_rank is not None:
                size = min(size, max_rank + 1)
            for count in range(2, size + 1):
                cells.setdefault(count - 1, set()).update(combinations(coupling.sites, count))
        return {rank: tuple(sorted(group)) for rank, group in sorted(cells.items())}

    def chain_complex(self,min_energy=0.,min_response=0.,*,max_rank=None):
        return ChainComplex.simplicial(self.closure(min_energy,min_response,max_rank=max_rank))

    def incidence(self,p,q,*,min_energy=0.,min_response=0.,closed=False,**options):
        """Physical incidence; closure is opt-in and does not activate faces."""
        from .hierarchical_incidence import generalized_incidence
        if not 0<=p<=q:raise ValueError("invalid incidence ranks")
        if closed:cells=self.closure(min_energy,min_response,max_rank=q)
        else:
            active={c.sites for c in self.active(min_energy,min_response)}|{(i,) for i in self.sites}
            cells={k:tuple(sorted(c for c in active if len(c)==k+1)) for k in (p,q)}
        return generalized_incidence(cells.get(p,()),cells.get(q,()),**options)

    def embedded(self,min_energy=0.,min_response=0.,**options):
        active={c.sites for c in self.active(min_energy,min_response)}|{(i,) for i in self.sites}
        return embedded_chains(active,self.chain_complex(min_energy,min_response),**options)

    def membership(self, min_energy=0.0, min_response=0.0):
        """Return physical cells and a [physical cell, site] sparse incidence map."""
        selected = self.active(min_energy, min_response)
        index = {site: position for position, site in enumerate(self.sites)}
        rows, cols = [], []
        for row, coupling in enumerate(selected):
            for site in coupling.sites:
                rows.append(row)
                cols.append(index[site])
        matrix = sparse.coo_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(len(selected), len(self.sites)),
        )
        return selected, matrix

    def persistence(self, min_response=0.0, *, max_rank):
        """Reduce a scalar superlevel filtration over F2 on a bounded skeleton.

        Return (dimension, birth, death) tuples in descending energy threshold
        units. Isolated vertices enter at +inf. A death of None represents
        survival in the specified skeleton. Zero-length intervals are omitted.
        """
        if max_rank < 0:
            raise ValueError("max_rank must be nonnegative")
        scores = {(site,): inf for site in self.sites}
        for coupling in self.active(min_response=min_response):
            weight = abs(coupling.energy)
            for count in range(2, min(len(coupling.sites), max_rank + 1) + 1):
                for face in combinations(coupling.sites, count):
                    scores[face] = max(scores.get(face, 0.0), weight)
        cells = sorted(scores, key=lambda cell: (-scores[cell], len(cell), cell))
        index = {cell: i for i, cell in enumerate(cells)}
        pivots, births, intervals = {}, set(), []
        for position, cell in enumerate(cells):
            column = {
                index[cell[:j] + cell[j + 1:]] for j in range(len(cell))
            } if len(cell) > 1 else set()
            while column:
                pivot = max(column)
                if pivot not in pivots:
                    break
                column ^= pivots[pivot]
            if column:
                pivots[pivot] = column
                births.remove(pivot)
                birth_cell = cells[pivot]
                if scores[birth_cell] > scores[cell]:
                    intervals.append((len(birth_cell) - 1, scores[birth_cell], scores[cell]))
            else:
                births.add(position)
        intervals.extend((len(cells[i]) - 1, scores[cells[i]], None) for i in sorted(births))
        return tuple(intervals)

    @staticmethod
    def boundary(cells, rank):
        """Sparse integer boundary using increasing site IDs as orientation."""
        if rank < 0:
            raise ValueError("rank must be nonnegative")
        lower = {cell: i for i, cell in enumerate(cells.get(rank - 1, ()))}
        upper = cells.get(rank, ())
        rows, cols, signs = [], [], []
        if rank:
            for col, cell in enumerate(upper):
                for position in range(len(cell)):
                    rows.append(lower[cell[:position] + cell[position + 1:]])
                    cols.append(col)
                    signs.append((-1) ** position)
        return sparse.csr_matrix(
            (signs, (rows, cols)), shape=(len(lower), len(upper)), dtype=np.int64,
        )

    @classmethod
    def hodge(cls, cells, rank, metrics=None):
        """Weighted Hodge matrix in orthonormalized cochain coordinates."""
        chain=ChainComplex.simplicial(cells)
        if not 0<=rank<=chain.max_rank:raise ValueError('invalid Hodge rank')
        metrics = {} if metrics is None else metrics

        def normalized_boundary(k):
            boundary = chain.boundary(k)
            rows, cols = boundary.shape
            low = np.asarray(metrics.get(k - 1, np.ones(rows)), dtype=float)
            high = np.asarray(metrics.get(k, np.ones(cols)), dtype=float)
            if (low.shape != (rows,) or high.shape != (cols,)
                    or not np.isfinite(low).all() or not np.isfinite(high).all()
                    or np.any(low <= 0) or np.any(high <= 0)):
                raise ValueError("expected positive finite diagonal metrics")
            return boundary.multiply(np.sqrt(low)[:, None]).multiply(1 / np.sqrt(high))

        down, up = normalized_boundary(rank), normalized_boundary(rank + 1)
        return (down.T @ down + up @ up.T).tocsr()


# Validated topology is distinct from arbitrary physical incidence.
def chain_defect(left,right):
    """Absolute and relative Frobenius norm of a candidate composition."""
    A=sparse.csr_matrix(left);B=sparse.csr_matrix(right)
    if A.shape[1]!=B.shape[0]:raise ValueError("incompatible chain spaces")
    C=A@B;C.eliminate_zeros()
    norm=lambda M:float(sparse.linalg.norm(M))
    value=norm(C);scale=norm(A)*norm(B)
    return dict(absolute=value,relative=value/scale if scale else 0.,nonzeros=C.nnz)

class ChainComplex:
    """Finite real chain complex with validated, oriented degree -1 maps.

    dims[k] is dim C_k; boundaries[k] maps C_k to C_(k-1).
    All integer inputs are checked exactly using integer products (bounded
    by int64 arithmetic); floating inputs use relative and absolute tolerance.
    No generalized incidence is implicitly promoted to a boundary.
    """
    def __init__(self,dims,boundaries,*,atol=1e-10,rtol=1e-10,labels=None):
        dims=tuple(dims)
        self.dims=tuple(int(n) for n in dims)
        if not self.dims or any(n<0 for n in self.dims) or any(int(n)!=n for n in dims) or not all(isfinite(t) and t>=0 for t in (atol,rtol)):
            raise ValueError("invalid chain dimensions/tolerance")
        self.atol=atol;self.rtol=rtol;self.labels=None if labels is None else tuple(tuple(x) for x in labels)
        if self.labels is not None and (len(self.labels)!=len(self.dims) or any(len(x)!=n for x,n in zip(self.labels,self.dims))):raise ValueError("label count mismatch")
        if set(boundaries)!=set(range(1,len(self.dims))):raise ValueError("one boundary for every positive rank required")
        self._B={}
        for k,A in boundaries.items():
            B=sparse.csr_matrix(A,copy=True);B.sum_duplicates();B.eliminate_zeros()
            if B.shape!=(self.dims[k-1],self.dims[k]) or not np.isfinite(B.data).all() or np.iscomplexobj(B.data):
                raise ValueError("invalid real boundary")
            B=B.astype(np.int64 if B.dtype.kind in "biu" else np.float64)
            self._B[k]=B
        self.validate()
    @property
    def max_rank(self):return len(self.dims)-1
    def dim(self,k):return self.dims[k] if 0<=k<len(self.dims) else 0
    def boundary(self,k):
        if not 0<=k<=len(self.dims):raise ValueError("invalid rank")
        return self._B[k].copy() if k in self._B else sparse.csr_matrix((self.dim(k-1),self.dim(k)),dtype=np.int64)
    def validate(self):
        reports={}
        for k in range(1,self.max_rank):
            A,B=self._B[k],self._B[k+1]
            if A.dtype.kind in "iu" and B.dtype.kind in "iu":
                # Guard against integer overflow before trusting exact cancellation.
                bound=int(A.shape[1])*int(np.abs(A.data.astype(object)).max() if A.nnz else 0)*int(np.abs(B.data.astype(object)).max() if B.nnz else 0)
                if bound>np.iinfo(np.int64).max:raise ValueError("integer chain product may overflow")
                d=chain_defect(A,B);ok=d["nonzeros"]==0
            else:
                d=chain_defect(A,B);ok=d["absolute"]<=self.atol+self.rtol*float(sparse.linalg.norm(A))*float(sparse.linalg.norm(B))
            reports[k]=d
            if not ok:raise ValueError(f"chain condition failed at rank {k}: {d}")
        return reports
    @classmethod
    def simplicial(cls,cells,**options):
        if not cells or any(not isinstance(k,int) or k<0 for k in cells):raise ValueError("invalid graded cells")
        labels=tuple(tuple(tuple(c) for c in cells.get(k,())) for k in range(max(cells)+1))
        for k,group in enumerate(labels):
            if len(set(group))!=len(group) or any(len(c)!=k+1 or tuple(sorted(set(c)))!=c for c in group):raise ValueError("canonical distinct simplices required")
            if k:
                lower=set(labels[k-1])
                if any(c[:i]+c[i+1:] not in lower for c in group for i in range(len(c))):raise ValueError("missing simplex face")
        B={k:PERC.boundary(dict(enumerate(labels)),k) for k in range(1,len(labels))}
        return cls(tuple(map(len,labels)),B,labels=labels,**options)
    def betti(self,*,tol=1e-9,max_dense=2048):
        """Bounded numerical real homology; not integer torsion."""
        if not isfinite(tol) or tol<=0:raise ValueError("positive rank tolerance required")
        if max(self.dims)>max_dense:raise ValueError("dense rank budget exceeded")
        def rank(A):
            return int(np.linalg.matrix_rank(A.toarray(),tol=tol)) if min(A.shape) else 0
        r=[rank(self.boundary(k)) for k in range(len(self.dims)+1)]
        return tuple(n-r[k]-r[k+1] for k,n in enumerate(self.dims))

def embedded_chains(active,ambient,*,kind="infimum",tol=1e-9,max_dense=2048):
    """Real embedded hypergraph chains and orthonormal ambient inclusions.

    active contains original hyperedges, not closure-only faces. Ambient
    is a labelled simplicial ChainComplex. Dense basis reference, bounded.
    """
    from scipy.linalg import null_space,orth
    if not isinstance(ambient,ChainComplex) or ambient.labels is None or kind not in ("infimum","supremum") or not 0<tol<1 or max(ambient.dims)>max_dense:
        raise ValueError("invalid embedded chain controls")
    active={tuple(c) for c in active}
    if not active.issubset({c for group in ambient.labels for c in group}):raise ValueError("active cell outside ambient")
    ix=[np.array([i for i,c in enumerate(g) if c in active],dtype=int) for g in ambient.labels]
    basis=[]
    for k,n in enumerate(ambient.dims):
        S=np.eye(n)[:,ix[k]]
        if kind=="infimum" and k:
            missing=np.setdiff1d(np.arange(ambient.dim(k-1)),ix[k-1])
            A=(ambient.boundary(k)@S)[missing]
            Z=null_space(A,rcond=tol) if A.shape[0] and A.shape[1] else np.eye(S.shape[1])
            Q=S@Z
        elif kind=="supremum":
            U=ambient.boundary(k+1)[:,ix[k+1]].toarray() if k<ambient.max_rank else np.zeros((n,0))
            Q=orth(np.column_stack((S,U)),rcond=tol) if n and S.shape[1]+U.shape[1] else np.zeros((n,0))
        else:Q=S
        basis.append(Q)
    B={}
    for k in range(1,len(basis)):
        A=ambient.boundary(k)@basis[k];B[k]=basis[k-1].T@A
        if np.linalg.norm(A-basis[k-1]@B[k])>tol*max(1.,np.linalg.norm(A)):raise RuntimeError("embedded boundary not closed")
    return ChainComplex([q.shape[1] for q in basis],B,atol=tol,rtol=tol),tuple(basis)

class CellMetric:
    """SPD inner product, diagonal or bounded dense/block-sparse reference.

    Sparse non-diagonal inputs are accepted with a dense Cholesky size cap.
    Diagonal metrics never materialize a dense matrix. C.T C = G.
    """
    def __init__(self,value,n,*,max_dense=2048):
        import scipy.linalg as la
        if sparse.issparse(value):
            A=value.tocsr()
            if A.shape!=(n,n):raise ValueError("metric shape mismatch")
            d=A.diagonal();off=A-sparse.diags(d,shape=A.shape);off.eliminate_zeros()
            if not off.nnz:value=d
            elif n>max_dense:raise ValueError("non-diagonal metric factorization cap exceeded")
            else:value=A.toarray()
        a=np.asarray(value)
        if np.iscomplexobj(a) or not np.isfinite(a).all():raise ValueError("finite real metric required")
        a=a.astype(float);self.n=n
        if a.shape==(n,):
            if np.any(a<=0):raise ValueError("positive diagonal required")
            self.diagonal=a.copy();self.C=np.sqrt(a)
        elif a.shape==(n,n) and n<=max_dense and np.allclose(a,a.T,rtol=1e-12,atol=1e-12):
            self.diagonal=None
            try:self.C=la.cholesky((a+a.T)/2,lower=False)
            except la.LinAlgError as exc:raise ValueError("SPD metric required") from exc
        else:raise ValueError("invalid or oversized metric")
    def whiten(self,x,*,transpose=False,inverse=False):
        import scipy.linalg as la
        x=np.asarray(x)
        if x.ndim not in (1,2) or x.shape[0]!=self.n:raise ValueError("metric vector shape mismatch")
        if self.diagonal is not None:
            d=self.C.reshape((-1,)+(1,)*(x.ndim-1))
            return x/d if inverse else x*d
        C=self.C.T if transpose else self.C
        return la.solve_triangular(C,x,lower=transpose) if inverse else C@x
    def apply(self,x):
        return self.whiten(self.whiten(x),transpose=True)
    def solve(self,x):
        return self.whiten(self.whiten(x,transpose=True,inverse=True),inverse=True)

class HodgeOperator:
    """Weighted Hodge in orthonormalized coordinates, matrix-free action.

    Q_k = C_(k-1) B_k C_k^-1, L_k = Q_k.T Q_k + Q_(k+1) Q_(k+1).T.
    Original coordinates use x = C_k^-1 y. Only validated ChainComplex
    instances accepted. No dense Laplacian is formed by apply/operator.
    """
    def __init__(self,chain,rank,metrics=None,*,max_dense=2048):
        if not isinstance(chain,ChainComplex) or not 0<=rank<=chain.max_rank:raise ValueError("validated chain and rank required")
        chain.validate();self.chain=chain;self.rank=rank;self.n=chain.dim(rank);self.max_dense=max_dense
        metrics={} if metrics is None else metrics
        if set(metrics)-set(range(len(chain.dims))):raise ValueError("unknown metric rank")
        self.metrics={k:CellMetric(metrics.get(k,np.ones(chain.dim(k))),chain.dim(k),max_dense=max_dense) for k in (rank-1,rank,rank+1)}
        self.down=chain.boundary(rank);self.up=chain.boundary(rank+1)
    def _q(self,k,B,x,adjoint=False):
        lo,hi=self.metrics[k-1],self.metrics[k]
        if adjoint:return hi.whiten(B.T@lo.whiten(x,transpose=True),transpose=True,inverse=True)
        return lo.whiten(B@hi.whiten(x,inverse=True))
    def apply(self,x):
        k=self.rank;x=np.asarray(x)
        return self._q(k,self.down,self._q(k,self.down,x),True)+self._q(k+1,self.up,self._q(k+1,self.up,x,True))
    def operator(self):
        return sparse.linalg.LinearOperator((self.n,self.n),matvec=self.apply,matmat=self.apply,rmatvec=self.apply,dtype=np.float64)
    def adjoint(self,k,x):
        """Metric adjoint B_k* in original coordinates, adjacent ranks only."""
        if k not in (self.rank,self.rank+1):raise ValueError("adjoint outside operator ranks")
        return self.metrics[k].solve(self.chain.boundary(k).T@self.metrics[k-1].apply(x))
    def bases(self,*,tol=1e-9):
        """Bounded SVD reference bases in whitened coordinates."""
        from scipy.linalg import orth,null_space
        if max(self.chain.dim(k) for k in (self.rank-1,self.rank,self.rank+1))>self.max_dense or not 0<tol<1:raise ValueError("projection budget/tolerance")
        k=self.rank
        exact=self._q(k,self.down,np.eye(self.n)).T
        coexact=self._q(k+1,self.up,np.eye(self.chain.dim(k+1)))
        Q=lambda A:orth(A,rcond=tol) if min(A.shape) else np.zeros((self.n,0))
        E,C=Q(exact),Q(coexact)
        if np.linalg.norm(E.T@C)>tol*max(1.,np.sqrt(self.n)):raise RuntimeError("Hodge subspaces not orthogonal")
        U=np.column_stack((E,C));H=null_space(U.T,rcond=tol) if U.shape[1] else np.eye(self.n)
        return {"exact":E,"coexact":C,"harmonic":H}
    def decompose(self,x,*,tol=1e-9):
        """Return original-coordinate exact/coexact/harmonic cochains."""
        M=self.metrics[self.rank];y=M.whiten(x)
        return {k:M.whiten(Q@(Q.T@y),inverse=True) for k,Q in self.bases(tol=tol).items()}


class OperatorMetric:
    """Real SPD metric action with audited iterative inverse, no square root.

    Sparse symmetric strictly diagonally dominant matrices are certified by
    Gershgorin. Otherwise a positive lower_bound is a caller-supplied
    certificate, not inferred from successful CG or sampled vectors.
    """
    def __init__(self,value,*,lower_bound=None,rtol=1e-11,maxiter=2000):
        from scipy.sparse.linalg import aslinearoperator
        if not 0<rtol<1 or maxiter<1:raise ValueError("invalid metric solve controls")
        if sparse.issparse(value):
            if np.iscomplexobj(value.data):raise ValueError('real metric required')
            A=sparse.csr_matrix(value,dtype=float,copy=True)
            if not np.isfinite(A.data).all() or A.shape[0]!=A.shape[1]:raise ValueError("invalid metric")
            defect=A-A.T
            if sparse.linalg.norm(defect)>1e-12*max(1.,sparse.linalg.norm(A)):raise ValueError("metric not symmetric")
            A=(A+A.T)*.5
            d=A.diagonal()
            g=float(np.min(2*d-np.asarray(abs(A).sum(axis=1)).ravel())) if len(d) else 1.
            self.lower_bound=g if lower_bound is None else float(lower_bound)
            self.certificate="Gershgorin" if lower_bound is None else "caller certificate"
            self._diagonal=d
        else:
            A=value
            if lower_bound is None:raise ValueError("operator metric requires explicit SPD certificate")
            self.lower_bound=float(lower_bound);self.certificate="caller certificate";self._diagonal=None
        self.A=aslinearoperator(A);self.n=self.A.shape[0]
        if self.A.shape!=(self.n,self.n) or not isfinite(self.lower_bound) or self.lower_bound<=0 or np.issubdtype(self.A.dtype,np.complexfloating):raise ValueError("positive real SPD metric certificate required")
        self.rtol=rtol;self.maxiter=maxiter
    def apply(self,x):
        x=np.asarray(x)
        if x.ndim not in (1,2) or x.shape[0]!=self.n or not np.isfinite(x).all():raise ValueError("metric vector mismatch")
        y=self.A@x
        if not np.isfinite(y).all():raise RuntimeError("nonfinite metric action")
        return y
    def solve(self,x):
        from scipy.sparse.linalg import cg,LinearOperator
        x=np.asarray(x)
        if x.ndim==2:return np.column_stack([self.solve(v) for v in x.T]) if x.shape[1] else x.copy()
        if x.shape!=(self.n,) or not np.isfinite(x).all():raise ValueError("metric vector mismatch")
        if np.iscomplexobj(x):return self.solve(x.real)+1j*self.solve(x.imag)
        if not self.n or not np.any(x):return np.zeros_like(x,dtype=float)
        M=None
        if self._diagonal is not None and np.all(self._diagonal>0):
            M=LinearOperator(self.A.shape,matvec=lambda v:v/self._diagonal,dtype=float)
        y,info=cg(self.A,x,rtol=self.rtol,atol=0.,maxiter=self.maxiter,M=M)
        residual=np.linalg.norm(self.apply(y)-x)/max(np.linalg.norm(x),1e-30)
        if info or not isfinite(residual) or residual>max(10*self.rtol,1e-13):raise RuntimeError("metric solve failed residual audit")
        return y

class MatrixFreeHodge:
    """Original-coordinate metric Hodge and orthogonal projections.

    Exact=im G^-1 B_down.T; coexact=im B_up. No dense basis, inverse,
    or metric square root. Iterative singular compatible normal equations
    are audited against the original projection constraints.
    """
    def __init__(self,chain,rank,metrics=None,*,rtol=1e-9,maxiter=3000):
        if not isinstance(chain,ChainComplex) or not 0<=rank<=chain.max_rank or not 0<rtol<1 or maxiter<1:raise ValueError("invalid Hodge controls")
        chain.validate();self.chain=chain;self.rank=rank;self.n=chain.dim(rank);self.rtol=rtol;self.maxiter=maxiter
        metrics={} if metrics is None else metrics
        if set(metrics)-set(range(len(chain.dims))):raise ValueError("unknown metric rank")
        self.metrics={}
        for k in (rank-1,rank,rank+1):
            n=chain.dim(k);v=metrics.get(k,np.ones(n))
            if isinstance(v,(CellMetric,OperatorMetric)):M=v
            elif sparse.issparse(v):M=OperatorMetric(v,rtol=min(rtol*.01,1e-11),maxiter=maxiter)
            else:M=CellMetric(v,n)
            if M.n!=n:raise ValueError("metric dimension mismatch")
            self.metrics[k]=M
        self.down=chain.boundary(rank).astype(float);self.up=chain.boundary(rank+1).astype(float)
    def apply(self,x):
        k=self.rank;G=self.metrics[k]
        return G.solve(self.down.T@self.metrics[k-1].apply(self.down@x))+self.up@self.metrics[k+1].solve(self.up.T@G.apply(x))
    def decompose(self,x):
        from scipy.sparse.linalg import LinearOperator,minres,cg
        x=np.asarray(x)
        if x.ndim==2:
            if x.shape[0]!=self.n:raise ValueError("source dimension mismatch")
            parts=[self.decompose(v) for v in x.T]
            return {k:np.column_stack([p[k] for p in parts]) if parts else x.copy() for k in ("exact","coexact","harmonic")}
        if x.shape!=(self.n,) or not np.isfinite(x).all():raise ValueError("invalid source")
        if np.iscomplexobj(x):
            a=self.decompose(x.real);b=self.decompose(x.imag)
            return {k:a[k]+1j*b[k] for k in a}
        G=self.metrics[self.rank];B=self.down;U=self.up
        def solve(rhs,action):
            if not len(rhs) or not np.any(rhs):return np.zeros_like(rhs)
            A=LinearOperator((len(rhs),len(rhs)),matvec=action,dtype=float)
            y,info=minres(A,rhs,rtol=self.rtol*.01,maxiter=self.maxiter)
            err=np.linalg.norm(A@y-rhs)
            if info or not isfinite(err) or err>10*self.rtol*max(np.linalg.norm(rhs),1e-14):
                y,info=cg(A,rhs,rtol=self.rtol*.1,atol=0.,maxiter=self.maxiter)
                err=np.linalg.norm(A@y-rhs)
            if info or not isfinite(err) or err>10*self.rtol*max(np.linalg.norm(rhs),1e-14):raise RuntimeError("projection normal equation failed")
            return y
        exact=G.solve(B.T@solve(B@x,lambda y:B@G.solve(B.T@y)))
        coexact=U@solve(U.T@G.apply(x),lambda y:U.T@G.apply(U@y))
        harmonic=x-exact-coexact
        parts={"exact":exact,"coexact":coexact,"harmonic":harmonic}
        for A,rhs in ((B,B@harmonic),(U.T,U.T@G.apply(harmonic))):
            scale=max(1.,float(sparse.linalg.norm(A))*np.linalg.norm(x if A is B else G.apply(x)))
            if np.linalg.norm(rhs)>20*self.rtol*scale:raise RuntimeError("harmonic constraint failed")
        v=list(parts.values())
        for i in range(3):
            for j in range(i):
                if abs(v[i]@G.apply(v[j]))>20*self.rtol*max(1.,np.linalg.norm(v[i])*np.linalg.norm(G.apply(v[j]))):raise RuntimeError("metric orthogonality failed")
        return parts
