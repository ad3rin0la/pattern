"""Exact incidence topology plus continuous metric-weighted Hodge–Green solve."""
from dataclasses import dataclass
import torch
from ..adaptive_complex import AdaptiveComplex
from .exact import discover_dependencies


@dataclass(frozen=True)
class ArithmeticHodge:
    support: AdaptiveComplex

    def __post_init__(self):
        if not isinstance(self.support,AdaptiveComplex):
            raise TypeError("AdaptiveComplex required")
        if self.support != AdaptiveComplex.build(self.support.nsites,self.support.active,
                                                  max_faces=max(self.support.nsites,len(self.support.closure))):
            raise ValueError("invalid simplicial closure")
        for k in range(1,self.top):
            product=self.support.boundary(k)@self.support.boundary(k+1)
            product.eliminate_zeros()
            if product.nnz:
                raise ValueError("boundary of boundary must be exactly zero")

    @property
    def top(self):
        return max(map(len,self.support.closure))-1

    def cells(self,k):
        if not isinstance(k,int) or k<0:
            raise ValueError("nonnegative dimension required")
        return tuple(sorted(c for c in self.support.closure if len(c)==k+1))

    def boundary(self,k):
        """Integer CSR, from the existing oriented AdaptiveComplex."""
        return self.support.boundary(k)

    def betti(self,*,max_entries=100000):
        """Rational Betti numbers, not torsion or integral homology."""
        ranks=[0]
        for k in range(1,self.top+1):
            b=self.boundary(k).tocsc()
            if b.nnz>max_entries or b.shape[1]>max_entries:
                raise ValueError("Betti workspace exceeded")
            cols=[{int(i):int(v) for i,v in zip(b.indices[b.indptr[j]:b.indptr[j+1]],
                                              b.data[b.indptr[j]:b.indptr[j+1]])}
                  for j in range(b.shape[1])]
            ranks.append(discover_dependencies(cols,max_entries=max_entries).rank)
        ranks.append(0)
        return tuple(len(self.cells(k))-ranks[k]-ranks[k+1] for k in range(self.top+1))

    def _metric(self,k,metrics):
        if not isinstance(k,int) or not 0<=k<=self.top or len(metrics)!=self.top+1:
            raise ValueError("one metric per dimension required")
        like=metrics[k]
        for j,m in enumerate(metrics):
            if (not m.is_floating_point() or m.dtype!=like.dtype or m.device!=like.device
                    or m.shape!=(len(self.cells(j)),) or not torch.isfinite(m).all() or (m<=0).any()):
                raise ValueError("positive finite diagonal metric required")
        return like

    def laplacian_action(self,k,metrics,field):
        """Sparse incidence contractions with differentiable diagonal metrics.

        field is (number of k-cells,) or (number of k-cells, channels).
        Builds only COO boundaries, never a dense Laplacian.
        """
        like=self._metric(k,metrics)
        if (field.ndim not in (1,2) or field.shape[0]!=len(like)
                or field.dtype!=like.dtype or field.device!=like.device
                or not torch.isfinite(field).all()):
            raise ValueError("invalid cochain field")
        f=field[:,None] if field.ndim==1 else field
        out=f*0
        def D(j):
            a,b=metrics[j],metrics[j+1]
            coo=self.boundary(j+1).tocoo()
            i=torch.as_tensor(coo.col,dtype=torch.long,device=like.device)
            l=torch.as_tensor(coo.row,dtype=torch.long,device=like.device)
            v=torch.as_tensor(coo.data,dtype=like.dtype,device=like.device)
            v=v*b.sqrt()[i]/a.sqrt()[l]
            return torch.sparse_coo_tensor(torch.stack((i,l)),v,(len(b),len(a)),check_invariants=True).coalesce()
        if k>0:
            d=D(k-1)
            out=out+torch.sparse.mm(d,torch.sparse.mm(d.transpose(0,1),f))
        if k<self.top:
            d=D(k)
            out=out+torch.sparse.mm(d.transpose(0,1),torch.sparse.mm(d,f))
        return out[:,0] if field.ndim==1 else out

    def laplacian(self,k,metrics,*,max_elements=1000000):
        """Symmetric Hodge Laplacian on orthonormalized cochains.

        d_k=B_(k+1)^T, diagonal positive inner-product metric M_k.
        D_k=M_(k+1)^1/2 d_k M_k^-1/2, L=D_(k-1)D_(k-1)^T+D_k^T D_k.
        Return a bounded dense reference; topology remains sparse and exact.
        """
        like=self._metric(k,metrics)
        n=len(like)
        if n*n>max_elements:
            raise ValueError("dense Hodge workspace exceeded")
        def coboundary(j):
            a,b=metrics[j],metrics[j+1]
            if a.numel()*b.numel()>max_elements:
                raise ValueError("dense incidence workspace exceeded")
            d=torch.as_tensor(self.boundary(j+1).toarray().T,dtype=like.dtype,device=like.device)
            return b.sqrt()[:,None]*d/a.sqrt()[None,:]
        L=like.new_zeros(n,n)
        if k>0:
            D=coboundary(k-1)
            L=L+D@D.T
        if k<self.top:
            D=coboundary(k)
            L=L+D.T@D
        return L

    def green(self,k,metrics,*,rtol=1e-9,max_elements=1000000):
        """Topology-certified nullity with numerical pseudoinverse.

        The returned Green matrix acts in orthonormalized cochains. Near-zero
        non-harmonic modes are rejected, not silently discarded.
        """
        if not 0<rtol<1:
            raise ValueError("invalid spectral tolerance")
        L=self.laplacian(k,metrics,max_elements=max_elements)
        b=self.betti(max_entries=max_elements)[k]
        ev,V=torch.linalg.eigh(L)
        v=ev[b:]
        scale=max(float(ev[-1].detach()),1e-30)
        tol=max(rtol,32*torch.finfo(ev.dtype).eps)*scale
        if (b and bool((ev[:b].abs()>tol).any())) or (len(v) and bool((v<=tol).any())):
            raise ValueError("Hodge spectrum inconsistent with certified nullity")
        U=V[:,b:]
        return (U/v)@U.T if len(v) else L*0
