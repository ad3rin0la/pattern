"""Arbitrary-order tensor trains from sparse entries or separable terms.

No dense full tensor construction. Capped TT-SVD rounding of incremental sums.
The sum of rounding errors bounds the Frobenius error of additive construction
up to numerical roundoff; no observable error is implied without a dual norm.
"""
from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class TensorTrain:
    cores: tuple

    def __post_init__(self):
        if not self.cores or self.cores[0].shape[0]!=1 or self.cores[-1].shape[-1]!=1:
            raise ValueError("open-boundary tensor train required")
        for i,a in enumerate(self.cores):
            if a.ndim!=3 or not torch.isfinite(a).all():
                raise ValueError("invalid TT core")
            if i and self.cores[i-1].shape[-1]!=a.shape[0]:
                raise ValueError("incompatible bonds")

    @property
    def shape(self): return tuple(a.shape[1] for a in self.cores)

    @property
    def parameters(self): return sum(a.numel() for a in self.cores)

    @classmethod
    def product(cls,vectors,coefficient=1.):
        a=[v.reshape(1,-1,1) for v in vectors];a[0]=a[0]*coefficient
        return cls(tuple(a))

    def add(self,other):
        if self.shape!=other.shape: raise ValueError("shape mismatch")
        if len(self.cores)==1: return TensorTrain((self.cores[0]+other.cores[0],))
        out=[]
        for i,(a,b) in enumerate(zip(self.cores,other.cores)):
            if i==0: c=torch.cat((a,b),dim=2)
            elif i==len(self.cores)-1: c=torch.cat((a,b),dim=0)
            else:
                c=a.new_zeros(a.shape[0]+b.shape[0],a.shape[1],a.shape[2]+b.shape[2])
                c[:a.shape[0],:,:a.shape[2]]=a;c[a.shape[0]:,:,a.shape[2]:]=b
            out.append(c)
        return TensorTrain(tuple(out))

    def round(self,max_rank=64,tolerance=1e-10):
        if max_rank<1 or tolerance<0: raise ValueError("invalid TT controls")
        cores=[a.clone() for a in self.cores]
        for i in range(len(cores)-1):
            a=cores[i];l,d,r=a.shape
            q,b=torch.linalg.qr(a.reshape(l*d,r),mode="reduced")
            cores[i]=q.reshape(l,d,-1)
            cores[i+1]=torch.einsum("ab,bpc->apc",b,cores[i+1])
        err=0.;budget=tolerance**2/max(1,len(cores)-1)
        for i in range(len(cores)-1,0,-1):
            a=cores[i];l,d,r=a.shape
            u,s,v=torch.linalg.svd(a.reshape(l,d*r),full_matrices=False)
            k=min(max_rank,len(s))
            while k>1 and float(s[k-1:].square().sum())<=budget:k-=1
            err+=float(s[k:].square().sum())
            cores[i]=v[:k].reshape(k,d,r)
            cores[i-1]=cores[i-1]@(u[:,:k]*s[:k])
        return TensorTrain(tuple(cores)),math.sqrt(err)

    def entry(self,indices):
        if len(indices)!=len(self.cores): raise ValueError("wrong number of indices")
        a=self.cores[0].new_ones(1,1)
        for i,c in zip(indices,self.cores):
            if not 0<=i<c.shape[1]: raise ValueError("index out of range")
            a=a@c[:,i,:]
        return a.squeeze()

    def contract(self,vectors):
        if len(vectors)!=len(self.cores): raise ValueError("wrong number of vectors")
        a=self.cores[0].new_ones(1,1)
        for v,c in zip(vectors,self.cores):
            a=a@torch.einsum("apb,p->ab",c,v)
        return a.squeeze()


def tt_from_products(terms,*,max_rank=64,tolerance=1e-10):
    value=None;err=0.
    for coefficient,vectors in terms:
        op=TensorTrain.product(vectors,coefficient)
        value,e=(op if value is None else value.add(op)).round(max_rank,tolerance)
        err+=e
    if value is None: raise ValueError("no terms")
    return value,err


def tt_from_sparse(shape,entries,*,max_rank=64,tolerance=1e-10,dtype=torch.float64):
    def terms():
        for indices,coefficient in entries:
            if len(indices)!=len(shape): raise ValueError("invalid entry")
            vectors=[]
            for d,i in zip(shape,indices):
                if not 0<=i<d: raise ValueError("index out of range")
                v=torch.zeros(d,dtype=dtype);v[i]=1;vectors.append(v)
            yield coefficient,vectors
    return tt_from_products(terms(),max_rank=max_rank,tolerance=tolerance)
