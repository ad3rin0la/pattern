"""Sparse immutable interaction support; closure is not operator activation."""
from dataclasses import dataclass
from itertools import combinations
from numbers import Integral

def canonical(cell):
    c=tuple(cell)
    if not c or any(not isinstance(i,Integral) or i<0 for i in c) or len(set(c))!=len(c):
        raise ValueError("nonempty distinct nonnegative site indices required")
    return tuple(sorted(int(i) for i in c))

def faces(cell):
    for k in range(1,len(cell)+1):
        yield from combinations(cell,k)

@dataclass(frozen=True)
class AdaptiveComplex:
    nsites: int
    active: frozenset
    closure: frozenset

    @classmethod
    def build(cls,nsites,cells=(),*,max_faces=100000):
        if not isinstance(nsites,Integral) or nsites<1 or max_faces<nsites:
            raise ValueError("invalid site count or closure budget")
        active=frozenset(canonical(c) for c in cells)|frozenset((i,) for i in range(nsites))
        if any(c[-1]>=nsites for c in active):
            raise ValueError("site outside complex")
        closure=set()
        for c in sorted(active,key=lambda x:(len(x),x)):
            if (1<<len(c))-1>max_faces:
                raise ValueError("cell exceeds closure budget")
            for s in faces(c):
                closure.add(s)
                if len(closure)>max_faces:
                    raise ValueError("closure budget exceeded")
        return cls(nsites,active,frozenset(closure))

    def refine(self,add=(),drop=(),**kwargs):
        return self.build(self.nsites,(self.active-{canonical(c) for c in drop})|{canonical(c) for c in add},**kwargs)

    def boundary(self,rank):
        """Oriented simplicial boundary, rank=dimension; sparse scipy matrix."""
        from scipy.sparse import coo_matrix
        if rank<1: raise ValueError("positive dimension required")
        rows=sorted(c for c in self.closure if len(c)==rank)
        cols=sorted(c for c in self.closure if len(c)==rank+1)
        lookup={c:i for i,c in enumerate(rows)}
        rr=[];cc=[];vv=[]
        for j,c in enumerate(cols):
            for k in range(len(c)):
                rr.append(lookup[c[:k]+c[k+1:]]);cc.append(j);vv.append((-1)**k)
        return coo_matrix((vv,(rr,cc)),shape=(len(rows),len(cols)),dtype=int).tocsr()

    def chain_complex(self,*,max_rank=None):
        """Validated closure, without activating any additional interactions."""
        from .complex import ChainComplex
        top=max(map(len,self.closure))-1 if max_rank is None else max_rank
        if top<0:raise ValueError("invalid skeleton rank")
        cells={k:tuple(sorted(c for c in self.closure if len(c)==k+1)) for k in range(top+1)}
        return ChainComplex.simplicial(cells)

    def embedded(self,**options):
        from .complex import embedded_chains
        return embedded_chains(self.active,self.chain_complex(),**options)

    def incidence(self,p,q,*,closed=False,**options):
        from .hierarchical_incidence import generalized_incidence
        if not 0<=p<=q:raise ValueError("invalid incidence ranks")
        cells=self.closure if closed else self.active
        return generalized_incidence(sorted(c for c in cells if len(c)==p+1),
                                     sorted(c for c in cells if len(c)==q+1),**options)
