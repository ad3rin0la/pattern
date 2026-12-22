"""Exact invariant harmonic couplings on S^(d-1), with SU(2) spin channels.

Use homogeneous harmonic polynomials in Cartesian coordinates and normalized
sphere measure. Their exact Gram matrices and triple products are rational
in a rational polynomial frame; orthonormal frames can have algebraic entries.
"""
from functools import lru_cache
from fractions import Fraction
from math import prod
from itertools import combinations_with_replacement
from .exact import rational
import sympy as sp
from sympy.physics.wigner import clebsch_gordan


def _poly(coefficients):
    c = {tuple(p):rational(v) for p,v in coefficients.items() if rational(v)}
    if not c:
        raise ValueError("nonzero harmonic polynomial required")
    d = len(next(iter(c)))
    if d<2 or any(len(p)!=d or any(type(k) is not int or k<0 for k in p) for p in c):
        raise ValueError("invalid monomial multi-index")
    degrees={sum(p) for p in c}
    if len(degrees)!=1:
        raise ValueError("homogeneous polynomial required")
    lap={}
    for p,v in c.items():
        for i,k in enumerate(p):
            if k>=2:
                q=p[:i]+(k-2,)+p[i+1:]
                lap[q]=lap.get(q,0)+v*k*(k-1)
    if any(lap.values()):
        raise ValueError("polynomial must be harmonic")
    return c,d,degrees.pop()


@lru_cache(maxsize=8192)
def sphere_moment(p):
    """Normalized uniform-sphere moment of x^p, exact for integer p."""
    if len(p)<2 or any(type(k) is not int or k<0 for k in p):
        raise ValueError("invalid powers")
    if any(k%2 for k in p):
        return Fraction(0)
    n=sum(p)//2
    return Fraction(prod(prod(range(1,k,2)) for k in p),
                    prod(len(p)+2*j for j in range(n)))


def harmonic_pair(a,b):
    A,d,k=_poly(a);B,e,l=_poly(b)
    if d!=e:
        raise ValueError("sphere dimension mismatch")
    if k!=l:
        return Fraction(0)
    return sum((x*y*sphere_moment(tuple(i+j for i,j in zip(p,q)))
                for p,x in A.items() for q,y in B.items()),Fraction(0))


def harmonic_triple(a,b,c,*,max_products=100000):
    A,d,k=_poly(a);B,e,l=_poly(b);C,f,m=_poly(c)
    if d!=e or d!=f:
        raise ValueError("sphere dimension mismatch")
    if m<abs(k-l) or m>k+l or (k+l+m)%2:
        return Fraction(0)
    if len(A)*len(B)*len(C)>max_products:
        raise ValueError("harmonic coupling budget exceeded")
    return sum((x*y*z*sphere_moment(tuple(i+j+h for i,j,h in zip(p,q,r)))
                for p,x in A.items() for q,y in B.items() for r,z in C.items()),Fraction(0))


def harmonic_product_coordinates(a,b,basis,*,max_entries=100000):
    """Exact L2 projection of a*b into a supplied harmonic sector/frame.

    A complete frame through degree k+l gives exact product expansion; a
    partial frame gives only its projection, not a closure certificate.
    """
    basis=tuple(basis)
    if len(basis)**2>max_entries:
        raise ValueError("harmonic Gram budget exceeded")
    if not basis:
        return ()
    gram=sp.Matrix([[harmonic_pair(x,y) for y in basis] for x in basis])
    rhs=sp.Matrix([harmonic_triple(a,b,x,max_products=max_entries) for x in basis])
    if gram.det()==0:
        raise ValueError("dependent harmonic frame")
    return tuple(Fraction(int(x.p),int(x.q)) for x in gram.inv()*rhs)


@lru_cache(maxsize=4096)
def spin_coupling(j1,m1,j2,m2,J,M):
    """Exact Condon-Shortley Clebsch-Gordan coefficient, doubled spin labels."""
    if any(type(x) is not int for x in (j1,m1,j2,m2,J,M)):
        raise TypeError("integer doubled spin labels required")
    if any(j<0 or abs(m)>j or (j-m)%2 for j,m in ((j1,m1),(j2,m2),(J,M))):
        raise ValueError("invalid spin representation labels")
    if (m1+m2!=M or not abs(j1-j2)<=J<=j1+j2 or (j1+j2-J)%2):
        return sp.S.Zero
    return clebsch_gordan(*(sp.Rational(x,2) for x in (j1,j2,J,m1,m2,M)))


def coupled_harmonic(a,b,c,spin_labels,**options):
    """Product of spatial invariant triple and exact SU(2) coefficient."""
    return sp.Rational(harmonic_triple(a,b,c,**options))*spin_coupling(*spin_labels)


# Bounded arithmetic counterpart to the numerical Jacobi harmonic hierarchy.
from dataclasses import dataclass
from types import MappingProxyType
from math import comb


def _powers(d,k):
    for factors in combinations_with_replacement(range(d),k):
        p=[0]*d
        for i in factors:
            p[i]+=1
        yield tuple(p)


@dataclass(frozen=True)
class RationalHarmonicFrame:
    dimension: int
    degree: int
    basis: tuple

    @classmethod
    def build(cls,dimension,degree,*,max_elements=100000):
        """Construct a full basis of harmonic homogeneous polynomials over Q.

        Kernel of the exact Euclidean Laplacian in the monomial basis; this
        dense offline reference is intentionally budgeted, not a replacement
        for the recursive numerical high-degree hyperspherical tree.
        """
        from ..hyperspherical import harmonic_dimension
        d,k=dimension,degree
        if type(d) is not int or type(k) is not int or d<2 or k<0:
            raise ValueError("integer sphere dimension >=2 and degree >=0 required")
        n=comb(k+d-1,k)
        m=comb(k+d-3,k-2) if k>=2 else 0
        if n*max(n-m,m,d,1)>max_elements or k>max_elements:
            raise ValueError("harmonic frame budget exceeded")
        cols=tuple(_powers(d,k))
        if k<2:
            B=tuple({p:Fraction(1)} for p in cols)
        else:
            rows={p:i for i,p in enumerate(_powers(d,k-2))}
            L=sp.zeros(m,n)
            for j,p in enumerate(cols):
                for i,v in enumerate(p):
                    if v>=2:
                        q=p[:i]+(v-2,)+p[i+1:]
                        L[rows[q],j]+=v*(v-1)
            B=tuple({p:Fraction(int(x.p),int(x.q)) for p,x in zip(cols,v) if x}
                    for v in L.nullspace())
        if len(B)!=harmonic_dimension(d,k):
            raise RuntimeError("harmonic dimension verification failed")
        return cls(d,k,tuple(MappingProxyType(x) for x in B))

    def evaluate(self,points):
        """Differentiable polynomial evaluation (last axis is R^d)."""
        import torch
        if (points.ndim<1 or points.shape[-1]!=self.dimension
                or not points.is_floating_point() or not torch.isfinite(points).all()):
            raise ValueError("finite real Cartesian points required")
        return torch.stack([sum(float(c)*torch.prod(points**torch.tensor(p,dtype=torch.long,device=points.device),dim=-1)
                                for p,c in poly.items()) for poly in self.basis],dim=-1)


@dataclass(frozen=True)
class HarmonicCouplingPlan:
    """A degree-resolved exact product projection, reusable across snapshots."""
    source: tuple
    target: RationalHarmonicFrame
    coefficients: tuple  # [left][right][target]

    @classmethod
    def build(cls,left,right,target,*,max_entries=100000):
        if not all(isinstance(x,RationalHarmonicFrame) for x in (left,right,target)):
            raise TypeError("rational harmonic frames required")
        if len({x.dimension for x in (left,right,target)})!=1:
            raise ValueError("dimension mismatch")
        a,b,c=map(lambda x:len(x.basis),(left,right,target))
        if a*b*c+c*c>max_entries:
            raise ValueError("harmonic coupling table budget exceeded")
        # Check aggregate monomial product work, not only output size.
        A,B,C=map(lambda x:sum(map(len,x.basis)),(left,right,target))
        if A*B*C+C*C>max_entries:
            raise ValueError("harmonic coupling work budget exceeded")
        k,l,m=left.degree,right.degree,target.degree
        if not abs(k-l)<=m<=k+l or (k+l+m)%2:
            coeff=tuple(tuple((Fraction(0),)*c for _ in range(b)) for _ in range(a))
        else:
            G=sp.Matrix([[harmonic_pair(x,y) for y in target.basis] for x in target.basis])
            Ginv=G.inv()
            def project(x,y):
                v=Ginv*sp.Matrix([harmonic_triple(x,y,z,max_products=max_entries)
                                 for z in target.basis])
                return tuple(Fraction(int(t.p),int(t.q)) for t in v)
            coeff=tuple(tuple(project(x,y) for y in right.basis) for x in left.basis)
        return cls((left,right),target,coeff)

    def contract(self,left,right):
        """Continuous coefficients, exact structural table rounded only at runtime."""
        import torch
        a,b=self.source
        if (left.ndim<1 or right.ndim<1 or left.shape[-1]!=len(a.basis)
                or right.shape[-1]!=len(b.basis) or left.dtype!=right.dtype
                or left.device!=right.device or not (left.is_complex() or left.is_floating_point())):
            raise ValueError("incompatible harmonic coefficient fields")
        C=left.new_tensor([[[float(v) for v in row] for row in block]
                           for block in self.coefficients])
        return torch.einsum('...i,...j,ijk->...k',left,right,C)
