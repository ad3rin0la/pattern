"""Independent dense s-Gaussian/FCI oracle for small Poisson quantum tests.

Direct four-index integrals use numerical Boys integrals, not Gaussian-source
potentials, field pivots, MPO factors or the MPS solver. Test-only.
"""
from itertools import product
from math import pi
import numpy as np
from numpy.polynomial.legendre import leggauss

_T,_W=leggauss(96)
_T=(_T+1)/2; _W=_W/2


def boys(t):
    # Direct unit interval quadrature with an independently chosen rule.
    return float(_W @ np.exp(-t*_T*_T))


def _primitives(s, R):
    a=np.array(s.exponents,float)
    w=np.array(s.coefficients,float)*(2*a/pi)**.75
    overlap=(pi/(a[:,None]+a[None,:]))**1.5
    return [(x,y,R[s.atom]) for x,y in zip(a,w/np.sqrt(w@overlap@w))]


def _pair(a,b):
    x,v,A=a;y,w,B=b
    p=x+y;q=x*y/p;d2=np.dot(A-B,A-B)
    return p,q,d2,(x*A+y*B)/p,v*w*np.exp(-q*d2)


def dense_reference(molecule,spin):
    from tope.quantum.perc.ab_initio.joint import hamiltonian,rdm
    prim=[_primitives(s,molecule.positions) for s in molecule.shells]
    n=len(prim)
    pairs={(i,j):[_pair(a,b) for a,b in product(prim[i],prim[j])] for i,j in product(range(n),repeat=2)}
    S=np.zeros((n,n));h=np.zeros((n,n));eri=np.zeros((n,n,n,n))
    for (i,j),pp in pairs.items():
        for p,q,d2,P,c in pp:
            s=c*(pi/p)**1.5
            S[i,j]+=s
            h[i,j]+=s*q*(3-2*q*d2)
            for Z,C in zip(molecule.z,molecule.positions):
                h[i,j]-=Z*c*2*pi/p*boys(p*np.dot(P-C,P-C))
        for (k,l),rr in pairs.items():
            for (p,_,_,P,c),(u,_,_,U,w) in product(pp,rr):
                eri[i,j,k,l]+=c*w*2*pi**2.5/(p*u*np.sqrt(p+u))*boys(p*u/(p+u)*np.dot(P-U,P-U))
    # Deliberately use the same physical orbital coordinate convention;
    # check S and frame independently rather than comparing mismatched gauges.
    assert np.max(np.abs(S-molecule.overlap))<1.e-12
    X=molecule.orbital_frame
    h=X.T@h@X
    g=np.einsum("pa,qb,rc,sd,pqrs->abcd",X,X,X,X,eri,optimize=True).transpose(0,2,1,3)
    direct=np.einsum("ijkl,ac,bd->iajbkcld",g,np.eye(2),np.eye(2)).reshape((2*n,)*4)
    v=direct-direct.swapaxes(2,3)
    H,bits=hamiltonian(np.kron(h,np.eye(2)),v,molecule.electrons)
    nu=(molecule.electrons+spin)//2
    selected=[k for k,b in enumerate(bits) if sum(bool(b&(1<<(2*i))) for i in range(n))==nu]
    sub=H[selected,:][:,selected].toarray()
    val,V=np.linalg.eigh(sub)
    psi=np.zeros(len(bits),complex);psi[selected]=V[:,0]
    gamma,_=rdm(psi,bits,2*n,1)
    return dict(energy=float(val[0]+molecule.nuclear),gap=float(val[1]-val[0]) if len(val)>1 else None,
                bits=bits,state=psi,rdm=gamma,hamiltonian=H)
