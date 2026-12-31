"""H2/STO-3G FCI with independent analytic Gaussian integrals, in bohr/Hartree."""
import math,json
import numpy as np
import torch
from itertools import product,combinations
from scipy.special import erf
D=torch.float64

def boys(t):return 1. if t<1e-12 else .5*math.sqrt(math.pi/t)*erf(math.sqrt(t))
def h2_integrals(R):
    ex=np.array([3.42525091,.62391373,.16885540]);co=np.array([.15432897,.53532814,.44463454])*(2*ex/math.pi)**.75
    x=np.array([0.,R]);S=np.zeros((2,2));h=S.copy();eri=np.zeros((2,)*4)
    for i,j in product(range(2),repeat=2):
      A,B=x[i],x[j]
      for a,b in product(range(3),repeat=2):
        aa,bb=ex[a],ex[b];p=aa+bb;mu=aa*bb/p;P=(aa*A+bb*B)/p;K=math.exp(-mu*(A-B)**2);c=co[a]*co[b];s=(math.pi/p)**1.5*K
        S[i,j]+=c*s;h[i,j]+=c*(s*mu*(3-2*mu*(A-B)**2)-sum(2*math.pi/p*K*boys(p*(P-C)**2) for C in x))
    for i,j,k,l in product(range(2),repeat=4):
      A,B,C,E=x[i],x[j],x[k],x[l]
      for a,b,c,d in product(range(3),repeat=4):
        aa,bb,cc,dd=ex[[a,b,c,d]];p=aa+bb;q=cc+dd;P=(aa*A+bb*B)/p;Q=(cc*C+dd*E)/q;K=math.exp(-aa*bb/p*(A-B)**2-cc*dd/q*(C-E)**2)
        eri[i,j,k,l]+=co[a]*co[b]*co[c]*co[d]*2*math.pi**2.5/(p*q*math.sqrt(p+q))*K*boys(p*q/(p+q)*(P-Q)**2)
    val,U=np.linalg.eigh(S);T=(U/np.sqrt(val))@U.T
    return T.T@h@T,np.einsum('ijkl,ia,jb,kc,ld->abcd',eri,T,T,T,T)
def jw(n,k):
    a=np.zeros((2**n,2**n))
    for i in range(2**n):
      bit=1<<(n-1-k)
      if i&bit:a[i^bit,i]=(-1)**((i>>(n-k)).bit_count())
    return a
def operators(R):
    h,g=h2_integrals(R);a=[jw(4,k) for k in range(4)];I=np.eye(16);H=I/R
    for p,q,s in product(range(2),repeat=3):H+=h[p,q]*a[2*p+s].T@a[2*q+s]
    for p,q,r,s,aa,bb in product(range(2),repeat=6):H+=.5*g[p,q,r,s]*a[2*p+aa].T@a[2*r+bb].T@a[2*s+bb]@a[2*q+aa]
    n=[z.T@z for z in a];sz=[.5*(n[2*i]-n[2*i+1]) for i in range(2)];sp=[a[2*i].T@a[2*i+1] for i in range(2)];Splus=sum(sp);Sminus=Splus.T;Sz=sum(sz);S2=Sz@Sz+.5*(Splus@Sminus+Sminus@Splus)
    spin=sz[0]@sz[1]+.5*(sp[0]@sp[1].T+sp[0].T@sp[1]);na=n[0]+n[2];nb=n[1]+n[3]
    return H,{'spin':spin,'charge':n[0]+n[1],'spin_residual':S2@S2,'number_residual':(na-I)@(na-I)+(nb-I)@(nb-I)}
