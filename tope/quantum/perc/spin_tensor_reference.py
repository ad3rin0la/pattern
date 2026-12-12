"""Exact local spin moments of a spatial-orbital FCI wavefunction.

Alpha spin orbitals precede beta orbitals. Local Sx,Sy,Sz act within
each spatial orbital. Connected tensors are computed by set partitions.
Small active spaces only, no inference of higher tensors from Sz alone.
"""
from itertools import product
import numpy as np
from .global_cumulants import set_partitions

def fci_spin_state(ci,alpha_strings,beta_strings,n):
    if n>10:raise ValueError("full Fock spin reference capped at ten orbitals")
    state=np.zeros(1<<(2*n),dtype=complex)
    for i,a in enumerate(alpha_strings):
        for j,b in enumerate(beta_strings):state[int(a)|(int(b)<<n)]=ci[i,j]
    norm=np.linalg.norm(state)
    if not np.isfinite(norm) or norm==0:raise ValueError("invalid CI state")
    return state/norm

class SpinMoments:
    def __init__(self,state,n):
        self.state=np.asarray(state,dtype=complex);self.n=n;self.cache={():1.}
        if self.state.shape!=(1<<(2*n),):raise ValueError("invalid Fock state")
        bits=np.arange(len(state),dtype=np.int64);self.ops={}
        for i in range(n):
            a,b=i,n+i;na=(bits>>a)&1;nb=(bits>>b)&1
            src=bits[(na==0)&(nb==1)];dst=src^(1<<a)^(1<<b)
            parity=np.array([(-1)**(int(v&(((1<<b)-1)^((1<<(a+1))-1))).bit_count()) for v in src])
            self.ops[i]=(na,nb,src,dst,parity)
    def apply(self,v,i,axis):
        na,nb,s,d,p=self.ops[i]
        if axis==2:return (na-nb)*v/2
        x=np.zeros_like(v);x[d]=p*v[s]*(.5 if axis==0 else -.5j);x[s]=p*v[d]*(.5 if axis==0 else .5j)
        return x
    def moment(self,labels):
        key=tuple(sorted(labels))
        if key not in self.cache:
            v=self.state
            for i,a in key:v=self.apply(v,i,a)
            m=np.vdot(self.state,v)
            if abs(m.imag)>1e-8:raise ValueError("nonreal distinct-site moment")
            self.cache[key]=float(m.real)
        return self.cache[key]
    def connected(self,sites,axes):
        import math
        labels=tuple(zip(sites,axes));out=0.
        for p in set_partitions(labels):
            out+=(-1)**(len(p)-1)*math.factorial(len(p)-1)*math.prod(self.moment(b) for b in p)
        return out
    def tensor(self,sites):
        k=len(sites)
        if not 2<=k<=4:raise ValueError("full spin tensor pilot supports 2..4 sites")
        return np.array([self.connected(sites,a) for a in product(range(3),repeat=k)]).reshape((3,)*k)
