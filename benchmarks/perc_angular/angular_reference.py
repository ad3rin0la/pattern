import numpy as np, torch, json
from itertools import combinations
from tope.quantum.perc.mlip import PERCMLIP, EV_PER_HARTREE, BOHR_PER_ANGSTROM
from tope.quantum.perc.integrals import molecular_integrals

def fci(x,z,ms):
    n=len(x)
    ints=molecular_integrals(z,x*BOHR_PER_ANGSTROM)
    w,u=np.linalg.eigh(ints.overlap.numpy())
    c=u/np.sqrt(w)
    h=c.T@ints.core.numpy()@c
    g=np.einsum("abcd,ap,bq,cr,ds->pqrs",ints.eri.numpy(),c,c,c,c,optimize=True)
    basis=[a+b for a in combinations(range(n),(sum(z)+ms)//2)
           for b in combinations(range(n,2*n),(sum(z)-ms)//2)]
    E=np.zeros((n,n,len(basis),len(basis)))
    for j,occ in enumerate(basis):
        for k,q in enumerate(occ):
            rest=occ[:k]+occ[k+1:]
            for p in range(n):
                t=p+n*(q//n)
                if t not in rest:
                    i=basis.index(tuple(sorted(rest+(t,))))
                    E[p,q%n,i,j]+=(-1)**(k+sum(v<t for v in rest))
    H=np.einsum("pq,pqij->ij",h-.5*np.einsum("pqqs->ps",g),E)
    H+=.5*np.einsum("pqrs,pqik,rskj->ij",g,E,E,optimize=True)
    np.testing.assert_allclose(H,H.T,atol=1e-10)
    return float((np.linalg.eigvalsh(H)[0]+ints.constant)*EV_PER_HARTREE)


