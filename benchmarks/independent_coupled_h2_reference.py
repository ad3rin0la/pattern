"""Independent two-electron STO-3G nonlinear embedding reference.

No PERC imports. Direct normalized contracted s-Gaussian integrals,
symmetric spatial singlet diagonalization and a bracketed nonlinear stalk
stationarity scan. Finite differences re-solve both electronic and stalk
states; the environment coefficients are illustrative, not calibrated H2.
"""
import numpy as np
from scipy.special import hyp1f1
from scipy.optimize import root_scalar
from itertools import product
import json
A=np.array([3.42525091,.62391373,.16885540])
c=np.array([.15432897,.53532814,.44463454])*(2*A/np.pi)**.75
c=c/np.sqrt(sum(c[i]*c[j]*(np.pi/(A[i]+A[j]))**1.5 for i,j in product(range(3),repeat=2)))
def integrals(d):
    r=np.array([0.,d]);S=np.zeros((2,2));h=S.copy();g=np.zeros((2,)*4);pairs={}
    F=lambda t:hyp1f1(.5,1.5,-t)
    for i,j in product(range(2),repeat=2):
        p=[]
        for a,b in product(range(3),repeat=2):
            aa,bb=A[a],A[b];p0=aa+bb;mu=aa*bb/p0;P=(aa*r[i]+bb*r[j])/p0
            w=c[a]*c[b]*np.exp(-mu*(r[i]-r[j])**2)
            s=w*(np.pi/p0)**1.5;S[i,j]+=s
            h[i,j]+=mu*(3-2*mu*(r[i]-r[j])**2)*s-w*2*np.pi/p0*sum(F(p0*(P-R)**2) for R in r)
            p.append((p0,P,w))
        pairs[i,j]=p
    for i,j,k,l in product(range(2),repeat=4):
        g[i,j,k,l]=sum(w*v*2*np.pi**2.5/(p*q*np.sqrt(p+q))*F(p*q/(p+q)*(P-Q)**2) for p,P,w in pairs[i,j] for q,Q,v in pairs[k,l])
    e,U=np.linalg.eigh(S);X=(U*e**-.5)@U.T
    return X.T@h@X,np.einsum('abcd,ap,bq,cr,ds->pqrs',g,X,X,X,X),1/d
def solve(d):
    h,g,nuc=integrals(d);K=1.4+.05*d;b=.2+.01*d;q=.6+.02*d;beta=.2+.01*d
    W=.08*d*np.diag([1.,-1.]);dh=.01*d*np.array([[0.,1.],[1.,0.]])
    C=np.array([[1,0,0],[0,1/np.sqrt(2),0],[0,1/np.sqrt(2),0],[0,0,1.]])
    G=g.transpose(0,2,1,3).reshape(4,4)
    def eval(x):
        H=h+dh+(x+.5*beta*x*x)*W
        H=C.T@(np.kron(H,np.eye(2))+np.kron(np.eye(2),H)+G)@C
        E,v=np.linalg.eigh(H);e=E[0]+nuc+.5*K*x*x-b*x+.25*q*x**4+.005*d*d
        z=v[:,0];mom=z@C.T@(np.kron(W,np.eye(2))+np.kron(np.eye(2),W))@C@z
        grad=K*x-b+q*x**3+(1+beta*x)*mom
        return float(e),float(grad)
    grid=np.linspace(-2,2,101);roots=[]
    for a,z in zip(grid[:-1],grid[1:]):
        if eval(a)[1]*eval(z)[1]<0:roots.append(root_scalar(lambda x:eval(x)[1],bracket=(a,z),xtol=1e-13).root)
    x=min(roots,key=lambda x:eval(x)[0]);return eval(x)[0],x,abs(eval(x)[1])
if __name__=='__main__':
    rows=[]
    for d in (1.2,1.4,1.8,2.5,3.):
        e,x,r=solve(d);f1=-(solve(d+1e-4)[0]-solve(d-1e-4)[0])/(2e-4);f2=-(solve(d+5e-5)[0]-solve(d-5e-5)[0])/1e-4
        rows.append(dict(distance_bohr=d,energy_Ha=e,stalk=x,stalk_residual=r,fd_force_Ha_per_bohr=f1,fd_half_step=f2,fd_step_difference=abs(f1-f2)))
    print(json.dumps(rows,indent=2))
