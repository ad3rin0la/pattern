"""H2/STO-3G FCI with independent analytic Gaussian integrals, in bohr/Hartree."""
import math,json
import numpy as np
import torch
from itertools import product,combinations
from scipy.special import erf
from .variational_resources import Chart,path_layout,search_resources,target_values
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
def tt(t,dimensions,tol=1e-12):
    out=[];l=1;a=torch.as_tensor(t,dtype=D)
    for d in dimensions[:-1]:
        u,s,v=torch.linalg.svd(a.reshape(l*d,-1),full_matrices=False);k=max(1,int((s>tol).sum()));out.append(u[:,:k].reshape(l,d,k));a=s[:k,None]*v[:k];l=k
    return tuple(out+[a.reshape(l,dimensions[-1],1)])
def mpo(o,n=4):
    a=torch.as_tensor(o,dtype=D).reshape((2,)*(2*n)).permute(*[j for i in range(n) for j in (i,n+i)])
    return tuple(c.reshape(c.shape[0],2,2,c.shape[-1]).permute(0,3,1,2) for c in tt(a,(4,)*n))
def run():
    physical=(((0,0),(1,0)),((0,0),(0,1)),((0,0),(1,0)),((0,0),(0,1)))
    configs=[c for c in product((0,1),repeat=4) if c[0]+c[2]==1 and c[1]+c[3]==1];ids=[sum(v<<(3-i) for i,v in enumerate(c)) for c in configs]
    rows=[]
    for R in (1.4,2.5,4.,6.):
        H,other=operators(R);h=1e-4;force=-(operators(R+h)[0]-operators(R-h)[0])/(2*h)
        val,U=np.linalg.eigh(H[np.ix_(ids,ids)]);ref=np.zeros(16);ref[ids]=U[:,0];reference=tt(ref,(2,)*4)
        ws={k:mpo(v) for k,v in {'energy':H,'force':force,**other}.items()};tols={'energy':1e-5,'force':1e-4,'spin':1e-4,'charge':1e-4,'spin_residual':1e-8,'number_residual':1e-10};targets=target_values(reference,ws,tols)
        pos=[[0.],[0.],[R],[R]];charts=[]
        for j in range(1,len(configs)+1):
            for subset in combinations(configs,j):
                lay=path_layout(physical,subset);gen=torch.Generator().manual_seed(15);a=tuple(torch.randn(len(lay.bonds[i]),2,len(lay.bonds[i+1]),dtype=D,generator=gen) for i in range(4));charts.append(Chart('sector'+str(len(charts)),a,ws,pos,((0,1),(2,3),(0,1,2,3)),4,layout=lay))
        charts.append(Chart('fci',reference,ws,pos,((0,1),(2,3),(0,1,2,3)),4))
        best,allfits=search_resources(charts,targets,rank_caps=(1,2,3,4),precisions=('float32','float64'),steps=15,restarts=1,max_candidates=100,weights=(1.,.1,0.,.01,1e-5))
        row=dict(R_bohr=R,energy=float(val[0]),reference_force=float(ref@force@ref),reference_spin=float(ref@other['spin']@ref),ref_ranks=[a.shape[-1] for a in reference[:-1]],ref_parameters=sum(a.numel() for a in reference),chart=best.chart,precision=best.precision,ranks=best.ranks,parameters=sum(a.numel() for a in best.cores),errors=best.errors,costs=best.costs,feasible=sum(a.feasible for a in allfits),evaluated=len(allfits))
        print(json.dumps(row),flush=True);rows.append(row)
    return rows
if __name__=='__main__':
    torch.set_num_threads(1);rows=run();open('h2_benchmark.json','w').write(json.dumps(rows,indent=2)+'\n')
