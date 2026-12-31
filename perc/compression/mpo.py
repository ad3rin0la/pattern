"""Matrix-product operators with incremental compression and local contractions.

Core convention (left bond, right bond, output physical, input physical).
Rounding reports absolute Frobenius error of the current operator, not a
guaranteed bound on the energy of a composed approximate Hamiltonian.
"""
from dataclasses import dataclass
import math
import torch
from ..mps_solver import fermion_string


@dataclass(frozen=True)
class MPO:
    cores: tuple

    def __post_init__(self):
        if not self.cores or self.cores[0].shape[0]!=1 or self.cores[-1].shape[1]!=1:
            raise ValueError("open boundary MPO required")
        for i,a in enumerate(self.cores):
            if a.ndim!=4 or a.shape[2]!=a.shape[3] or not torch.isfinite(a).all():
                raise ValueError("invalid MPO core")
            if i and self.cores[i-1].shape[1]!=a.shape[0]:
                raise ValueError("incompatible MPO bonds")

    @property
    def ranks(self): return tuple(a.shape[1] for a in self.cores[:-1])

    @property
    def parameter_count(self): return sum(a.numel() for a in self.cores)

    @classmethod
    def product(cls,operators,coefficient=1.):
        cores=[a[None,None] for a in operators]
        cores[0]=cores[0]*coefficient
        return cls(tuple(cores))

    def scale(self,c):
        return MPO((self.cores[0]*c,*self.cores[1:]))

    def add(self,other):
        if len(self.cores)!=len(other.cores): raise ValueError("site count mismatch")
        if len(self.cores)==1: return MPO((self.cores[0]+other.cores[0],))
        out=[]
        for i,(a,b) in enumerate(zip(self.cores,other.cores)):
            if a.shape[2:]!=b.shape[2:]: raise ValueError("physical dimension mismatch")
            if i==0: c=torch.cat((a,b),dim=1)
            elif i==len(self.cores)-1: c=torch.cat((a,b),dim=0)
            else:
                c=a.new_zeros((a.shape[0]+b.shape[0],a.shape[1]+b.shape[1],*a.shape[2:]))
                c[:a.shape[0],:a.shape[1]]=a;c[a.shape[0]:,a.shape[1]:]=b
            out.append(c)
        return MPO(tuple(out))

    def multiply(self,other,*,max_elements=20000000):
        """Operator product without forming the global matrix; cap local allocation."""
        if len(self.cores)!=len(other.cores): raise ValueError("site count mismatch")
        out=[]
        for a,b in zip(self.cores,other.cores):
            dl=a.shape[0]*b.shape[0];dr=a.shape[1]*b.shape[1]
            if a.shape[3]!=b.shape[2] or dl*dr*a.shape[2]*b.shape[3]>max_elements:
                raise ValueError("local MPO product exceeds cap or has invalid dimensions")
            c=torch.einsum("abpq,cdqs->acbdps",a,b)
            out.append(c.reshape(dl,dr,a.shape[2],b.shape[3]))
        return MPO(tuple(out))

    def adjoint(self):
        return MPO(tuple(a.conj().transpose(-1,-2) for a in self.cores))

    def round(self,max_rank=64,tolerance=1e-10):
        """TT rounding: QR left sweep, SVD right sweep, absolute tail norm."""
        if max_rank<1 or tolerance<0: raise ValueError("invalid rounding controls")
        cores=[a.clone() for a in self.cores];err2=0.
        for i in range(len(cores)-1):
            a=cores[i];l,r,d,_=a.shape
            q,b=torch.linalg.qr(a.permute(0,2,3,1).reshape(l*d*d,r),mode="reduced")
            cores[i]=q.reshape(l,d,d,q.shape[1]).permute(0,3,1,2)
            cores[i+1]=torch.einsum("ab,bcij->acij",b,cores[i+1])
        budget=tolerance**2/max(1,len(cores)-1)
        for i in range(len(cores)-1,0,-1):
            a=cores[i];l,r,d,_=a.shape
            u,s,v=torch.linalg.svd(a.reshape(l,-1),full_matrices=False)
            k=min(max_rank,len(s))
            while k>1 and float(s[k-1:].square().sum())<=budget: k-=1
            err2+=float(s[k:].square().sum())
            cores[i]=v[:k].reshape(k,r,d,d)
            cores[i-1]=torch.einsum("abij,bc->acij",cores[i-1],u[:,:k]*s[:k])
        return MPO(tuple(cores)),math.sqrt(err2)

    def group_spin_pairs(self):
        if len(self.cores)%2 or any(a.shape[2]!=2 for a in self.cores):
            raise ValueError("interleaved spin-orbital MPO required")
        out=[]
        for a,b in zip(self.cores[::2],self.cores[1::2]):
            out.append(torch.einsum("abpq,bcrs->acprqs",a,b).reshape(a.shape[0],b.shape[1],4,4))
        return MPO(tuple(out))

    def expectation(self,psi):
        if len(psi)!=len(self.cores): raise ValueError("site count mismatch")
        env=psi[0].new_ones((1,1,1))
        for a,w in zip(psi,self.cores):
            env=torch.einsum("xab,api,xypq,bqj->yij",env,a.conj(),w,a)
        return env.squeeze()

    def local_action(self,psi,i):
        """Closure applying the two-site effective operator to a local vector."""
        l=psi[0].new_ones((1,1,1));r=l.clone()
        for a,w in zip(psi[:i],self.cores[:i]):
            l=torch.einsum("xab,api,xypq,bqj->yij",l,a.conj(),w,a)
        for a,w in reversed(list(zip(psi[i+2:],self.cores[i+2:]))):
            r=torch.einsum("api,xypq,bqj,yij->xab",a.conj(),w,a,r)
        a,b=self.cores[i:i+2]
        def apply(x):
            # Hermitize the projected local operator to remove roundoff asymmetry.
            y=torch.einsum("xab,xypq,yzrs,zij,bqsj->apri",l,a,b,r,x)
            adj=torch.einsum("xba,xyqp,yzsr,zji,bqsj->apri",l.conj(),a.conj(),b.conj(),r.conj(),x)
            return .5*(y+adj)
        return apply


class MPOAccumulator:
    """Bound the size of an additive operator construction; report round errors."""
    def __init__(self,max_rank=64,tolerance=1e-10):
        self.max_rank=max_rank;self.tolerance=tolerance;self.value=None;self.errors=[]

    def add(self,op):
        self.value,err=(op if self.value is None else self.value.add(op)).round(self.max_rank,self.tolerance)
        self.errors.append(err)


def nbody_mpo(n,terms,*,dtype=torch.float64,device=None,max_rank=64,tolerance=1e-10,
              preserve_sector=True):
    """Sparse normal-ordered operators: (coefficient, creators, annihilators).

    Annihilator tuple is reversed in the operator. Each coefficient is already
    the coefficient of the specified ordered monomial (no factorial applied).
    Interleaved spin orbitals. Caller must supply Hermitian combinations.
    """
    acc=MPOAccumulator(max_rank,tolerance)
    for coefficient,p,q in terms:
        p,q=tuple(p),tuple(q)
        if len(p)!=len(q) or len(set(p))!=len(p) or len(set(q))!=len(q):
            raise ValueError("invalid number-conserving monomial")
        if preserve_sector and sum(i%2 for i in p)!=sum(i%2 for i in q):
            raise ValueError("monomial does not preserve alpha/beta sector")
        factors=[(i,True) for i in p]+[(i,False) for i in reversed(q)]
        acc.add(MPO.product(fermion_string(n,factors,dtype=dtype,device=device),coefficient))
    if acc.value is None:
        acc.add(MPO.product([torch.eye(2,dtype=dtype,device=device)]*n,0.))
    return acc.value,sum(acc.errors)


def factorized_molecular_mpo(h,factors,*,max_rank=64,tolerance=1e-10,threshold=0.,
                             max_elements=20000000):
    """Build H from Cholesky factors in an orthonormal spatial orbital basis.

    H2=1/2 sum_x (rho_x^2 - one_body(L_x@L_x)).
    Approximate MPO rounding and optional coefficient screening are explicit;
    diagnostics record rounding events (not a certified total error bound).
    """
    n=len(h)
    if h.shape!=(n,n) or factors.n!=n or threshold<0:
        raise ValueError("invalid MO integrals")
    def one_body(a):
        t=((a[p,q].item(),(2*p+s,),(2*q+s,)) for p in range(n) for q in range(n)
           for s in (0,1) if abs(a[p,q])>threshold)
        return nbody_mpo(2*n,t,dtype=h.dtype,device=h.device,max_rank=max_rank,tolerance=tolerance)
    acc=MPOAccumulator(max_rank,tolerance);errors=[]
    effective=h.clone()
    for x in range(factors.rank):
        l=factors.matrices(x,x+1)[0]
        effective-=.5*l@l
        rho,e=one_body(l);errors.append(e)
        square=rho.multiply(rho,max_elements=max_elements).scale(.5)
        acc.add(square)
    single,e=one_body(effective);errors.append(e);acc.add(single)
    # Enforce Hermiticity without further truncation (may double bond ranks).
    value=acc.value.add(acc.value.adjoint()).scale(.5)
    return value,{"rounding_events":tuple(errors+acc.errors),"threshold":threshold,
                  "ranks":value.ranks,"parameters":value.parameter_count}
