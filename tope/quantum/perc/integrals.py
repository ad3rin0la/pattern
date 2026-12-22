"""Native Cartesian Gaussian molecular integrals (atomic units).

McMurchie-Davidson Hermite expansion. Real contracted Cartesian GTOs,
all-electron isolated molecules; no PySCF, PennyLane, or block2. Dense
reference implementation, not intended for large basis sets.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import exp, pi, sqrt, prod
import numpy as np
from scipy.special import hyp1f1
import torch

BOHR_PER_ANGSTROM = 1.8897261254578281


def _df(n):
    return prod(range(n, 0, -2))


def _norm(a, l):
    return (2*a/pi)**.75 * sqrt((4*a)**sum(l)/prod(_df(2*i-1) for i in l))


@lru_cache(maxsize=65536)
def _E(i,j,t,q,a,b):
    """Hermite expansion coefficient along one Cartesian axis."""
    if t < 0 or t > i+j or min(i,j) < 0:
        return 0.
    p=a+b
    if i==j==t==0:
        return exp(-a*b/p*q*q)
    if j:
        return (_E(i,j-1,t-1,q,a,b)/(2*p)
                + a*q/p*_E(i,j-1,t,q,a,b)
                + (t+1)*_E(i,j-1,t+1,q,a,b))
    return (_E(i-1,j,t-1,q,a,b)/(2*p)
            - b*q/p*_E(i-1,j,t,q,a,b)
            + (t+1)*_E(i-1,j,t+1,q,a,b))


def boys(n,t):
    """F_n(t)=integral_0^1 u^(2n) exp(-t*u^2) du; stable at t=0."""
    if n < 0 or t < 0:
        raise ValueError("Boys order and argument must be nonnegative")
    return float(hyp1f1(n+.5,n+1.5,-t)/(2*n+1))


def _coulomb(p,pc):
    t=p*sum(x*x for x in pc)
    @lru_cache(None)
    def r(i,j,k,n=0):
        if i==j==k==0:
            return (-2*p)**n*boys(n,t)
        if i:
            return ((i-1)*r(i-2,j,k,n+1) if i>1 else 0.)+pc[0]*r(i-1,j,k,n+1)
        if j:
            return ((j-1)*r(i,j-2,k,n+1) if j>1 else 0.)+pc[1]*r(i,j-1,k,n+1)
        return ((k-1)*r(i,j,k-2,n+1) if k>1 else 0.)+pc[2]*r(i,j,k-1,n+1)
    return r


def _overlap(a,l,A,b,m,B):
    return (pi/(a+b))**1.5*prod(_E(i,j,0,x-y,a,b) for i,j,x,y in zip(l,m,A,B))


def _kinetic(a,l,A,b,m,B):
    val=b*(2*sum(m)+3)*_overlap(a,l,A,b,m,B)
    for k in range(3):
        up=list(m);up[k]+=2
        val-=2*b*b*_overlap(a,l,A,b,tuple(up),B)
        if m[k]>=2:
            dn=list(m);dn[k]-=2
            val-=.5*m[k]*(m[k]-1)*_overlap(a,l,A,b,tuple(dn),B)
    return val


def _pair(a,l,A,b,m,B):
    p=a+b
    P=tuple((a*x+b*y)/p for x,y in zip(A,B))
    terms=[]
    for ijk in product(*(range(i+j+1) for i,j in zip(l,m))):
        c=prod(_E(i,j,t,x-y,a,b) for i,j,t,x,y in zip(l,m,ijk,A,B))
        if c!=0.:
            terms.append((ijk,c))
    return p,P,terms


def _attraction(pair,C):
    p,P,terms=pair
    r=_coulomb(p,tuple(x-y for x,y in zip(P,C)))
    return 2*pi/p*sum(c*r(*ijk) for ijk,c in terms)


def _repulsion(ab,cd):
    p,P,left=ab;q,Q,right=cd
    r=_coulomb(p*q/(p+q),tuple(x-y for x,y in zip(P,Q)))
    val=sum(c*d*(-1)**sum(uvw)*r(*(x+y for x,y in zip(ijk,uvw)))
            for ijk,c in left for uvw,d in right)
    return 2*pi**2.5/(p*q*sqrt(p+q))*val


@dataclass(frozen=True)
class Shell:
    """One contraction; atom index, angular momentum, exponents, coefficients.

    Coefficients multiply individually normalized primitive Gaussians.
    Cartesian functions are subsequently normalized as contractions.
    """
    atom: int
    angular: int
    exponents: tuple
    coefficients: tuple

    def __post_init__(self):
        if (self.atom<0 or self.angular<0 or not len(self.exponents)
            or len(self.exponents)!=len(self.coefficients)
            or not all(np.isfinite(a) and a>0 for a in self.exponents)
            or not all(np.isfinite(c) for c in self.coefficients)):
            raise ValueError("invalid Gaussian shell")


@dataclass(frozen=True)
class GaussianAO:
    atom: int
    angular: tuple
    exponents: tuple
    weights: tuple


def cartesian_powers(l):
    return tuple((i,j,l-i-j) for i in range(l,-1,-1) for j in range(l-i,-1,-1))


def expand_shells(shells):
    aos=[]
    for s in shells:
        for l in cartesian_powers(s.angular):
            w=tuple(c*_norm(a,l) for a,c in zip(s.exponents,s.coefficients))
            center=(0.,0.,0.)
            norm2=sum(u*v*_overlap(a,l,center,b,l,center)
                      for a,u in zip(s.exponents,w) for b,v in zip(s.exponents,w))
            if norm2<=0 or not np.isfinite(norm2):
                raise ValueError("zero or invalid contraction")
            aos.append(GaussianAO(s.atom,l,tuple(s.exponents),tuple(v/sqrt(norm2) for v in w)))
    return tuple(aos)


# STO-3G all-electron reference contractions, H/He and first row.
_CORE=(.15432897,.53532814,.44463454)
_VAL_S=(-.09996723,.39951283,.70011547)
_VAL_P=(.15591627,.60768372,.39195739)
_STO={
    1:((3.42525091,.62391373,.16885540),None),
    2:((6.36242139,1.15892300,.31364979),None),
    3:((16.1195750,2.9362007,.7946505),(.6362897,.1478601,.0480887)),
    4:((30.1678710,5.4951153,1.4871927),(1.3148331,.3055389,.0993707)),
    5:((48.7911130,8.8873622,2.4052670),(2.2369561,.5198205,.1690618)),
    6:((71.6168370,13.0450960,3.5305122),(2.9412494,.6834831,.2222899)),
    7:((99.1061690,18.0523120,4.8856602),(3.7804559,.8784966,.2857144)),
    8:((130.7093200,23.8088610,6.4436083),(5.0331513,1.1695961,.3803890)),
    9:((166.6791300,30.3608120,8.2168207),(6.4648032,1.5022812,.4885885)),
    10:((207.0156100,37.7081510,10.2052970),(8.2463151,1.9162662,.6232293)),
}


def sto3g(atomic_numbers):
    shells=[]
    for i,z in enumerate(atomic_numbers):
        if z not in _STO:
            raise ValueError("built-in STO-3G supports H through Ne; supply external basis data")
        core,val=_STO[z]
        shells.append(Shell(i,0,core,_CORE))
        if val:
            shells.extend((Shell(i,0,val,_VAL_S),Shell(i,1,val,_VAL_P)))
    return tuple(shells)


def shells_from_bse(data,atomic_numbers):
    """Read local Basis Set Exchange JSON data; no network access.

    All shells are interpreted as Cartesian, even if the data specifies
    spherical functions. ECPs and ambiguous combined contractions rejected.
    """
    result=[]
    for i,z in enumerate(atomic_numbers):
        element=data["elements"][str(z)]
        if element.get("ecp_potentials") or element.get("ecp_electrons",0):
            raise ValueError("ECPs are not implemented")
        for shell in element["electron_shells"]:
            am=shell["angular_momentum"]
            exponents=tuple(map(float,shell["exponents"]))
            coeffs=shell["coefficients"]
            if len(am)==1:
                am=am*len(coeffs)
            if len(am)!=len(coeffs):
                raise ValueError("ambiguous combined shell contraction")
            result.extend(Shell(i,l,exponents,tuple(map(float,c))) for l,c in zip(am,coeffs))
    return tuple(result)


@dataclass(frozen=True)
class MolecularIntegrals:
    overlap: torch.Tensor
    kinetic: torch.Tensor
    attraction: torch.Tensor
    eri: object  # dense tensor or compressed Coulomb operator
    constant: torch.Tensor
    aos: tuple
    electrons: int

    @property
    def core(self):
        return self.kinetic+self.attraction


def _s_metric(pairs, execution, block):
    """Contract (ss|ss) directly on device from Gaussian primitive pairs."""
    width = max(len(pp) for _, _, pp in pairs)
    rows = []
    for _, _, pp in pairs:
        row = [(p, *center, weight * sum(v for _, v in terms))
               for weight, (p, center, terms) in pp]
        rows.append(row + [(1., 0., 0., 0., 0.)] * (width - len(row)))
    data = torch.tensor(rows, device=execution.device, dtype=execution.dtype)

    def evaluate(pivot=None):
        parts = []
        for a in data.split(block):
            b = a if pivot is None else data[pivot:pivot+1]
            p, q = a[:, :, None, 0], b[:, None, :, 0]
            delta = a[:, :, None, 1:4] - b[:, None, :, 1:4]
            t = (p*q/(p+q)) * delta.square().sum(-1)
            root = t.clamp_min(1e-8).sqrt()
            boys0 = torch.where(t < 1e-5, 1 - t/3 + t.square()/10,
                                (.5 * sqrt(pi)) * torch.erf(root) / root)
            value = (2*pi**2.5) * boys0 / (p*q*(p+q).sqrt())
            parts.append((value * a[:, :, None, 4] * b[:, None, :, 4]).sum((1, 2)))
        return torch.cat(parts)

    return evaluate


def molecular_integrals(atomic_numbers,positions,*,shells=None,charge=0,
                        mm_positions=None,mm_charges=None,max_ao=24,eri_format="dense",
                        cholesky_tolerance=1e-8,max_rank=None,backend="python",native_library=None,
                        fixed_pivots=None,screening_threshold=0.,update_block=8192,execution=None):
    """Return S, T, V, (pq|rs), nuclear and nucleus/MM constant.

    Coordinates in bohr; energy in hartree. Fixed MM point charges contribute
    electronic attraction and nuclear interaction, not MM-MM energy. Output
    is detached CPU float64 except for factors placed by execution; use finite differences for nuclear forces.
    """
    z=tuple(int(x) for x in atomic_numbers)
    if not z or any(x<1 for x in z) or int(charge)!=charge:
        raise ValueError("invalid atomic numbers or molecular charge")
    R=np.asarray(torch.as_tensor(positions,dtype=torch.float64).detach().cpu(),dtype=float)
    if R.shape!=(len(z),3) or not np.isfinite(R).all():
        raise ValueError("expected finite (N,3) positions")
    if (mm_positions is None)!=(mm_charges is None):
        raise ValueError("MM positions and charges must be supplied together")
    M=np.empty((0,3)) if mm_positions is None else np.asarray(torch.as_tensor(mm_positions,dtype=torch.float64).detach().cpu(),dtype=float)
    q=np.empty(0) if mm_charges is None else np.asarray(torch.as_tensor(mm_charges,dtype=torch.float64).detach().cpu(),dtype=float)
    if q.ndim!=1 or M.shape!=(len(q),3) or not np.isfinite(M).all() or not np.isfinite(q).all():
        raise ValueError("invalid point charges")
    constant=0.
    for i,A in enumerate(R):
        for j in range(i):
            r=np.linalg.norm(A-R[j])
            if r==0: raise ValueError("coincident nuclei")
            constant+=z[i]*z[j]/r
        for C,c in zip(M,q):
            r=np.linalg.norm(A-C)
            if r==0: raise ValueError("MM charge coincides with nucleus")
            constant+=z[i]*c/r
    aos=expand_shells(sto3g(z) if shells is None else shells)
    n=len(aos)
    if not 0<n<=max_ao or any(a.atom>=len(z) for a in aos):
        raise ValueError("invalid basis or dense AO limit exceeded")
    centers=list(zip(R,z))+list(zip(M,q))
    if execution is not None and eri_format != "cholesky":
        raise ValueError("device factorization requires cholesky")
    from .manybody_hf import ManyBodyInteraction
    many = isinstance(eri_format, ManyBodyInteraction)
    if not many and eri_format not in ("dense","cholesky"):
        raise ValueError("unknown ERI representation")
    if screening_threshold and eri_format!="cholesky":
        raise ValueError("screening currently supported for PSD projected Cholesky only")
    if fixed_pivots is not None and eri_format!="cholesky":
        raise ValueError("fixed pivots require Cholesky")
    if backend not in ("python","cpp"):
        raise ValueError("unknown integral backend")
    if backend=="cpp":
        from .native.gaussian import GaussianContext
        with GaussianContext(aos,R,path=native_library) as ctx:
            S,T,V=ctx.one(np.concatenate((R,M)),np.asarray(z+tuple(q),dtype=float))
            if many:
                eri = eri_format
            elif eri_format=="cholesky":
                from .compression.cholesky import pivoted_cholesky
                diag=ctx.column(-1)
                root=np.sqrt(np.maximum(diag,0.))
                active=root*root.max()>screening_threshold
                col=ctx.column if not screening_threshold else lambda p:ctx.masked_column(p,active)
                eri=pivoted_cholesky(n,None,tolerance=cholesky_tolerance,max_rank=max_rank,
                    diagonal=lambda:diag,column=col,fixed_pivots=fixed_pivots,
                    require_converged=fixed_pivots is None,screening_threshold=screening_threshold,
                    update_block=update_block,execution=execution)
            else:
                G=np.empty((n,n,n,n),dtype=np.float64)
                i,j=np.tril_indices(n)
                for x,(a,b) in enumerate(zip(i,j)):
                    v=ctx.column(x)[:x+1];k,l=i[:x+1],j[:x+1]
                    G[a,b,k,l]=G[b,a,k,l]=G[a,b,l,k]=G[b,a,l,k]=v
                    G[k,l,a,b]=G[l,k,a,b]=G[k,l,b,a]=G[l,k,b,a]=v
                eri=torch.from_numpy(G)
        return MolecularIntegrals(*(torch.from_numpy(x) for x in (S,T,V)),eri,
                                  torch.tensor(constant,dtype=torch.float64),aos,sum(z)-int(charge))
    S=np.zeros((n,n));T=S.copy();V=S.copy();G=np.zeros((n,n,n,n)) if eri_format=="dense" else None
    pairs=[]
    for i,A in enumerate(aos):
        for j in range(i+1):
            B=aos[j];RA=tuple(R[A.atom]);RB=tuple(R[B.atom]);pp=[]
            s=t=v=0.
            for a,u in zip(A.exponents,A.weights):
                for b,w in zip(B.exponents,B.weights):
                    c=u*w
                    if c==0.: continue
                    pair=_pair(a,A.angular,RA,b,B.angular,RB)
                    pp.append((c,pair))
                    s+=c*_overlap(a,A.angular,RA,b,B.angular,RB)
                    t+=c*_kinetic(a,A.angular,RA,b,B.angular,RB)
                    v-=c*sum(Q*_attraction(pair,C) for C,Q in centers)
            S[i,j]=S[j,i]=s;T[i,j]=T[j,i]=t;V[i,j]=V[j,i]=v
            pairs.append((i,j,pp))
    def element(x,y):
        ab=pairs[x][2];cd=pairs[y][2]
        return sum(c*d*_repulsion(p,q) for c,p in ab for d,q in cd)
    if many:
        eri = eri_format
    elif eri_format=="cholesky":
        from .compression.cholesky import pivoted_cholesky
        if execution is not None and not screening_threshold and all(
                ao.angular == (0, 0, 0) for ao in aos):
            col = _s_metric(pairs, execution, update_block)
            diag = col()
        elif execution is not None and not screening_threshold and all(
                sum(ao.angular) <= 2 for ao in aos):
            from .device_gaussian import GaussianPairs
            col = GaussianPairs(aos, execution.tensor(torch.from_numpy(R)), update_block).metric
            diag = col()
        else:
            diag=np.asarray([element(x,x) for x in range(len(pairs))])
            root=np.sqrt(np.maximum(diag,0.));active=root*root.max()>screening_threshold
            col=lambda p:np.asarray([element(x,p) if not screening_threshold or (active[x] and active[p]) else 0. for x in range(len(pairs))])
        eri=pivoted_cholesky(n,element,tolerance=cholesky_tolerance,max_rank=max_rank,
            diagonal=lambda:diag,column=col,fixed_pivots=fixed_pivots,
            require_converged=fixed_pivots is None,screening_threshold=screening_threshold,
            update_block=update_block,execution=execution)
    else:
        for x,(i,j,ab) in enumerate(pairs):
            for y,(k,l,cd) in enumerate(pairs[:x+1]):
                value=element(x,y)
                for a,b in ((i,j),(j,i)):
                    for c,d in ((k,l),(l,k)):
                        G[a,b,c,d]=G[c,d,a,b]=value
        eri=torch.from_numpy(G)
    return MolecularIntegrals(*(torch.from_numpy(x) for x in (S,T,V)),eri,
                              torch.tensor(constant,dtype=torch.float64),aos,sum(z)-int(charge))



def molecular_rhf(atomic_numbers,positions,*,scf_options=None,**integral_options):
    """Generate native integrals and solve the closed-shell electronic problem."""
    from .electronic import rhf
    from .manybody_hf import molecular_interaction
    molecular_interaction(integral_options)
    ints=molecular_integrals(atomic_numbers,positions,**integral_options)
    return rhf(ints.core,ints.eri,ints.overlap,ints.electrons,
               constant=ints.constant,**(scf_options or {}))


def finite_difference_forces(atomic_numbers,positions,*,step=1e-3,**options):
    """Central difference of fully re-solved total RHF energies, hartree/bohr.

    Includes basis motion and fixed point-charge effects numerically. Not an
    analytic gradient; expensive, no MM reaction forces returned.
    """
    if not np.isfinite(step) or step<=0:
        raise ValueError("step must be positive")
    R=torch.as_tensor(positions,dtype=torch.float64).detach().cpu().clone()
    f=torch.zeros_like(R)
    for i in range(len(R)):
        for j in range(3):
            d=torch.zeros_like(R);d[i,j]=step
            f[i,j]=-(molecular_rhf(atomic_numbers,R+d,**options).energy-
                     molecular_rhf(atomic_numbers,R-d,**options).energy)/(2*step)
    return f
