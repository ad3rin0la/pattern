"""Isolated molecular quantum tensor fields; atomic units, real s-Gaussian basis.

Solves the nonrelativistic electronic problem in a finite basis through
free-space Poisson charge channels and a number-conserving tensor-network
state. No four-index electron-repulsion tensor is built in this backend.
The classical learned TensorFieldNetwork is a distinct surrogate.
"""
from dataclasses import dataclass
from math import comb, pi
import math
import numpy as np
from scipy.special import erf


def _erf_over_r(alpha, radius):
    """erf(sqrt(alpha)*r)/r, including its analytic value at a source center."""
    radius = np.asarray(radius)
    return np.divide(erf(np.sqrt(alpha)*radius), radius,
                     out=np.broadcast_to(2*np.sqrt(alpha/pi), radius.shape).copy(),
                     where=radius > 1.e-14)


@dataclass(frozen=True)
class GaussianShell:
    atom: int
    exponents: tuple
    coefficients: tuple

    def __post_init__(self):
        if (not isinstance(self.atom, (int, np.integer)) or self.atom < 0
                or not len(self.exponents) or len(self.exponents) != len(self.coefficients)
                or not np.isfinite(self.exponents).all() or min(self.exponents) <= 0
                or not np.isfinite(self.coefficients).all() or not any(self.coefficients)):
            raise ValueError("invalid s Gaussian contraction")


def sto3g_s(z):
    """Existing PERC H/He STO-3G data; larger atoms require angular functions."""
    data = {1:(3.42525091,.62391373,.16885540), 2:(6.36242139,1.15892300,.31364979)}
    if any(v not in data for v in z):
        raise ValueError("default s basis supports H and He only")
    return tuple(GaussianShell(i, data[v], (.15432897,.53532814,.44463454)) for i,v in enumerate(z))


def _normalized(shell):
    a = np.array(shell.exponents, float)
    w = np.array(shell.coefficients, float)*(2*a/pi)**.75
    norm = float(w @ (pi/(a[:,None]+a[None,:]))**1.5 @ w)
    if not np.isfinite(norm) or norm <= 1.e-15:
        raise ValueError("invalid Gaussian contraction norm")
    return a, w/np.sqrt(norm)


@dataclass(frozen=True)
class PoissonSources:
    """Signed coefficients of *unit-integral* Gaussian charge distributions."""
    centers: np.ndarray
    exponents: np.ndarray
    charges: np.ndarray

    def __post_init__(self):
        for name in ("centers","exponents","charges"):
            raw=np.asarray(getattr(self,name))
            if np.iscomplexobj(raw):
                raise ValueError("real Gaussian charge sources required")
            object.__setattr__(self,name,np.asarray(raw,float))
        if (self.centers.shape!=(len(self.exponents),3) or self.exponents.ndim!=1
                or self.charges.shape!=self.exponents.shape or not len(self.charges)
                or not all(np.isfinite(x).all() for x in (self.centers,self.exponents,self.charges))
                or np.any(self.exponents<=0)):
            raise ValueError("invalid Poisson source chart")

    @property
    def charge(self):
        return float(self.charges.sum())

    @property
    def dipole(self):
        return self.charges @ self.centers

    def potential(self, points, *, block=256):
        """Free-space Green function; exact Gaussian 1/r tails, no cutoff."""
        x = np.asarray(points, float)
        if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all() or block < 1:
            raise ValueError("invalid field query")
        out = np.zeros(len(x))
        for j in range(0,len(self.charges),block):
            s = slice(j,j+block)
            radius = np.linalg.norm(x[:,None,:]-self.centers[None,s,:],axis=-1)
            out += _erf_over_r(self.exponents[s][None,:],radius) @ self.charges[s]
        return out

    def density(self, points, *, block=256):
        x = np.asarray(points, float)
        if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all() or block < 1:
            raise ValueError("invalid density query")
        out = np.zeros(len(x))
        for j in range(0,len(self.charges),block):
            s = slice(j,j+block)
            r2 = ((x[:,None,:]-self.centers[None,s,:])**2).sum(-1)
            out += np.exp(-r2*self.exponents[s]) @ (self.charges[s]*(self.exponents[s]/pi)**1.5)
        return out

    def interaction(self, other):
        """Integral rho_self G rho_other, not half the self-energy."""
        r = np.linalg.norm(self.centers[:,None,:]-other.centers[None,:,:],axis=-1)
        a,b = self.exponents[:,None],other.exponents[None,:]
        return float(self.charges @ _erf_over_r(a*b/(a+b),r) @ other.charges)


def _pair(shell_a,shell_b,positions):
    a,wa = _normalized(shell_a); b,wb = _normalized(shell_b)
    A,B = positions[shell_a.atom],positions[shell_b.atom]
    aa,bb = np.meshgrid(a,b,indexing="ij")
    p = aa+bb; t = aa*bb/p; dist2 = np.dot(A-B,A-B)
    P = (aa[...,None]*A+bb[...,None]*B)/p[...,None]
    charge = wa[:,None]*wb[None,:]*np.exp(-t*dist2)*(pi/p)**1.5
    kinetic = float(np.sum(charge*t*(3-2*t*dist2)))
    return PoissonSources(P.reshape(-1,3), p.ravel(), charge.ravel()), kinetic


@dataclass
class PoissonMolecule:
    z: np.ndarray
    positions: np.ndarray
    shells: tuple
    pairs: tuple
    indices: tuple
    overlap: np.ndarray
    orbital_frame: np.ndarray
    h: np.ndarray
    nuclear: float
    electrons: int
    factors: np.ndarray
    integral_error_bound: float
    pivot_count: int
    diagonal_tail: float

    def orbital_values(self, points):
        x = np.asarray(points,float)
        if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
            raise ValueError("invalid orbital points")
        ao = []
        for shell in self.shells:
            a,w = _normalized(shell)
            r2 = ((x-self.positions[shell.atom])**2).sum(-1)
            ao.append(np.exp(-r2[:,None]*a) @ w)
        return np.column_stack(ao) @ self.orbital_frame

    def electron_sources(self, spatial_rdm):
        """Convert a physical orbital 1-RDM to its exact Gaussian density sources."""
        D = np.asarray(spatial_rdm)
        n = len(self.h)
        if (D.shape != (n,n) or not np.isfinite(D).all() or
                not np.allclose(D,D.conj().T,atol=1.e-9,rtol=0) or
                abs(np.trace(D).real-self.electrons)>1.e-7):
            raise ValueError("expected Hermitian spin-summed 1-RDM with correct trace")
        eig = np.linalg.eigvalsh(D)
        if eig.min() < -1.e-8 or eig.max() > 2+1.e-8:
            raise ValueError("1-RDM occupation bounds violated")
        P = (self.orbital_frame @ D.real @ self.orbital_frame.T)
        charge = [p.charges * P[i,j] * (1 if i==j else 2)
                  for (i,j),p in zip(self.indices,self.pairs)]
        sources = PoissonSources(np.concatenate([p.centers for p in self.pairs]),
                                 np.concatenate([p.exponents for p in self.pairs]),
                                 np.concatenate(charge))
        if abs(sources.charge-self.electrons)>1.e-7:
            raise RuntimeError("density charge normalization failure")
        return sources

    def electrostatic_potential(self,points,spatial_rdm):
        x = np.asarray(points,float)
        radius = np.linalg.norm(x[:,None,:]-self.positions[None,:,:],axis=-1)
        if np.any(radius<1.e-14):
            raise ValueError("electrostatic potential is singular at a point nucleus")
        return (1/radius) @ self.z - self.electron_sources(spatial_rdm).potential(x)


def molecular_poisson_fields(z,positions,*,charge=0,shells=None,
                             tolerance=1.e-9,max_rank=None,max_orbitals=32):
    """Build certified Poisson channels by pivoted matrix-free charge Gram columns.

    Each normalized pair channel is a Gaussian charge distribution. Only its
    self-energy diagonal and selected Green-function columns are evaluated.
    For discarded positive-semidefinite tail R, the sector interaction norm
    is bounded by C(ne,2) * trace(R)/lambda_min(S)^2. Floating-point estimate.
    A rank cap that cannot meet the requested bound is rejected.
    """
    za = np.asarray(z); R = np.asarray(positions,float)
    if (za.ndim != 1 or not len(za) or not np.isfinite(za).all()
            or np.any(za != za.astype(int)) or np.any(za<=0)
            or R.shape != (len(za),3) or not np.isfinite(R).all()
            or int(charge)!=charge or not math.isfinite(tolerance) or tolerance<=0):
        raise ValueError("invalid molecular data")
    za = za.astype(int)
    shells = sto3g_s(za) if shells is None else tuple(shells)
    n = len(shells); ne = int(za.sum()-charge)
    if not 1<=n<=max_orbitals or not 1<=ne<=2*n or any(s.atom>=len(za) for s in shells):
        raise ValueError("invalid basis size/electron count")
    nuclear = 0.
    for i in range(len(za)):
        for j in range(i):
            d = np.linalg.norm(R[i]-R[j])
            if d < 1.e-14: raise ValueError("coincident nuclei")
            nuclear += za[i]*za[j]/d
    indices = tuple((i,j) for i in range(n) for j in range(i+1))
    S = np.zeros((n,n)); h = S.copy()
    pairs = []
    for i,j in indices:
        p,kin = _pair(shells[i],shells[j],R)
        S[i,j] = S[j,i] = p.charge
        h[i,j] = h[j,i] = kin-float(za @ p.potential(R))
        pairs.append(p)
    eig,U = np.linalg.eigh(S)
    if eig[0] < 1.e-8: raise ValueError("linearly dependent basis")
    X = (U/eig**.5) @ U.T
    h = X.T @ h @ X; h = (h+h.T)*.5
    # Weighted symmetric pair basis preserves the Frobenius trace norm.
    weight = np.array([1 if i==j else np.sqrt(2.) for i,j in indices])
    m = len(pairs)
    cap = m if max_rank is None else max_rank
    if not isinstance(cap,(int,np.integer)) or cap<0: raise ValueError("invalid field rank")
    cap=min(cap,m)
    diagonal = np.array([w*w*p.interaction(p) for w,p in zip(weight,pairs)])
    diag = diagonal.copy()
    L = np.empty((m,cap))
    # A one-electron sector has exactly zero two-body interaction.
    multiplier = comb(ne,2)/eig[0]**2
    rank=0
    if multiplier:
        while multiplier*diag.sum()>tolerance and rank<cap:
            k=int(np.argmax(diag))
            if diag[k]<=0: break
            col=np.array([w*weight[k]*p.interaction(pairs[k]) for w,p in zip(weight,pairs)])
            if rank: col -= L[:,:rank] @ L[k,:rank]
            L[:,rank]=col/np.sqrt(diag[k])
            diag-=L[:,rank]**2
            if diag.min() < -1.e-10*max(1.,diagonal.max()):
                raise RuntimeError("non-positive Poisson Gram residual")
            diag=np.maximum(diag,0);diag[k]=0
            rank+=1
    error=float(multiplier*diag.sum())
    if error>tolerance: raise RuntimeError("Poisson channel rank budget cannot certify interaction")
    factors=np.empty((rank,n,n))
    for k in range(rank):
        ao=np.zeros((n,n))
        for (i,j),v in zip(indices,L[:,k]/weight):
            ao[i,j]=ao[j,i]=v
        t=X.T @ ao @ X; factors[k]=(t+t.T)*.5
    return PoissonMolecule(za,R,shells,tuple(pairs),indices,S,X,h,float(nuclear),ne,
                           factors,error,rank,float(diag.sum()))


@dataclass
class QuantumPoissonResult:
    molecule: PoissonMolecule
    wavefunction: object
    certificate: object
    history: list

    def spin_rdm(self):
        from .correlation_field import one_rdm
        return one_rdm(self.wavefunction)

    def spatial_rdm(self):
        gamma=self.spin_rdm()
        return gamma[::2,::2]+gamma[1::2,1::2]

    def density(self,points):
        return self.molecule.electron_sources(self.spatial_rdm()).density(points)

    def potential(self,points):
        return self.molecule.electrostatic_potential(points,self.spatial_rdm())

    def amplitude(self,occupations):
        """Coefficient in interleaved spatial-orbital spin Fock convention."""
        if len(occupations)!=len(self.molecule.h) or any(x not in (0,1,2,3) for x in occupations):
            raise ValueError("invalid occupation string")
        value=np.ones((1,1))
        for tensor,k in zip(self.wavefunction.tensors,occupations):
            value=value @ tensor[:,k,:]
        return value.item()

    def coordinate_wavefunction(self,up_points,down_points,*,max_terms=10000):
        """Normalized fixed-spin coordinate wavefunction from Slater products.

        Auditing helper only: explicitly enumerates sector determinants and
        enforces a cap. Antisymmetric within each spin species. Coordinates
        are in bohr; this is a fixed spin component, not a spin eigenbasis.
        """
        from itertools import combinations
        up=np.asarray(up_points,float).reshape(-1,3)
        dn=np.asarray(down_points,float).reshape(-1,3)
        nu,nd=self.wavefunction.sector; n=len(self.molecule.h)
        if len(up)!=nu or len(dn)!=nd or comb(n,nu)*comb(n,nd)>max_terms:
            raise ValueError("coordinate readout sector or allocation cap exceeded")
        u=self.molecule.orbital_values(up); d=self.molecule.orbital_values(dn)
        total=0.
        for a in combinations(range(n),nu):
            for b in combinations(range(n),nd):
                occ=[int(i in a)+2*int(i in b) for i in range(n)]
                # Reorder interleaved creators to all-up followed by all-down.
                sign=(-1)**sum(j<i for i in a for j in b)
                total+=sign*self.amplitude(occ)*np.linalg.det(u[:,a])*np.linalg.det(d[:,b])
        return total/np.sqrt(math.factorial(nu)*math.factorial(nd))


def solve_poisson_quantum(molecule,*,spin=0,occupations=None,operator_options=None,**options):
    """Prepare field-channel MPO, then variational charge-MPS; no dense ERI.

    spin = N_alpha-N_beta. State is converged only when the inherited residual
    certificate passes. An externally established lower bound is still needed
    for an unconditional ground-state certificate.
    """
    from .correlation_field import ChargeMPO,solve_correlation_field,Q
    from .density_fitted_blocks import density_fitted_charge_mpo
    n=len(molecule.h); ne=molecule.electrons
    if n<2 or int(spin)!=spin or (ne+int(spin))%2:
        raise ValueError("MPS requires >=2 orbitals and valid integer spin projection")
    nu=(ne+int(spin))//2; nd=ne-nu
    if not (0<=nu<=n and 0<=nd<=n): raise ValueError("invalid spin sector")
    if occupations is None: occupations=[int(i<nu)+2*int(i<nd) for i in range(n)]
    if len(occupations)!=n or any(k not in (0,1,2,3) for k in occupations) or tuple(Q[list(occupations)].sum(0))!=(nu,nd):
        raise ValueError("occupations do not match spin sector")
    build=dict(operator_options or {})
    tolerance=options.get("tolerance",1.e-8)
    if not np.isfinite(tolerance) or tolerance<=0:
        raise ValueError("positive electronic tolerance required")
    if molecule.integral_error_bound>tolerance*.2:
        raise RuntimeError("Poisson field bound exceeds electronic error budget; rebuild at tighter tolerance")
    build.setdefault("tolerance",min(1.e-10,tolerance*.01))
    caps=(build.pop("max_rank"),) if "max_rank" in build else (32,64,128)
    operator_trials=[]
    for cap in caps:
        mpo=density_fitted_charge_mpo(molecule.h,molecule.factors,constant=molecule.nuclear,
                                      max_rank=cap,**build)
        err=mpo.operator_error_bound+molecule.integral_error_bound
        operator_trials.append(dict(operator_rank_budget=cap,operator_rank=mpo.rank,
                                    operator_error_bound=err,accepted=bool(err<=tolerance*.2)))
        if err<=tolerance*.2: break
    else:
        raise RuntimeError("tensor operator rank budget cannot certify electronic error: "+str(operator_trials))
    # The Poisson field error is rigorous in exact arithmetic on this fixed
    # electron-number sector, which is the only sector used by the solve.
    mpo=ChargeMPO(mpo.cores,mpo.charges,mpo.operator_error_bound+molecule.integral_error_bound)
    result=solve_correlation_field(mpo,occupations,**options)
    return QuantumPoissonResult(molecule,result.state,result.certificate,operator_trials+result.history)
