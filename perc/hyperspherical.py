"""Hyperspherical geometry for PERC (Fano et al., J Phys B 32 R1, 1999).

Mass-normalized internal coordinates; real, probability-measure normalized
harmonics. Recursive Cartesian splitting into one-dimensional leaves.
This module does NOT replace the orbital-space SU(2) fermion solver.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
import torch
from scipy.special import binom, betaln


def leaves(tree):
    if isinstance(tree, int):
        return (tree,)
    if not isinstance(tree, tuple) or len(tree) != 2:
        raise ValueError("binary tuple tree required")
    return leaves(tree[0]) + leaves(tree[1])


def balanced(ids):
    ids = tuple(ids)
    if not ids:
        raise ValueError("empty tree")
    if len(ids) == 1:
        return ids[0]
    mid = len(ids) // 2
    return balanced(ids[:mid]), balanced(ids[mid:])


def jacobi_matrix(masses, tree):
    """Rows map ordinary Cartesian positions to mass-normalized coordinates.
    Fixed masses and tree; T diag(1/m) T^T = I/sum(m).
    """
    m = torch.as_tensor(masses)
    if not m.is_floating_point():
        m = m.double()
    if m.ndim != 1 or len(m) < 2 or not torch.isfinite(m).all() or (m <= 0).any():
        raise ValueError("positive finite masses required")
    if sorted(leaves(tree)) != list(range(len(m))):
        raise ValueError("tree must contain every particle once")
    rows = []
    def visit(t):
        if isinstance(t, int):
            w = torch.nn.functional.one_hot(torch.tensor(t, device=m.device), len(m)).to(m)
            return m[t], w
        a, wa = visit(t[0])
        b, wb = visit(t[1])
        rows.append(torch.sqrt(a*b/((a+b)*m.sum()))*(wa-wb))
        return a+b, (a*wa+b*wb)/(a+b)
    visit(tree)
    return torch.stack(rows)


def jacobi_coordinates(positions, masses, tree):
    r = torch.as_tensor(positions)
    if not r.is_floating_point() or r.ndim != 2 or r.shape[1] != 3:
        raise ValueError("floating (N,3) positions required")
    T = jacobi_matrix(torch.as_tensor(masses).to(r), tree)
    if T.shape[1] != len(r):
        raise ValueError("mass/position mismatch")
    return T @ r


def jacobi_rotation(masses, source, target):
    """Exact coordinate change Q from source to target; target = Q @ source."""
    A = jacobi_matrix(masses, source)
    B = jacobi_matrix(masses, target)
    m = torch.as_tensor(masses).to(A)
    return (B*(m.sum()/m)) @ A.mT


def hyperradius(x):
    return torch.linalg.vector_norm(x.reshape(-1))


def degree(label):
    return label if isinstance(label, int) else degree(label[0])+degree(label[1])+2*label[2]


def harmonic_dimension(d, k):
    if d < 1 or k < 0:
        raise ValueError("invalid dimension or degree")
    if d == 1:
        return int(k in (0, 1))
    return math.comb(k+d-1,k)-(math.comb(k+d-3,k-2) if k >= 2 else 0)


def harmonic_labels(tree, k):
    """Lazy recursive coupling, no global monomial or harmonic enumeration."""
    if k < 0:
        return
    if isinstance(tree, int):
        if k in (0,1):
            yield k
        return
    for n in range(k//2+1):
        for ka in range(k-2*n+1):
            kb = k-2*n-ka
            for a in harmonic_labels(tree[0],ka):
                for b in harmonic_labels(tree[1],kb):
                    yield (a,b,n)


@lru_cache(maxsize=4096)
def _coupling_coeffs(da, db, ka, kb, n):
    # P_n^(alpha,beta)(cos 2t) multiplied by (rA^2+rB^2)^n.
    alpha, beta = kb+db/2-1, ka+da/2-1
    coeff = tuple(float(binom(n+alpha,j)*binom(n+beta,n-j)*(-1)**(n-j))
                  for j in range(n+1))
    # Probability measure on sphere: u=rA^2 ~ Beta(da/2,db/2).
    # Jacobi norm times u^ka(1-u)^kb; n=0 special avoids 0*inf for d=2.
    if n == 0:
        lognorm = betaln(beta+1,alpha+1)-betaln(da/2,db/2)
    else:
        lognorm = (math.lgamma(n+alpha+1)+math.lgamma(n+beta+1)
                   -math.lgamma(n+1)-math.lgamma(n+alpha+beta+1)
                   -math.log(2*n+alpha+beta+1)-betaln(da/2,db/2))
    return coeff, math.exp(-.5*lognorm)


def _radial_coupling(u,v,da,db,ka,kb,n):
    coeff, norm = _coupling_coeffs(da,db,ka,kb,n)
    return norm*sum(c*u.pow(j)*v.pow(n-j) for j,c in enumerate(coeff))


def solid_harmonic(x, tree, label):
    """Evaluate one homogeneous harmonic without angular singularities."""
    if isinstance(tree,int):
        if label not in (0,1):
            raise ValueError("invalid leaf degree")
        return torch.ones_like(x[...,tree]) if label == 0 else x[...,tree]
    a,b,n = label
    ia,ib = leaves(tree[0]),leaves(tree[1])
    u=x[...,list(ia)].square().sum(-1)
    v=x[...,list(ib)].square().sum(-1)
    return (solid_harmonic(x,tree[0],a)*solid_harmonic(x,tree[1],b)
            *_radial_coupling(u,v,len(ia),len(ib),degree(a),degree(b),n))


def evaluate(x,tree,labels):
    """Selected solid harmonics; use unit x for angular harmonics."""
    return torch.stack([solid_harmonic(x,tree,l) for l in labels],dim=-1)


@dataclass(frozen=True)
class Recoupling:
    matrix: torch.Tensor
    orthogonality_error: float
    interpolation_error: float
    condition: float


def recouple(source, target, k, Q, *, max_modes=256, seed=7, tol=1e-9):
    """Bounded reference for exact finite-sector recoupling, numerically
    evaluated by overdetermined polynomial interpolation and independent
    validation. Q maps source coordinates to target coordinates.
    Y_target(Q x) = Y_source(x) @ D. No truncated-sector unitarity claim.
    CPU float64 reference, not a production large-K kernel.
    """
    d=len(leaves(source))
    if sorted(leaves(source))!=list(range(d)) or sorted(leaves(target))!=list(range(d)):
        raise ValueError("incompatible coordinate trees")
    g=harmonic_dimension(d,k)
    if g<1 or g>max_modes:
        raise ValueError("recoupling mode budget exceeded")
    Q=torch.as_tensor(Q,dtype=torch.double,device="cpu")
    if Q.shape!=(d,d) or not torch.allclose(Q.mT@Q,torch.eye(d,dtype=Q.dtype),atol=tol,rtol=0):
        raise ValueError("orthogonal coordinate map required")
    a,b=tuple(harmonic_labels(source,k)),tuple(harmonic_labels(target,k))
    if len(a)!=g or len(b)!=g:
        raise RuntimeError("harmonic count mismatch")
    rng=torch.Generator().manual_seed(seed)
    x=torch.randn(max(64,4*g),d,generator=rng,dtype=Q.dtype)
    x=x/torch.linalg.vector_norm(x,dim=-1,keepdim=True)
    A=evaluate(x,source,a)
    B=evaluate(x@Q.mT,target,b)
    s=torch.linalg.svdvals(A)
    cond=float(s[0]/s[-1])
    if not math.isfinite(cond) or cond>1e7:
        raise RuntimeError("ill-conditioned recoupling")
    D=torch.linalg.lstsq(A,B,driver="gelsd").solution
    uerr=float(torch.linalg.matrix_norm(D.mT@D-torch.eye(g,dtype=D.dtype)))
    y=torch.randn(max(64,2*g),d,generator=rng,dtype=Q.dtype)
    y=y/torch.linalg.vector_norm(y,dim=-1,keepdim=True)
    err=float(torch.linalg.matrix_norm(evaluate(y,source,a)@D-evaluate(y@Q.mT,target,b))
              /torch.linalg.matrix_norm(evaluate(y@Q.mT,target,b)))
    if max(uerr,err)>tol:
        raise RuntimeError("recoupling failed independent audit")
    return Recoupling(D,uerr,err,cond)


def invariant_stalk(positions,masses,kmax):
    """Fixed-width rotation/permutation-invariant spectral features.
    [R, 1, pair-averaged normalized zonal harmonics at K=2,4,...].
    Pair projection spans three internal dimensions. Degree 2 may cancel
    in equal-mass systems; this is a deliberately incomplete scalar basis.
    No angular information is available at total coincidence (reject).
    """
    r=torch.as_tensor(positions)
    m=torch.as_tensor(masses).to(r)
    if (r.ndim!=2 or r.shape[1]!=3 or m.shape!=(len(r),)
        or len(r)<1 or not r.is_floating_point() or not torch.isfinite(r).all()
        or not torch.isfinite(m).all() or (m<=0).any() or kmax<0):
        raise ValueError("invalid stalk input")
    if len(r)==1:
        return torch.stack([r.sum()*0,r.new_ones(()),*[r.sum()*0 for _ in range(kmax//2)]])
    R=hyperradius(jacobi_coordinates(r,m,balanced(range(len(r)))))
    if not bool(R.detach()>0):
        raise ValueError("coincident cell has undefined angles")
    d=3*(len(r)-1)
    if d==3:
        return torch.stack([R,r.new_ones(()),*[R*0 for _ in range(kmax//2)]])
    i,j=torch.triu_indices(len(r),len(r),offset=1,device=r.device)
    u=(m[i]*m[j]/(m[i]+m[j])/m.sum())*(r[i]-r[j]).square().sum(-1)/R.square()
    v=1-u
    return torch.stack([R,r.new_ones(()),*[_radial_coupling(u,v,3,d-3,0,0,n).mean()
                for n in range(1,kmax//2+1)]])


def spectral_features(positions,masses,cells,kmax):
    """Existing EnergeticSheafModel feature dictionary; caller owns units."""
    r=torch.as_tensor(positions)
    m=torch.as_tensor(masses).to(r)
    return {tuple(c):invariant_stalk(r[list(c)],m[list(c)],kmax) for c in cells}


def compress_split(tensor, split, rank):
    """SVD reference at a tree edge; returns factors and discarded norm.
    Intended for offline/fixed-chart topology planning, not MD rank switches.
    """
    if not 0<split<tensor.ndim or rank<1:
        raise ValueError("invalid split or rank")
    a,b=tensor.shape[:split],tensor.shape[split:]
    U,s,V=torch.linalg.svd(tensor.reshape(math.prod(a),math.prod(b)),full_matrices=False)
    k=min(rank,len(s))
    return U[:,:k].reshape(*a,k),(s[:k,None]*V[:k]).reshape(k,*b),torch.linalg.vector_norm(s[k:])


def casimir(d,k):
    return k*(k+d-2)


def angular_operator(values, potential, weights):
    """Galerkin potential including off-diagonal K channels.
    Caller supplies converged angular quadrature weights and basis values.
    """
    if values.ndim!=2 or potential.shape!=(len(values),) or weights.shape!=(len(values),):
        raise ValueError("quadrature shape mismatch")
    return values.mH@((potential*weights)[:,None]*values)


def spectral_preconditioner(radius,d,degrees,*,mass=1.,shift=1.):
    """Atomic units, positive regularized inverse angular kinetic diagonal."""
    if mass<=0 or shift<=0 or not bool(radius.detach()>0):
        raise ValueError("positive mass, radius and shift required")
    k=torch.as_tensor(degrees).to(radius)
    return (shift+(k*(k+d-2)+(d-1)*(d-3)/4)/(2*mass*radius.square())).reciprocal()
