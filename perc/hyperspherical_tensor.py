"""Recursive angular tensor networks and analytic polynomial reference kernels.

No full harmonic-sector matrices are formed by AngularTree or AngularMPO.
Coordinate leaves carry local degree 0/1; internal tensors are keyed by
(Ka,Kb,n), K=Ka+Kb+2n. Multiplicity axes are compressed independently.
The polynomial recoupling kernel works on selected modes with explicit
term budgets; it is not a universal polynomial-cost SO(d) algorithm.
"""
from functools import lru_cache
from math import lgamma, exp, comb
from dataclasses import dataclass
import torch
from .hyperspherical import leaves, degree, _radial_coupling, _coupling_coeffs


@dataclass
class AngularTree:
    tree: object
    blocks: dict
    # blocks[node][(Ka,Kb,n)] -> [left rank,right rank,parent rank]
    # leaf blocks[leaf][K] -> [rank], root output is a degree->amplitude map

    def amplitudes(self,x):
        """Evaluate solid harmonics in a compressed tree, batched in x.
        For angular functions pass unit x; root rank is not squeezed.
        """
        def visit(t):
            if isinstance(t,int):
                return {k:(x[...,t,None] if k==1 else torch.ones_like(x[...,t,None]))*v
                        for k,v in self.blocks[t].items() if k in (0,1)}
            a,b=visit(t[0]),visit(t[1])
            ia,ib=leaves(t[0]),leaves(t[1])
            u=x[...,list(ia)].square().sum(-1)
            v=x[...,list(ib)].square().sum(-1)
            out={}
            for (ka,kb,n),C in self.blocks[t].items():
                if ka not in a or kb not in b:
                    raise ValueError("missing child degree")
                k=ka+kb+2*n
                z=torch.einsum("...a,...b,abc->...c",a[ka],b[kb],C)
                z=z*_radial_coupling(u,v,len(ia),len(ib),ka,kb,n)[...,None]
                out[k]=out[k]+z if k in out else z
            return out
        return visit(self.tree)

    def overlap(self,other):
        """Exact recursive sphere inner product per root degree, using
        orthogonality of normalized Jacobi coupling channels.
        No quadrature or enumeration of multiplicities.
        """
        if self.tree!=other.tree:
            raise ValueError("common coordinate tree required")
        def visit(t):
            A,B=self.blocks[t],other.blocks[t]
            if isinstance(t,int):
                return {k:a.conj()[:,None]*B[k][None,:] for k,a in A.items() if k in B}
            L,R=visit(t[0]),visit(t[1])
            out={}
            for (ka,kb,n),a in A.items():
                key=(ka,kb,n)
                if key not in B or ka not in L or kb not in R:continue
                k=ka+kb+2*n
                z=torch.einsum("abc,ad,be,def->cf",a.conj(),L[ka],R[kb],B[key])
                out[k]=out[k]+z if k in out else z
            return out
        return visit(self.tree)

    def parameter_count(self):
        return sum(v.numel() for b in self.blocks.values() for v in b.values())


def _add(p,q):
    out=dict(p)
    for a,v in q.items():out[a]=out.get(a,0)+v
    return out


def _mul(p,q,budget):
    out={}
    for a,v in p.items():
        for b,w in q.items():
            c=tuple(i+j for i,j in zip(a,b))
            out[c]=out.get(c,0)+v*w
            if len(out)>budget:raise ValueError("polynomial term budget exceeded")
    return out


def _power(p,n,d,budget):
    out={(0,)*d:1.}
    for _ in range(n):out=_mul(out,p,budget)
    return out


def harmonic_polynomial(tree,label,d,*,budget=100000):
    """Analytic homogeneous Cartesian polynomial for a selected mode."""
    if isinstance(tree,int):
        a=[0]*d;a[tree]=label
        if label not in (0,1):raise ValueError("invalid leaf")
        return {tuple(a):1.}
    a,b,n=label
    ia,ib=leaves(tree[0]),leaves(tree[1])
    def radius(ids):
        out={}
        for i in ids:
            e=[0]*d;e[i]=2;out[tuple(e)]=1.
        return out
    u,v=radius(ia),radius(ib)
    coeff,norm=_coupling_coeffs(len(ia),len(ib),degree(a),degree(b),n)
    f={}
    for j,c in enumerate(coeff):
        p=_mul(_power(u,j,d,budget),_power(v,n-j,d,budget),budget)
        f=_add(f,{e:norm*c*w for e,w in p.items()})
        if len(f)>budget:raise ValueError("polynomial term budget exceeded")
    return _mul(_mul(harmonic_polynomial(tree[0],a,d,budget=budget),
                     harmonic_polynomial(tree[1],b,d,budget=budget),budget),f,budget)


@lru_cache(maxsize=65536)
def sphere_moment(powers):
    """Exact normalized sphere monomial integral (gamma ratios)."""
    if any(k%2 for k in powers):return 0.
    d=len(powers)
    return exp(lgamma(d/2)-lgamma((d+sum(powers))/2)+
               sum(lgamma((k+1)/2)-lgamma(.5) for k in powers))


def polynomial_overlap(p,q):
    return sum(v*w*sphere_moment(tuple(i+j for i,j in zip(a,b)))
               for a,v in p.items() for b,w in q.items())


def rotate_polynomial(p,Q,*,budget=100000):
    """Analytic substitution p(Q x), differentiable in Q."""
    d=len(Q)
    rows=[]
    for i in range(d):
        row={}
        for j in range(d):
            a=[0]*d;a[j]=1;row[tuple(a)]=Q[i,j]
        rows.append(row)
    out={}
    for a,v in p.items():
        z={(0,)*d:v}
        for j,k in enumerate(a):
            if k:z=_mul(z,_power(rows[j],k,d,budget),budget)
        out=_add(out,z)
        if len(out)>budget:raise ValueError("rotation term budget exceeded")
    return out


def analytic_recoupling(source,target,source_labels,target_labels,Q,*,budget=100000):
    """Selected-sector coefficients by exact monomial integration.
    No collocation or fitted transformation. Rectangular projections are
    not unitary; callers must audit norm loss or expand retained modes.
    """
    d=len(leaves(source))
    if Q.shape!=(d,d) or not torch.allclose(Q.detach().mT@Q.detach(),torch.eye(d,dtype=Q.dtype,device=Q.device),atol=1e-9,rtol=0):
        raise ValueError("orthogonal coordinate transformation required")
    A=[harmonic_polynomial(source,l,d,budget=budget) for l in source_labels]
    B=[rotate_polynomial(harmonic_polynomial(target,l,d,budget=budget),Q,budget=budget) for l in target_labels]
    return torch.stack([torch.stack([Q.new_zeros(())+polynomial_overlap(a,b) for b in B]) for a in A])


def plane_rotate(p,a,b,theta,*,budget=100000):
    """Analytic two-plane rotation without expanding unrelated coordinates."""
    out={}
    c,s=torch.cos(theta),torch.sin(theta)
    for e,v in p.items():
        m,n=e[a],e[b]
        for i in range(m+1):
            for j in range(n+1):
                f=list(e);f[a]=i+j;f[b]=m+n-i-j;f=tuple(f)
                z=v*comb(m,i)*comb(n,j)*c.pow(i+n-j)*s.pow(m-i+j)*(-1)**(m-i)
                out[f]=out.get(f,0)+z
                if len(out)>budget:raise ValueError("plane term budget exceeded")
    return out


@dataclass
class AngularMPO:
    """Sum of product operators on ordered local coefficient axes.
    Each factor is a sparse-degree-compatible local matrix supplied by
    caller. Contract with TT cores without a global matrix or state.
    This is a factorized angular operator interface, not automatic
    factorization of the molecular Coulomb kernel.
    """
    terms: tuple  # (scalar, tuple of local matrices)

    def expectation(self,bra,ket):
        if len(bra)!=len(ket) or not bra:raise ValueError("TT mismatch")
        result=bra[0].new_zeros(())
        for w,ops in self.terms:
            if len(ops)!=len(bra):raise ValueError("operator length mismatch")
            env=bra[0].new_ones((1,1))
            for A,O,B in zip(bra,ops,ket):
                env=torch.einsum("ab,aic,ij,bjd->cd",env,A.conj(),O,B)
            if env.shape!=(1,1):raise ValueError("open TT boundary")
            result=result+w*env[0,0]
        return result

    def apply(self,cores):
        """Exact sum-of-products application as a block-sum TT.
        Rank grows with number of terms; round independently afterwards.
        """
        if not cores or not self.terms:raise ValueError("empty operator")
        paths=[]
        for w,ops in self.terms:
            if len(ops)!=len(cores):raise ValueError("operator length mismatch")
            path=[torch.einsum("ij,ajb->aib",O,A) for O,A in zip(ops,cores)]
            path[0]=w*path[0];paths.append(path)
        if len(cores)==1:return [sum(p[0] for p in paths)]
        out=[torch.cat([p[0] for p in paths],dim=2)]
        for j in range(1,len(cores)-1):
            # block diagonal along left/right bonds, physical axis unchanged
            out.append(torch.stack([torch.block_diag(*(p[j][:,i,:] for p in paths))
                                    for i in range(paths[0][j].shape[1])],dim=1))
        out.append(torch.cat([p[-1] for p in paths],dim=0))
        return out


def degree_block(operator,output_degrees,input_degrees,allowed_changes):
    """Explicit degree selection mask; K need not be conserved."""
    a=torch.as_tensor(output_degrees,device=operator.device)
    b=torch.as_tensor(input_degrees,device=operator.device)
    if operator.shape!=(len(a),len(b)):raise ValueError("degree axis mismatch")
    delta=a[:,None]-b[None,:]
    mask=torch.zeros_like(delta,dtype=torch.bool)
    for k in allowed_changes:mask=mask|(delta==k)
    return operator*mask


def tt_round(cores,max_rank,*,absolute_tol=0.):
    """Right canonicalization followed by left SVD truncation.
    Reports root-sum-square discarded singular values (absolute norm).
    Fixed rank planning only; not a differentiable moving chart.
    """
    if not cores or max_rank<1 or absolute_tol<0:
        raise ValueError("invalid rounding controls")
    if cores[0].shape[0]!=1 or cores[-1].shape[-1]!=1:
        raise ValueError("open TT boundary")
    A=[v.clone() for v in cores]
    for i in range(len(A)-1,0,-1):
        l,p,r=A[i].shape
        Q,R=torch.linalg.qr(A[i].reshape(l,p*r).mH,mode="reduced")
        A[i]=Q.mH.reshape(Q.shape[1],p,r)
        A[i-1]=torch.einsum("aib,bc->aic",A[i-1],R.mH)
    error=A[0].real.new_zeros(())
    local_tol=absolute_tol/(max(1,len(A)-1)**.5)
    for i in range(len(A)-1):
        l,p,r=A[i].shape
        U,s,Vh=torch.linalg.svd(A[i].reshape(l*p,r),full_matrices=False)
        k=min(max_rank,len(s))
        for j in range(1,k+1):
            if float(s[j:].norm().detach())<=local_tol:
                k=j;break
        error=error+s[k:].square().sum()
        A[i]=U[:,:k].reshape(l,p,k)
        A[i+1]=torch.einsum("ab,bic->aic",s[:k,None]*Vh[:k],A[i+1])
    return A,error.sqrt()


def tt_overlap(bra,ket):
    if len(bra)!=len(ket) or not bra:raise ValueError("TT mismatch")
    env=bra[0].new_ones((1,1))
    for a,b in zip(bra,ket):
        env=torch.einsum("ab,aic,bid->cd",env,a.conj(),b)
    if env.shape!=(1,1):raise ValueError("open TT boundary")
    return env[0,0]


def tt_residual(operator,cores):
    """Matrix-free Rayleigh quotient and residual norm, no state expansion.
    Cancellation near zero residual limits attainable relative accuracy.
    """
    norm=tt_overlap(cores,cores).real
    if norm<=0:raise ValueError("zero norm")
    action=operator.apply(cores)
    energy=tt_overlap(cores,action)/norm
    h2=tt_overlap(action,action).real/norm
    return energy, (h2-energy.abs().square()).clamp_min(0).sqrt()
