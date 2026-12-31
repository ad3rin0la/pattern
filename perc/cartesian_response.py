"""Symmetric Cartesian energy Taylor tensors in a dimensionless field.

E(R,f)=E0+sum_j T_j:f^j, f=F/Fscale. Physical energy derivatives
are j! T_j/Fscale^j. All tensor axes are laboratory Cartesian axes.
"""
import itertools,math
import torch

def symmetrize(T):
    return sum(T.permute(p) for p in itertools.permutations(range(T.ndim)))/math.factorial(T.ndim)

def outer(*xs):
    y=xs[0]
    for x in xs[1:]:y=torch.tensordot(y,x,dims=0)
    return y

def tensor_basis(v,Q,j):
    I=torch.eye(3,dtype=v.dtype,device=v.device)
    if j==1:return (v,)
    if j==2:return (Q,I,outer(v,v))
    if j==3:return (symmetrize(outer(v,Q)),symmetrize(outer(v,I)),outer(v,v,v))
    if j==4:return (symmetrize(outer(Q,Q)),symmetrize(outer(Q,I)),symmetrize(outer(I,I)),symmetrize(outer(v,v,Q)),outer(v,v,v,v))
    raise ValueError("field degree must be 1..4")

def field_energy(tensors,f):
    e=f.sum()*0
    for T in tensors:
        x=T
        for _ in range(T.ndim):x=torch.tensordot(x,f,dims=([-1],[0]))
        e=e+x
    return e

def monomials(max_order=4):
    return [(a,b,k-a-b) for k in range(max_order+1) for a in range(k+1) for b in range(k-a+1)]

def field_design(points):
    p=torch.as_tensor(points,dtype=torch.double)
    if p.ndim!=2 or p.shape[1]!=3:raise ValueError("Cartesian fields required")
    ex=monomials()
    return torch.stack([p[:,0]**a*p[:,1]**b*p[:,2]**c for a,b,c in ex],1)

def fit_field_tensors(points,energies,*,max_condition=1e6):
    """Overdetermined polynomial fit; report conditioning and residual.

    This estimates derivatives at finite field, not exact Taylor data.
    Repeat with decreasing fields to check truncation convergence.
    """
    X=field_design(points);y=torch.as_tensor(energies,dtype=X.dtype)
    if y.shape!=(len(X),) or not torch.isfinite(y).all():raise ValueError("invalid field energies")
    s=torch.linalg.svdvals(X);cond=float(s[0]/s[-1])
    if len(X)<X.shape[1] or cond>max_condition:raise ValueError("ill-conditioned field design")
    c=torch.linalg.lstsq(X,y).solution;ex=dict(zip(monomials(),c));T=[]
    for k in range(1,5):
        t=y.new_zeros((3,)*k)
        for ix in itertools.product(range(3),repeat=k):
            a=tuple(ix.count(j) for j in range(3))
            t[ix]=ex[a]*math.prod(math.factorial(i) for i in a)/math.factorial(k)
        T.append(t)
    return T,dict(condition=cond,fit_rmse=float((X@c-y).square().mean().sqrt()),constant=float(c[0]))


def weighted_tensor_basis(V,Q,w,j):
    """Contract rank channels first; symmetrize only the final 3^j tensor."""
    I=torch.eye(3,dtype=V.dtype,device=V.device)
    if j==1:return torch.einsum("r,ri->i",w[:,0],V)
    if j==2:return torch.einsum("r,rij->ij",w[:,0],Q)+w[:,1].sum()*I+torch.einsum("r,ri,rj->ij",w[:,2],V,V)
    if j==3:
        a=torch.einsum("r,ri,rjk->ijk",w[:,0],V,Q)
        b=torch.einsum("r,ri,jk->ijk",w[:,1],V,I)
        c=torch.einsum("r,ri,rj,rk->ijk",w[:,2],V,V,V)
        return symmetrize(a+b+c)
    if j==4:
        a=torch.einsum("r,rij,rkl->ijkl",w[:,0],Q,Q)
        b=torch.einsum("r,rij,kl->ijkl",w[:,1],Q,I)
        c=w[:,2].sum()*outer(I,I)
        d=torch.einsum("r,ri,rj,rkl->ijkl",w[:,3],V,V,Q)
        e=torch.einsum("r,ri,rj,rk,rl->ijkl",w[:,4],V,V,V,V)
        return symmetrize(a+b+c+d+e)
    raise ValueError("invalid response degree")
