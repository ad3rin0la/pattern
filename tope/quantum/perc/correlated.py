"""Native molecular Hamiltonian and MPS RDMs in interleaved spin-orbital order.

Spatial ERIs use chemists' convention. Product terms are not compressed MPOs.
Exact U(1)xU(1) sector sweeps use matrix-free local Lanczos through SciPy.
"""
from itertools import product
import numpy as np
import torch
from scipy.sparse.linalg import LinearOperator,eigsh
from .mps_solver import ProductTerm,fermion_string,expectation
from .compression.mpo import MPO


def molecular_terms(h,eri,*,threshold=0.):
    if not isinstance(eri,torch.Tensor): raise TypeError("use factorized MPO construction for compressed ERIs")
    n=len(h);m=2*n
    if h.shape!=(n,n) or eri.shape!=(n,n,n,n) or threshold<0:
        raise ValueError("invalid spatial integrals")
    def term(c,f):
        return ProductTerm(c.item(),fermion_string(m,f,dtype=h.dtype,device=h.device))
    terms=[]
    for p,q in product(range(n),repeat=2):
        if abs(h[p,q])>threshold:
            for s in range(2):
                terms.append(term(h[p,q],[(2*p+s,True),(2*q+s,False)]))
    for p,q,r,s in product(range(n),repeat=4):
        v=.5*eri[p,q,r,s]
        if abs(v)>threshold:
            for a,b in product(range(2),repeat=2):
                terms.append(term(v,[(2*p+a,True),(2*r+b,True),(2*s+b,False),(2*q+a,False)]))
    if not terms: terms.append(ProductTerm(0.,tuple(torch.eye(2,dtype=h.dtype,device=h.device) for _ in range(m))))
    return tuple(terms)


def ao_to_mo(h,eri,C):
    return C.T@h@C, (eri.transform(C) if hasattr(eri,"transform") else torch.einsum("pqrs,pa,qb,rc,sd->abcd",eri,C,C,C,C))


def reduced_density_matrices(tensors,*,two_body=True,max_spin_orbitals=16):
    """gamma[p,q]=<a†p aq>; Gamma[p,q,r,s]=<a†p a†q as ar>."""
    n=len(tensors);ref=tensors[0]
    if n>max_spin_orbitals: raise ValueError("RDM output size cap exceeded")
    def value(f):
        return expectation(tensors,[ProductTerm(1.,fermion_string(n,f,dtype=ref.dtype,device=ref.device))])
    one=ref.new_zeros((n,n))
    for p,q in product(range(n),repeat=2): one[p,q]=value([(p,True),(q,False)])
    if not two_body: return one,None
    two=ref.new_zeros((n,)*4)
    for p,q,r,s in product(range(n),repeat=4):
        if p!=q and r!=s:
            two[p,q,r,s]=value([(p,True),(q,True),(s,False),(r,False)])
    return one,two


def _local_terms(tensors,terms,i):
    a=tensors[i];out=[]
    for term in terms:
        left=a.new_ones((1,1));right=a.new_ones((1,1))
        for t,o in zip(tensors[:i],term.operators[:i]):
            left=torch.einsum("ab,api,pq,bqj->ij",left,t.conj(),o,t)
        for t,o in reversed(list(zip(tensors[i+2:],term.operators[i+2:]))):
            right=torch.einsum("api,pq,bqj,ij->ab",t.conj(),o,t,right)
        out.append((term.coefficient,left,term.operators[i],term.operators[i+1],right))
    return out


def _add(a,b): return (a[0]+b[0],a[1]+b[1])
def _sub(a,b): return (a[0]-b[0],a[1]-b[1])
def _occ(p): return (p//2,p%2)


def _split_spin_sites(tensors):
    """Split spatial sites into alpha/beta sites for the existing RDM API."""
    out=[]
    for a in tensors:
        dl,_,dr=a.shape
        u,s,vh=torch.linalg.svd(a.reshape(dl*2,2*dr),full_matrices=False)
        k=len(s)
        out.extend((u.reshape(dl,2,k),(s[:,None]*vh).reshape(k,2,dr)))
    return out


def sector_dmrg(terms,occupations,*,bond_dim=32,sweeps=8,tolerance=1e-9,local_limit=50000, restart=None):
    """Real CPU exact N_alpha,N_beta sweeps over spatial orbital sites.

    Input product terms and returned MPS use interleaved spin orbitals.
    Spatial sites are grouped internally so number-conserving electron hops
    across adjacent orbitals remain accessible. Assumes a sector-conserving
    Hermitian Hamiltonian. Sector block SVD, matrix-free local solves, no
    global dense state. Uncompressed product terms limit scaling.
    """
    is_mpo=isinstance(terms,MPO)
    m=len(occupations)
    if m<2 or m%2 or any(p not in (0,1) for p in occupations) or min(bond_dim,sweeps,local_limit)<1:
        raise ValueError("invalid sector problem")
    if is_mpo:
        if len(terms.cores)!=m: raise ValueError("site count mismatch")
        ref=terms.cores[0];grouped=terms.group_spin_pairs()
    else:
        terms=tuple(terms)
        if not terms: raise ValueError("empty Hamiltonian")
        ref=terms[0].operators[0]
        if any(len(t.operators)!=m or any(o.shape!=(2,2) or o.dtype!=ref.dtype or o.device!=ref.device for o in t.operators) for t in terms):
            raise ValueError("inconsistent product terms")
        grouped=tuple(ProductTerm(t.coefficient,tuple(torch.kron(t.operators[i].contiguous(),t.operators[i+1].contiguous()) for i in range(0,m,2))) for t in terms)
    if ref.dtype!=torch.float64 or ref.device.type!="cpu": raise ValueError("real CPU float64 required")
    def energy(psi): return grouped.expectation(psi).real if is_mpo else expectation(psi,grouped).real
    occ=[2*occupations[i]+occupations[i+1] for i in range(0,m,2)]
    n=len(occ);bonds=[[(0,0)]];tensors=[]
    for p in occ:
        a=ref.new_zeros(1,4,1);a[0,p,0]=1;tensors.append(a)
        bonds.append([_add(bonds[-1][0],_occ(p))])
    if n==1:
        out=_split_spin_sites(tensors);e=energy(tensors)
        return e,out,[e]
    # A private per-trajectory dictionary retains right-canonical spatial sites
    # and their charge labels. Never infer charges from spin-site SVD gauges.
    signature = (n, bonds[-1][0], bond_dim)
    warm = restart is not None and restart.get("signature") == signature
    if warm:
        tensors = list(restart["sites"])
        bonds = list(restart["charges"])
    history=[]
    for _ in range(sweeps):
        for forward in (True,False):
            for i in (range(n-1) if forward else range(n-2,-1,-1)):
                dl=len(bonds[i]);dr=len(bonds[i+2])
                shape=(dl,4,4,dr);size=dl*16*dr
                if size>local_limit: raise ValueError("local tensor exceeds cap")
                rows=[_add(a,_occ(p)) for a in bonds[i] for p in range(4)]
                cols=[_sub(b,_occ(q)) for q in range(4) for b in bonds[i+2]]
                indices=torch.tensor([r*len(cols)+c for r,a in enumerate(rows) for c,b in enumerate(cols) if a==b],dtype=torch.long)
                if not len(indices): raise RuntimeError("empty sector")
                local=grouped.local_action(tensors,i) if is_mpo else _local_terms(tensors,grouped,i)
                def matvec(v):
                    x=ref.new_zeros(size);x[indices]=torch.as_tensor(v,dtype=ref.dtype)
                    x=x.reshape(shape)
                    if is_mpo:
                        y=local(x)
                    else:
                        y=torch.zeros_like(x)
                        for w,L,A,B,R in local:
                            y+=w*torch.einsum("ab,pq,rs,ij,bqsj->apri",L,A,B,R,x)
                    return y.flatten()[indices].detach().numpy()
                if len(indices)==1:
                    vec=np.ones(1)
                elif len(indices)==2:
                    dense=np.column_stack([matvec(v) for v in np.eye(2)])
                    _,ev=np.linalg.eigh(dense);vec=ev[:,0]
                else:
                    op=LinearOperator((len(indices),len(indices)),matvec=matvec,dtype=np.float64)
                    seed = None
                    if warm:
                        pair = torch.tensordot(tensors[i], tensors[i+1], dims=1)
                        seed = pair.flatten()[indices].detach().numpy()
                        # Preserve overlap with sectors absent in the previous solution.
                        seed = seed + np.random.default_rng(i).normal(0, 1e-6, seed.shape)
                    _,ev=eigsh(op,k=1,which="SA",tol=tolerance,v0=seed);vec=ev[:,0]
                x=ref.new_zeros(size);x[indices]=torch.from_numpy(vec);x=x.reshape(dl*4,4*dr)
                blocks=[];singular=[]
                for charge in sorted(set(rows)&set(cols)):
                    rr=[j for j,q in enumerate(rows) if q==charge];cc=[j for j,q in enumerate(cols) if q==charge]
                    u,s,vh=torch.linalg.svd(x[rr][:,cc],full_matrices=False)
                    blocks.append((charge,rr,cc,u,s,vh))
                    singular.extend((float(v),len(blocks)-1,j) for j,v in enumerate(s))
                keep=sorted(singular,reverse=True)[:bond_dim]
                norm=sum(v*v for v,_,_ in keep)**.5
                if norm==0: raise RuntimeError("zero retained norm")
                U=ref.new_zeros(dl*4,len(keep));V=ref.new_zeros(len(keep),4*dr);charges=[]
                for idx,(v,k,j) in enumerate(keep):
                    charge,rr,cc,u,s,vh=blocks[k]
                    U[rr,idx]=u[:,j]*(1 if forward else v/norm)
                    V[idx,cc]=vh[j]*(v/norm if forward else 1)
                    charges.append(charge)
                tensors[i]=U.reshape(dl,4,len(keep));tensors[i+1]=V.reshape(len(keep),4,dr);bonds[i+1]=charges
        e=energy(tensors);history.append(e)
        if len(history)>1 and abs(history[-1]-history[-2])<tolerance: break
    if restart is not None and len(history)>1 and abs(history[-1]-history[-2])<tolerance:
        restart.update(signature=signature, sites=tuple(t.detach().clone() for t in tensors),
                       charges=tuple(tuple(b) for b in bonds))
    return history[-1],_split_spin_sites(tensors),history


def molecular_su2_dmrg(terms, occupations, positions, *, twoS, **kwargs):
    """Spin-adapted molecular tree DMRG on native spin-orbital terms/MPOs.

    Occupations determine N and M; twoS fixes total spin. Returns DMRGResult.
    """
    from .spinor import SpinorHamiltonian
    if isinstance(terms, SpinorHamiltonian):
        if len(occupations) != 2 * len(terms.bundle.frames) or len(positions) != len(terms.bundle.frames):
            raise ValueError("spinor orbital count mismatch")
        terms = terms.terms()
    engine = kwargs.pop("engine", "reference")
    if engine == "native":
        from .compression.native_wigner import molecular_native_dmrg
        return molecular_native_dmrg(terms, occupations, positions, twoS=twoS, **kwargs)
    if engine == "compiled":
        from .compression.compiled_wigner import molecular_compiled_dmrg
        return molecular_compiled_dmrg(terms, occupations, positions, twoS=twoS, **kwargs)
    if engine == "reduced":
        from .compression.reduced_engine import molecular_reduced_dmrg
        return molecular_reduced_dmrg(terms, occupations, positions, twoS=twoS, **kwargs)
    if engine != "reference":
        raise ValueError("unknown SU(2) engine")
    from .compression.su2_dmrg import molecular_su2_dmrg as solve
    return solve(terms, occupations, positions, twoS=twoS, **kwargs)
