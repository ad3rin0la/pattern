"""Native variational two-site MPS sweeps for small real/complex Hamiltonians.

A Hamiltonian is a sum of product operators (an uncompressed MPO). No full
many-body coefficient tensor or Hamiltonian is constructed. Local effective
Hamiltonians are dense and explicitly size-capped. The caller supplies
Jordan-Wigner strings and symmetry penalties or an appropriate sector model.
This is a research reference, not a production quantum chemistry DMRG.
"""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class ProductTerm:
    coefficient: complex
    operators: tuple


def expectation(tensors, terms):
    value = tensors[0].new_zeros(())
    for term in terms:
        env = tensors[0].new_ones((1,1))
        for a,o in zip(tensors,term.operators):
            env = torch.einsum("ab,api,pq,bqj->ij",env,a.conj(),o,a)
        value = value + term.coefficient*env.squeeze()
    return value


def _effective(tensors, terms, i):
    a,b=tensors[i:i+2]
    dl,d1,_=a.shape
    _,d2,dr=b.shape
    size=dl*d1*d2*dr
    out=a.new_zeros((size,size))
    for term in terms:
        left=a.new_ones((1,1))
        for t,o in zip(tensors[:i],term.operators[:i]):
            left=torch.einsum("ab,api,pq,bqj->ij",left,t.conj(),o,t)
        right=a.new_ones((1,1))
        for t,o in reversed(list(zip(tensors[i+2:],term.operators[i+2:]))):
            right=torch.einsum("api,pq,bqj,ij->ab",t.conj(),o,t,right)
        block=torch.einsum("ab,pq,rs,ij->apribqsj",left,term.operators[i],term.operators[i+1],right)
        out=out+term.coefficient*block.reshape(size,size)
    if not torch.allclose(out,out.mH,atol=1e-8,rtol=1e-7):
        raise ValueError("effective Hamiltonian is not Hermitian")
    return (out+out.mH)*.5


def two_site_dmrg(terms, occupations, *, bond_dim=16, sweeps=8,
                  local_limit=1024, tolerance=1e-9):
    """Optimize a product-state initial MPS with alternating canonical sweeps.

    Returns energy, MPS tensors, and sweep energies. Local solves use eigh;
    convergence of energy is not a guarantee of the global ground state.
    """
    terms=tuple(terms)
    n=len(occupations)
    if n<2 or not terms or min(bond_dim,sweeps,local_limit)<1:
        raise ValueError("invalid variational problem")
    ref=terms[0].operators[0]
    dims=[o.shape[0] for o in terms[0].operators]
    if len(dims)!=n or any(len(t.operators)!=n for t in terms):
        raise ValueError("term/site count mismatch")
    for term in terms:
        if any(o.shape!=(d,d) or o.dtype!=ref.dtype or o.device!=ref.device
               for o,d in zip(term.operators,dims)):
            raise ValueError("inconsistent local operators")
    tensors=[]
    for d,k in zip(dims,occupations):
        if not 0<=k<d:
            raise ValueError("invalid occupation")
        a=ref.new_zeros((1,d,1)); a[0,k,0]=1; tensors.append(a)
    history=[]
    for _ in range(sweeps):
        for forward in (True,False):
            for i in (range(n-1) if forward else range(n-2,-1,-1)):
                a,b=tensors[i:i+2]
                dl,d1,_=a.shape; _,d2,dr=b.shape
                if dl*d1*d2*dr>local_limit:
                    raise ValueError("local dense eigensolve exceeds limit")
                _,v=torch.linalg.eigh(_effective(tensors,terms,i))
                u,s,vh=torch.linalg.svd(v[:,0].reshape(dl*d1,d2*dr),full_matrices=False)
                k=min(bond_dim,len(s))
                u,s,vh=u[:,:k],s[:k],vh[:k]
                s=s/torch.linalg.norm(s)
                if forward:
                    tensors[i]=u.reshape(dl,d1,k)
                    tensors[i+1]=(s[:,None]*vh).reshape(k,d2,dr)
                else:
                    tensors[i]=(u*s).reshape(dl,d1,k)
                    tensors[i+1]=vh.reshape(k,d2,dr)
        e=expectation(tensors,terms).real
        history.append(e)
        if len(history)>1 and abs(history[-1]-history[-2])<tolerance:
            break
    return history[-1], tensors, history


def fermion_string(n, factors, *, dtype=torch.float64, device=None):
    """Jordan-Wigner product operators for ordered (site, creation_bool) factors.

    Sites are spin orbitals with local basis empty, occupied. Factors multiply
    left-to-right as written. Number/spin-sector selection is caller-controlled.
    """
    eye=torch.eye(2,dtype=dtype,device=device)
    z=torch.diag(eye.new_tensor([1.,-1.]))
    annih=eye.new_tensor([[0.,1.],[0.,0.]])
    result=[eye.clone() for _ in range(n)]
    for p,create in factors:
        if not 0<=p<n: raise ValueError("spin orbital out of range")
        for i in range(p): result[i]=result[i]@z
        result[p]=result[p]@(annih.mH if create else annih)
    return tuple(result)


def su2_dmrg(hamiltonian, sites, positions, **kwargs):
    """Native spin-adapted tree sweeps; returns audited DMRGResult.

    Supports product terms and contiguous-tree MPOs. See compression/NATIVE_SU2_DMRG.md.
    """
    engine = kwargs.pop("engine", "reference")
    if engine == "native":
        from .compression.native_wigner import adaptive_native_dmrg
        return adaptive_native_dmrg(hamiltonian, sites, positions, **kwargs)
    if engine == "compiled":
        from .compression.compiled_wigner import adaptive_compiled_dmrg
        return adaptive_compiled_dmrg(hamiltonian, sites, positions, **kwargs)
    if engine == "reduced":
        from .compression.reduced_engine import adaptive_reduced_dmrg
        return adaptive_reduced_dmrg(hamiltonian, sites, positions, **kwargs)
    if engine != "reference":
        raise ValueError("unknown SU(2) engine")
    from .compression.su2_dmrg import adaptive_su2_dmrg
    return adaptive_su2_dmrg(hamiltonian, sites, positions, **kwargs)
