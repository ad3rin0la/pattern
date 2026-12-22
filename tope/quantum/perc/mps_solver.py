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


class _SweepEnvironments:
    """Cache contractions outside the active bond, one batch axis per term."""

    def __init__(self, terms, tensors, execution, *, plan=None, coefficients=None, graph=None, mixed=False, contraction_atol=1e-10):
        self.graph, self.mixed, self.contraction_atol = graph, mixed, contraction_atol
        if plan is not None:
            self.ops, self.weights = plan.ops, plan.weights(coefficients)
        else:
            self.ops = [execution.tensor(torch.stack(site)) for site in
                        zip(*(term.operators for term in terms))]
            self.weights = execution.tensor(torch.stack([
                torch.as_tensor(t.coefficient) if isinstance(t.coefficient, torch.Tensor)
                else torch.tensor(float(t.coefficient), dtype=torch.double) for t in terms
            ]))
        n = len(tensors)
        self.left = [None] * (n + 1)
        self.right = [None] * (n + 1)
        self.left[0] = self.right[n] = self.weights.new_ones((len(self.weights), 1, 1))
        for j in reversed(range(2, n)):
            self.advance(j, tensors[j], False)

    def advance(self, j, a, forward):
        if forward:
            self.left[j+1] = torch.einsum("tab,api,tpq,bqj->tij",
                                          self.left[j], a, self.ops[j], a)
        else:
            self.right[j] = torch.einsum("api,tpq,bqj,tij->tab",
                                         a, self.ops[j], a, self.right[j+1])

    def effective(self, i):
        # Contract the term axis by GEMM without a batch of dense Hamiltonians.
        l = torch.einsum("tab,tpq->tapbq", self.left[i], self.ops[i])
        r = torch.einsum("trs,tij->trisj", self.ops[i+1], self.right[i+2])
        a, b = l.shape[1]*l.shape[2], r.shape[1]*r.shape[2]
        from .resident import audited_weighted_product, bounded_weighted_product
        if self.mixed == 'bounded':
            h, _, _ = bounded_weighted_product(l.flatten(1), r.flatten(1), self.weights,
                                               atol=self.contraction_atol)
        else:
            h, _, _ = audited_weighted_product(l.flatten(1), r.flatten(1), self.weights,
                                               graph=self.graph, mixed=self.mixed,
                                               atol=self.contraction_atol)
        h = h.reshape(a,a,b,b).transpose(1,2).reshape(a*b,a*b)
        tol = 2e-5 if h.dtype == torch.float32 else 1e-8
        if not torch.allclose(h, h.T, atol=tol, rtol=tol):
            raise ValueError("effective Hamiltonian is not Hermitian")
        return (h + h.T) * .5


def two_site_dmrg(terms, occupations, *, bond_dim=16, sweeps=8,
                  local_limit=1024, tolerance=1e-9, execution=None, initial_tensors=None,
                  coefficients=None, graph=None, mixed=False, contraction_atol=1e-10):
    """Optimize a product-state initial MPS with alternating canonical sweeps.

    Returns energy, MPS tensors, and sweep energies. Local solves use eigh;
    convergence of energy is not a guarantee of the global ground state.
    """
    from .resident import ProductPlan
    plan = terms if isinstance(terms, ProductPlan) else None
    if plan is not None:
        if execution is not plan.execution or coefficients is None:
            raise ValueError("compiled plan requires its original execution and coefficients")
        terms = ()
    else:
        terms = tuple(terms)
        if coefficients is not None:
            raise ValueError("explicit coefficients require a ProductPlan")
    if execution is None and (graph is not None or mixed or initial_tensors is not None):
        raise ValueError("resident options require explicit execution")
    if graph is None and execution is not None:
        graph = getattr(execution, 'graph', None)
    n=len(occupations)
    if n<2 or (not terms and plan is None) or min(bond_dim,sweeps,local_limit)<1:
        raise ValueError("invalid variational problem")
    ref=plan.ops[0][0] if plan is not None else terms[0].operators[0]
    dims=plan.dims if plan is not None else [o.shape[0] for o in terms[0].operators]
    if len(dims)!=n or any(len(t.operators)!=n for t in terms):
        raise ValueError("term/site count mismatch")
    for term in terms:
        if any(o.shape!=(d,d) or o.dtype!=ref.dtype or o.device!=ref.device
               for o,d in zip(term.operators,dims)):
            raise ValueError("inconsistent local operators")
    if execution is not None:
        ref = execution.tensor(ref)
    tensors=[]
    for d,k in zip(dims,occupations):
        if not 0<=k<d:
            raise ValueError("invalid occupation")
        a=ref.new_zeros((1,d,1)); a[0,k,0]=1; tensors.append(a)
    if initial_tensors is not None:
        tensors = [execution.tensor(t.detach()).clone() for t in initial_tensors]
        if (len(tensors) != n or any(t.ndim != 3 or t.shape[1] != d or
                not torch.isfinite(t).all() for t,d in zip(tensors,dims)) or
                tensors[0].shape[0] != 1 or tensors[-1].shape[-1] != 1 or
                any(a.shape[-1] != b.shape[0] for a,b in zip(tensors,tensors[1:]))):
            raise ValueError("invalid recycled MPS")
        # Right-canonicalize before the first left-to-right variational sweep.
        for j in reversed(range(1,n)):
            dl,d,dr = tensors[j].shape
            mat = tensors[j].reshape(dl,d*dr).T
            if mat.device.type == "mps":
                q,r = map(execution.tensor, torch.linalg.qr(mat.cpu().double()))
            else:
                q,r = torch.linalg.qr(mat)
            tensors[j] = q.T.reshape(q.shape[1],d,dr)
            tensors[j-1] = tensors[j-1] @ r.T
        norm = torch.linalg.vector_norm(tensors[0])
        if not torch.isfinite(norm) or norm <= 0:
            raise ValueError("zero recycled MPS")
        tensors[0] = tensors[0] / norm
    env = _SweepEnvironments(terms, tensors, execution, plan=plan,
        coefficients=coefficients, graph=graph, mixed=mixed,
        contraction_atol=contraction_atol) if execution is not None else None
    history=[]
    for _ in range(sweeps):
        for forward in (True,False):
            for i in (range(n-1) if forward else range(n-2,-1,-1)):
                a,b=tensors[i:i+2]
                dl,d1,_=a.shape; _,d2,dr=b.shape
                if dl*d1*d2*dr>local_limit:
                    raise ValueError("local dense eigensolve exceeds limit")
                if env is None:
                    _,v=torch.linalg.eigh(_effective(tensors,terms,i))
                else:
                    _,v=execution.eigh(env.effective(i))
                state=v[:,0].reshape(dl*d1,d2*dr)
                if env is not None and state.device.type == "mps":
                    u,s,vh=map(execution.tensor, torch.linalg.svd(state.cpu().double(), full_matrices=False))
                else:
                    u,s,vh=torch.linalg.svd(state,full_matrices=False)
                k=min(bond_dim,len(s))
                u,s,vh=u[:,:k],s[:k],vh[:k]
                s=s/torch.linalg.norm(s)
                if forward:
                    tensors[i]=u.reshape(dl,d1,k)
                    tensors[i+1]=(s[:,None]*vh).reshape(k,d2,dr)
                else:
                    tensors[i]=(u*s).reshape(dl,d1,k)
                    tensors[i+1]=vh.reshape(k,d2,dr)
                if env is not None:
                    j = i if forward else i+1
                    env.advance(j, tensors[j], forward)
        if env is None:
            e=expectation(tensors,terms).real
        else:
            env.advance(0, tensors[0], False)
            e=env.weights @ env.right[0].flatten()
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
    if engine == "arithmetic":
        from .arithmetic.compiler import solve_arithmetic_dmrg
        return solve_arithmetic_dmrg(hamiltonian, sites, positions, **kwargs)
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
