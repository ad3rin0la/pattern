"""Exact structural compilation for the native product-operator Hamiltonian IR.

The finite-dimensional product words are expanded in independently certified
local linear bases, not the global Hilbert space. Runtime coefficients remain
floating-point tensors. The compiler is deliberately bounded; factorized MPO
and arbitrary learned local matrices remain on the existing solver paths.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import product
import math
import torch
from .exact import GeneratorModule
from ..mps_solver import ProductTerm, fermion_string


def _matrix_column(matrix, max_denominator):
    if matrix.ndim!=2 or matrix.shape[0]!=matrix.shape[1] or not matrix.shape[0]:
        raise ValueError("square local matrix required")
    if matrix.requires_grad or matrix.is_complex() or not torch.isfinite(matrix).all():
        raise ValueError("fixed finite real structural factors required")
    values=matrix.detach().cpu().tolist()
    col={}
    for i,row in enumerate(values):
        for j,x in enumerate(row):
            a=Fraction(x)
            # Check the exact represented value; never approximate/rationalize.
            if a.denominator>max_denominator:
                raise ValueError("local factor not an allowed exact dyadic structural number")
            if a:
                col[i,j]=a
    return col


@dataclass
class ArithmeticHamiltonian:
    """Reusable structural plan; shapes and coefficient order are fixed."""
    module: GeneratorModule
    factors: tuple
    coefficients: torch.Tensor
    local_ranks: tuple
    coordinate_map: torch.Tensor

    @classmethod
    def compile(cls, terms, *, max_entries=100000, max_denominator=65536,
                primes=(101,103,107,109,113,127,131,137), exact_fallback=True):
        if hasattr(terms,"cores"):
            raise TypeError("arithmetic compilation requires product terms, not MPOs")
        terms=tuple(terms)
        if not terms or not terms[0].operators or max_denominator<1:
            raise ValueError("nonempty product Hamiltonian required")
        n=len(terms[0].operators)
        if len(terms)*n>max_entries:
            raise ValueError("product inventory budget exceeded")
        if any(len(t.operators)!=n for t in terms):
            raise ValueError("term/site mismatch")
        like=torch.as_tensor(terms[0].operators[0])
        if not like.is_floating_point():
            raise ValueError("structural floating local matrices required")
        factors=tuple(tuple(torch.as_tensor(o).to(device=like.device)
                            for o in t.operators) for t in terms)
        if any(o.dtype!=like.dtype or o.shape!=factors[0][i].shape
               for row in factors for i,o in enumerate(row)):
            raise ValueError("uniform floating dtype and fixed local dimensions required")
        if sum(o.numel() for row in factors for o in row)>max_entries:
            raise ValueError("local factor inventory budget exceeded")
        options=dict(max_entries=max_entries,primes=primes,exact_fallback=exact_fallback)
        locals_, ranks = [], []
        for i in range(n):
            # Deduplicate identical local matrices before modular elimination.
            unique, keys, ids = [], {}, []
            for row in factors:
                c=_matrix_column(row[i],max_denominator)
                key=tuple(c.items())
                if key not in keys:
                    keys[key]=len(unique)
                    unique.append(c)
                ids.append(keys[key])
            local=GeneratorModule.build(unique,**options)
            ranks.append(local.certificate.rank)
            C=local.certificate.coordinates
            locals_.append([tuple((a,r[j]) for a,r in enumerate(C) if r[j])
                            for j in ids])
        cols=[]
        count=0
        for j in range(len(terms)):
            rows=[site[j] for site in locals_]
            count+=math.prod(map(len,rows))
            if count>max_entries:
                raise ValueError("product-word expansion budget exceeded")
            cols.append({tuple(i for i,_ in z):math.prod(v for _,v in z)
                         for z in product(*rows)})
        module=GeneratorModule.build(cols,**options)
        coefficients=torch.stack([torch.as_tensor(t.coefficient,dtype=None,device=like.device)
                                  if torch.is_tensor(t.coefficient)
                                  else torch.as_tensor(t.coefficient,dtype=like.dtype,device=like.device)
                                  for t in terms])
        if (coefficients.ndim!=1 or coefficients.is_complex() or not torch.isfinite(coefficients).all()):
            raise ValueError("finite real scalar physical coefficients required")
        coefficients=coefficients.to(like.dtype)
        fixed=tuple(tuple(o.detach().clone() for o in factors[i])
                    for i in module.certificate.pivots)
        # Keep one identity word for the valid zero-algebra case.
        if not fixed:
            fixed=(tuple(torch.eye(o.shape[0],dtype=like.dtype,device=like.device)
                         for o in factors[0]),)
        return cls(module,fixed,coefficients,tuple(ranks),module.coordinate_map(coefficients))

    def weights(self, coefficients=None):
        c=self.coefficients if coefficients is None else coefficients
        if (c.ndim!=1 or c.is_complex() or not torch.isfinite(c).all()
                or c.dtype!=self.coefficients.dtype or c.device!=self.coefficients.device):
            raise ValueError("expected matching real finite coefficient vector")
        if c.shape!=(len(self.module.columns),):
            raise ValueError("coefficient inventory mismatch")
        if not self.module.basis:
            return c[:0]
        return torch.sparse.mm(self.coordinate_map,c[:,None]).squeeze(-1)

    def terms(self, coefficients=None):
        c=self.weights(coefficients)
        if not len(c):
            # Differentiable zero if upstream coefficients are live.
            original=self.coefficients if coefficients is None else coefficients
            c=(original.sum()*0).reshape(1)
        return self._materialize(c)

    def _materialize(self,c):
        if not torch.isfinite(c).all():
            raise ValueError("nonfinite reconstructed physical coefficient")
        return tuple(ProductTerm(v,o) for v,o in zip(c,self.factors))

    def sphere(self,coefficients=None):
        """Continuous amplitude and reduced direction, in the structural frame."""
        from .sphere import polar_coefficients
        return polar_coefficients(self.weights(coefficients))

    def spherical_terms(self,radius,direction):
        """Instantiate the same compiler plan from a live hyperspherical chart."""
        from .sphere import polar_coefficients
        r,u=polar_coefficients(direction)
        if (direction.ndim!=1 or len(direction)!=self.module.certificate.rank
                or direction.dtype!=self.coefficients.dtype
                or direction.device!=self.coefficients.device or direction.is_complex()
                or radius.numel()!=1 or radius.dtype!=direction.dtype
                or radius.device!=direction.device or not torch.isfinite(radius).all()
                or (radius<0).any() or not torch.allclose(r,torch.ones_like(r),
                     atol=32*torch.finfo(r.dtype).eps,rtol=0)):
            raise ValueError("invalid real structural coefficient sphere")
        # Preserve both radius and angular gradients. This normalizes only the
        # coefficient representation, not the operator or its physical state.
        return self._materialize(radius.reshape(())*u)

    def solve(self, sites, positions, *, coefficients=None, coefficient_sphere=None, **options):
        """Run existing spin-adapted geometric tree DMRG on compiled words."""
        from ..compression.su2_dmrg import adaptive_su2_dmrg
        if coefficient_sphere is not None and coefficients is not None:
            raise ValueError("specify coefficients or a coefficient sphere, not both")
        terms=(self.spherical_terms(*coefficient_sphere) if coefficient_sphere is not None
               else self.terms(coefficients))
        return adaptive_su2_dmrg(terms,sites,positions,**options)


def compile_fermion_hamiltonian(n_spin_orbitals, words, *, dtype=torch.float64, **options):
    """Unified arbitrary-order fermion-word front end.

    words contains (physical coefficient, ordered (spin_orbital, creation_bool)
    factors). Supply explicit adjoints and number/spin-symmetric sums for
    SU(2) DMRG. No replacement of the physical Hamiltonian is inferred.
    """
    if not isinstance(n_spin_orbitals,int) or n_spin_orbitals<1:
        raise ValueError("positive spin-orbital count required")
    terms=[]
    for c,word in words:
        word=tuple(word)
        if any(type(i) is not int or type(create) is not bool or not 0<=i<n_spin_orbitals
               for i,create in word):
            raise ValueError("invalid fermion word")
        terms.append(ProductTerm(c,fermion_string(n_spin_orbitals,word,dtype=dtype)))
    return ArithmeticHamiltonian.compile(terms,**options)


def solve_arithmetic_dmrg(hamiltonian, sites, positions, *, arithmetic_options=None, **options):
    plan=ArithmeticHamiltonian.compile(hamiltonian,**(arithmetic_options or {}))
    return plan.solve(sites,positions,**options)


def molecular_arithmetic_dmrg(terms, occupations, positions, *, twoS,
                              arithmetic_options=None, **options):
    from ..compression.su2_dmrg import molecular_su2_dmrg
    plan=ArithmeticHamiltonian.compile(terms,**(arithmetic_options or {}))
    return molecular_su2_dmrg(plan.terms(),occupations,positions,twoS=twoS,**options)


def compile_connected_interactions(n_spatial, interactions, *, one_body=None,
                                   constant=0., dtype=torch.float64, **options):
    """Compile explicit Hermitian, number/Sz-conserving many-body interactions.

    Compatible with the (rows, cols, coupling) convention of the separate
    effective-interaction HF development branch. A k-body channel is
    g*(O+O†)/2, O=a†_rows[0] ... a†_rows[k-1] a_cols[k-1] ... a_cols[0].
    No ERI or pairwise decomposition is required. An optional real symmetric
    spatial one-body matrix is repeated in both spin channels. Total-spin
    invariance of the combined Hamiltonian is a separate physical condition.
    """
    if type(n_spatial) is not int or n_spatial<1:
        raise ValueError("positive spatial orbital count required")
    n=2*n_spatial
    words=[(constant,())]
    if one_body is not None:
        h=torch.as_tensor(one_body)
        if (h.shape!=(n_spatial,n_spatial) or h.is_complex()
                or not torch.isfinite(h).all() or not torch.allclose(h,h.T,atol=0,rtol=0)):
            raise ValueError("real symmetric one-body matrix required")
        for i in range(n_spatial):
            for j in range(n_spatial):
                for spin in (0,1):
                    words.append((h[i,j],((2*i+spin,True),(2*j+spin,False))))
    for rows,cols,g in interactions:
        rows,cols=tuple(rows),tuple(cols)
        if (not rows or len(rows)!=len(cols) or len(set(rows))!=len(rows)
                or len(set(cols))!=len(cols)
                or any(type(i) is not int or not 0<=i<n for i in rows+cols)
                or sum(i%2 for i in rows)!=sum(i%2 for i in cols)):
            raise ValueError("distinct number- and Sz-conserving fermion index lists required")
        word=lambda a,b: tuple((i,True) for i in a)+tuple((i,False) for i in reversed(b))
        if rows==cols:
            words.append((g,word(rows,cols)))
        else:
            words.extend(((g/2,word(rows,cols)),(g/2,word(cols,rows))))
    return compile_fermion_hamiltonian(n,words,dtype=dtype,**options)
