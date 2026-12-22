"""Bounded, certified arithmetic over Q for sparse structural columns.

Physical floating coefficients never enter the finite fields. A modular
independence witness and an exact rational spanning identity together certify
rank over Q. No assumption about generic primes or rational molecular integrals.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import gcd, isqrt, lcm, log
from numbers import Integral
from types import MappingProxyType


def rational(value):
    if not isinstance(value, (Integral, Fraction)):
        raise TypeError("structural coefficients must be integers or Fractions")
    return Fraction(int(value)) if isinstance(value, Integral) else value


def clean(columns):
    return tuple({k: a for k, v in c.items() if (a := rational(v))}
                 for c in columns)


def projective_height(values):
    """Log maximum primitive integer coordinate, in the given rational frame."""
    v = tuple(map(rational, values))
    if not any(v):
        raise ValueError("height of zero is undefined")
    d = lcm(*(a.denominator for a in v))
    nums = [int(d*a) for a in v]
    return log(max(map(abs, nums)) // gcd(*nums))


def _prime(p):
    return isinstance(p, int) and p >= 2 and all(p % d for d in range(2, isqrt(p)+1))


def _eliminate(columns, p, budget):
    """Sparse column echelon; p=None uses exact fractions for fallback."""
    pivots, rows, coordinates = [], [], []
    zero = 0 if p else Fraction(0)

    def reduce(x):
        return x % p if p else x

    for j, c in enumerate(columns):
        v = ({k: int(a.numerator * pow(a.denominator, -1, p) % p)
              for k, a in c.items()} if p else dict(c))
        v = {k: x for k, x in v.items() if x}
        coeff = [zero] * len(pivots)
        for key, row, relation in rows:
            a = v.get(key, zero)
            if not a:
                continue
            for i, b in enumerate(relation):
                coeff[i] = reduce(coeff[i] + a*b)
            for k, b in row.items():
                t = reduce(v.get(k, zero) - a*b)
                if t:
                    v[k] = t
                else:
                    v.pop(k, None)
            if len(v) + sum(len(r)+len(q) for _, r, q in rows) > budget:
                raise ValueError("arithmetic elimination workspace exceeded")
        if v:
            key = next(iter(v))
            inv = pow(v[key], -1, p) if p else 1/v[key]
            rows.append((key, {k: reduce(b*inv) for k, b in v.items()},
                         [reduce(-b*inv) for b in coeff]+[inv]))
            pivots.append(j)
            coeff = [zero]*(len(pivots)-1)+[1]
        coordinates.append(coeff)
        if sum(len(r)+len(q) for _, r, q in rows)+len(pivots)*len(columns) > budget:
            raise ValueError("arithmetic elimination workspace exceeded")
    return tuple(pivots), tuple(tuple(c[i] if i<len(c) else zero for c in coordinates)
                                for i in range(len(pivots)))


def rational_reconstruct(a, modulus):
    """Symmetric bounded reconstruction; raises if no candidate in the bound."""
    if modulus < 2:
        raise ValueError("modulus must exceed one")
    a %= modulus
    bound = isqrt(modulus//2)
    r0, r1, t0, t1 = modulus, a, 0, 1
    while abs(r1) > bound:
        q = r0//r1
        r0, r1, t0, t1 = r1, r0-q*r1, t1, t0-q*t1
    if not t1 or abs(t1)>bound or gcd(r1,t1)!=1 or (r1-a*t1)%modulus:
        raise ValueError("rational reconstruction not yet certified")
    return Fraction(r1, t1)


def _verify(columns, pivots, coords, budget):
    if len(coords) != len(pivots) or any(len(r)!=len(columns) for r in coords):
        return False
    for j, col in enumerate(columns):
        v = dict(col)
        for i, pivot in enumerate(pivots):
            a = coords[i][j]
            if not a:
                continue
            for k, b in columns[pivot].items():
                x = v.get(k, 0)-a*b
                if x:
                    v[k] = x
                else:
                    v.pop(k, None)
            if len(v)>budget:
                raise ValueError("exact verification workspace exceeded")
        if v:
            return False
    return True


@dataclass(frozen=True)
class DependencyCertificate:
    pivots: tuple
    coordinates: tuple
    input_count: int
    primes_used: tuple
    primes_skipped: tuple
    method: str
    modulus: int

    @property
    def rank(self):
        return len(self.pivots)


def discover_dependencies(columns, *, primes=(101,103,107,109,113,127,131,137),
                          max_entries=100000, exact_fallback=True):
    """Multi-prime discovery + CRT + rational reconstruction + exact verification.

    Exceptional primes are skipped or separated by their pivot pattern. Any
    modular pivot set proving independence and exactly spanning the input is
    sufficient. A bounded exact Q fallback is explicit in the certificate.
    """
    c = clean(columns)
    if max_entries < 1 or sum(map(len,c)) > max_entries:
        raise ValueError("arithmetic input budget exceeded")
    primes = tuple(primes)
    if len(set(primes))!=len(primes) or any(not _prime(p) for p in primes):
        raise ValueError("distinct primes required")
    # Keep the highest rank and lexicographically earliest greedy pivots;
    # a bad prime can have the correct rank but later pivots. Rejected primes are
    # not asserted to be mathematically bad, only incompatible with this CRT.
    best, residues, modulus, used, skipped = None, (), 1, [], []
    for p in primes:
        if any(a.denominator%p==0 for col in c for a in col.values()):
            skipped.append(p)
            continue
        piv, coord = _eliminate(c,p,max_entries)
        if best is None or len(piv)>len(best) or (len(piv)==len(best) and piv<best):
            skipped.extend(used)
            best, residues, modulus, used = piv, coord, p, [p]
        elif piv != best:
            skipped.append(p)
            continue
        else:
            inv = pow(modulus,-1,p)
            residues = tuple(tuple(a+modulus*((b-a)*inv%p) for a,b in zip(x,y))
                             for x,y in zip(residues,coord))
            modulus *= p
            used.append(p)
        try:
            reconstructed = tuple(tuple(rational_reconstruct(x,modulus) for x in r)
                                  for r in residues)
        except ValueError:
            continue
        if _verify(c,best,reconstructed,max_entries):
            return DependencyCertificate(best,reconstructed,len(c),tuple(used),
                                         tuple(skipped),"modular",modulus)
    if not exact_fallback:
        raise ValueError("no verified modular reconstruction within prime budget")
    piv, coord = _eliminate(c,None,max_entries)
    if not _verify(c,piv,coord,max_entries):
        raise RuntimeError("exact dependency verification failed")
    return DependencyCertificate(piv,coord,len(c),tuple(used),tuple(skipped),
                                 "exact-fallback",modulus)


@dataclass(frozen=True)
class GeneratorModule:
    """Reusable immutable sparse rational operator frame, not physical weights."""
    columns: tuple
    certificate: DependencyCertificate

    @classmethod
    def build(cls, columns, **options):
        c = clean(columns)
        cert = discover_dependencies(c, **options)
        return cls(tuple(MappingProxyType(col) for col in c), cert)

    @property
    def basis(self):
        return tuple(self.columns[i] for i in self.certificate.pivots)

    def coordinate_map(self, like):
        """Sparse numerical realization of the certified structural map."""
        import torch
        row,col,vals=[],[],[]
        for i,r in enumerate(self.certificate.coordinates):
            for j,v in enumerate(r):
                if v:
                    row.append(i);col.append(j);vals.append(float(v))
        idx=torch.tensor([row,col],dtype=torch.long,device=like.device)
        return torch.sparse_coo_tensor(idx,like.new_tensor(vals),
                   (self.certificate.rank,len(self.columns)),check_invariants=True).coalesce()

    def reduce(self, coefficients):
        """Differentiable linear coordinate reduction; final axis is input."""
        import torch
        if (coefficients.ndim<1 or coefficients.shape[-1]!=len(self.columns)
                or not (coefficients.is_floating_point() or coefficients.is_complex())):
            raise ValueError("coefficient dimension/dtype mismatch")
        if not self.basis:
            return coefficients[..., :0]
        C = coefficients.new_tensor([[float(x) for x in row]
                                     for row in self.certificate.coordinates])
        return coefficients @ C.T

    def coordinates_of(self, other, **options):
        """Express external exact columns in this basis or reject missing modes."""
        c = clean(other)
        cert = discover_dependencies((*self.basis, *c), **options)
        if cert.pivots != tuple(range(len(self.basis))):
            raise ValueError("target generators lie outside the transferable frame")
        return tuple(row[len(self.basis):] for row in cert.coordinates)

    def product_table(self, multiply, **options):
        """Exact closure in this basis under caller-supplied word multiplication.

        multiply(a,b) returns a sparse rational column. Noncommutative order
        is preserved. Raises if the algebra is not closed.
        """
        products = []
        budget = options.get("max_entries",100000)
        if len(self.basis)**2>budget:
            raise ValueError("product table budget exceeded")
        count = 0
        for a in self.basis:
            for b in self.basis:
                col = {}
                for u,x in a.items():
                    for v,y in b.items():
                        for w,z in multiply(u,v).items():
                            count += 1
                            if count>budget:
                                raise ValueError("product table budget exceeded")
                            col[w] = col.get(w,0)+x*y*rational(z)
                products.append(col)
        return self.coordinates_of(products, **options)
