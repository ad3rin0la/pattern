"""Irreducible many-body reference expansions and hierarchical residuals."""
from itertools import combinations
import torch
from .global_cumulants import mobius_increments
from .global_tensor_operators import hierarchical_channels
from .sparse_cells import sparse_cells,displacement
from .multimodal_encoder import smoothstep

def fragment_increments(fragments,energy,max_order=6,*,max_subsets=100000):
    """Explicit reference expansion; callback receives union of atom sites.

    Each fragment must be disjoint, nonempty. Caller owns spin, charge,
    basis/BSSE and environment conventions for every subset.
    """
    from math import comb
    f=tuple(tuple(x) for x in fragments);n=len(f)
    if not f or any(not x for x in f) or len(set(i for x in f for i in x))!=sum(map(len,f)) or max_order<1:raise ValueError("invalid fragments")
    if sum(comb(n,k) for k in range(min(n,max_order)+1))>max_subsets:raise ValueError("reference subset cap")
    values={}
    for k in range(min(n,max_order)+1):
        for c in combinations(range(n),k):values[c]=energy(tuple(sorted(i for j in c for i in f[j])))
    return mobius_increments(values)

def local_weight(R,sites,r_on,r_off,cell=None):
    ids=list(sites);i,j=torch.triu_indices(len(ids),len(ids),1,device=R.device)
    d=displacement(R[ids][i]-R[ids][j],cell).square().sum(-1)
    return (1-smoothstep((d-r_on**2)/(r_off**2-r_on**2))).prod()

def global_channels(R,v,complex,max_order,*,r_on=4.,r_off=5.,local_order=None,local_cells=None,cell=None):
    """All distinct unordered cells, with exact smooth local complement.

    Owner CP coefficients are exact for the factorized tensor. Subtract
    the same tensor times local cutoff for EVERY local clique. Mixed
    cells retain 1-w_local; no distant tuple is discarded.
    """
    if not 0<=r_on<r_off or not 2<=max_order<=8:raise ValueError("invalid range/order")
    if R.shape!=(complex.natoms,3) or v.ndim!=2 or len(v)!=len(R):raise ValueError("invalid geometry/factors")
    total=hierarchical_channels(v,complex,max_order)
    # Always enumerate complete support rather than trust arbitrary local lists.
    if local_cells is not None:raise ValueError("global complement requires complete local support; do not supply a partial list")
    # Sparse enumerator currently caps order at six.
    local_order=max_order if local_order is None else min(local_order,max_order)
    if not 2<=local_order<=6:raise ValueError("local complement currently supports order <=6")
    sub={}
    for c in sparse_cells(R,r_off,local_order,cell=cell):
        owner=complex.interaction_owner(c).sites;k=len(c)-1
        key=(owner,k);val=local_weight(R,c,r_on,r_off,cell)*v[list(c)].prod(0)
        sub[key]=sub.get(key,0)+val
    return {s:torch.stack([a[k]-sub.get((s,k),0) if k else torch.zeros_like(a[0]) for k in range(max_order)]) for s,a in total.items()}

def dense_global_channels(R,v,complex,max_order,*,r_on=4.,r_off=5.,local_order=None,max_terms=100000,cell=None):
    """Independent exhaustive oracle for small systems."""
    from math import comb
    if sum(comb(len(R),k) for k in range(2,max_order+1))>max_terms:raise ValueError("dense oracle cap")
    local_order=max_order if local_order is None else min(local_order,max_order)
    out={c.sites:[v.new_zeros(v.shape[1]) for _ in range(max_order)] for c in complex.nodes()}
    for k in range(2,min(max_order,len(R))+1):
        for c in combinations(range(len(R)),k):
            s=complex.interaction_owner(c).sites
            out[s][k-1]=out[s][k-1]+(1-local_weight(R,c,r_on,r_off,cell) if k<=local_order else 1)*v[list(c)].prod(0)
    # The global model intentionally excludes one-body terms.
    return {s:torch.stack(a) for s,a in out.items()}
