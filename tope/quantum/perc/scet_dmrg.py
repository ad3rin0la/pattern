"""SCET orbital correlation feedback into existing native SU(2) searches."""
import math
import torch
from .adaptive_complex import AdaptiveComplex
from .hierarchical_partition import correlation_hierarchy

def spin_tree_from_complex(complex,correlation):
    """Use correlation and active hyperedges to build an actual binary orbital tree."""
    a=torch.as_tensor(correlation,dtype=torch.float64).detach().cpu().clone()
    if a.shape!=(complex.nsites,complex.nsites) or not torch.isfinite(a).all() or (a<0).any() or not torch.allclose(a,a.T):
        raise ValueError("invalid orbital affinities")
    a=a/max(float(a.max()),1e-30)
    for c in complex.active:
        if len(c)>1:
            for i in c:
                for j in c:
                    if i!=j:a[i,j]+=1./(len(c)-1)
    hierarchy=correlation_hierarchy(a.numpy())
    def convert(c):
        if not c.children:
            if len(c.sites)!=1:raise ValueError("orbital leaf must be singleton")
            return c.sites[0]
        return tuple(convert(d) for d in c.children)
    return convert(hierarchy.root)

def scet_schmidt_search(source,positions,*,target,native_kernel,correlation=None,cells=(),
                        max_topologies=3,correlation_threshold=.05,audit_reference=None,**options):
    """Rebuild and optimize native SU(2) trees, all against one reference.

    The existing joint_schmidt_search varies state/Schmidt ranks. SCET uses
    pilot orbital information to propose another tree and interaction cells.
    No claim of lossless warm transfer across arbitrary trees.
    """
    from .compression.spin_tree import balanced,trees
    from .compression.operator_schmidt import joint_schmidt_search
    from .compression.weighted_complementary import orbital_information
    if max_topologies<1 or not math.isfinite(correlation_threshold) or correlation_threshold<0:
        raise ValueError("invalid SCET DMRG controls")
    if "tree" in options:raise ValueError("SCET owns candidate trees")
    if source.n<2:raise ValueError("at least two spatial orbitals required")
    x=torch.as_tensor(positions,dtype=torch.float64).detach().cpu()
    if x.shape!=(source.n,3):raise ValueError("orbital centroids required")
    cells=tuple(s for s in AdaptiveComplex.build(source.n,cells).active if len(s)>1)
    pilot_tree=balanced(range(source.n))
    pilot=joint_schmidt_search(source,x,target=target,native_kernel=native_kernel,tree=pilot_tree,
                              audit_reference=audit_reference,correlation=correlation,cells=cells,**options)
    truth=pilot[4]
    a=orbital_information(pilot[0]) if correlation is None else torch.as_tensor(correlation,dtype=torch.float64)
    a=a.detach().cpu()
    if a.shape!=(source.n,source.n) or not torch.isfinite(a).all() or (a<0).any() or not torch.allclose(a,a.T):raise ValueError("invalid orbital affinities")
    edges=[(i,j) for i in range(source.n) for j in range(i+1,source.n) if float(a[i,j])>correlation_threshold]
    c=AdaptiveComplex.build(source.n,tuple(cells)+tuple(edges))
    active=tuple(sorted(s for s in c.active if len(s)>1))
    proposals=[spin_tree_from_complex(c,a),*trees(x,a,active,seeds=0)]
    seen={pilot_tree};best=pilot;best_tree=pilot_tree
    # Re-audit the original tree with the same resource-score context as all
    # alternate trees. The initial pilot is used only to establish truth/MI.
    records=[dict(row,scet_tree=repr(pilot_tree),stage_context="pilot") for row in pilot[3]]
    baseline=joint_schmidt_search(source,x,target=target,native_kernel=native_kernel,tree=pilot_tree,
                               correlation=a,cells=active,audit_reference=truth,**options)
    best=baseline
    records.extend(dict(row,scet_tree=repr(pilot_tree),stage_context="common") for row in baseline[3])
    for t in proposals:
        if len(seen)>=max_topologies:break
        if t in seen:continue
        seen.add(t)
        try:
            r=joint_schmidt_search(source,x,target=target,native_kernel=native_kernel,tree=t,
                               correlation=a,cells=active,audit_reference=truth,**options)
        except (ValueError,RuntimeError) as exc:
            records.append(dict(scet_tree=repr(t),stage="topology_rejected",reason=str(exc)));continue
        records.extend(dict(row,scet_tree=repr(t),stage_context="common") for row in r[3])
        if (r[2]["cost"],r[2]["energy"])<(best[2]["cost"],best[2]["energy"]):best=r;best_tree=t
    return best[0],best[1],dict(best[2],scet_tree=repr(best_tree),scet_active_cells=active,
                scet_topologies=len(seen),independent_reference=audit_reference is not None),tuple(records),truth

def scet_weighted_dmrg(source,positions,*,target,native_kernel,correlation,cells=(),**options):
    """Use the existing reduced-engine warm rotations and observable truncation."""
    from .compression.weighted_complementary import adaptive_weighted_dmrg
    from .compression.spin_tree import balanced
    if "candidate_trees" in options:raise ValueError("SCET owns candidate trees")
    c=AdaptiveComplex.build(source.n,cells)
    candidates=tuple(dict.fromkeys([balanced(range(source.n)),spin_tree_from_complex(c,correlation)]))
    return adaptive_weighted_dmrg(source,positions,target=target,native_kernel=native_kernel,
               correlation=correlation,cells=tuple(s for s in c.active if len(s)>1),
               candidate_trees=candidates,**options)
