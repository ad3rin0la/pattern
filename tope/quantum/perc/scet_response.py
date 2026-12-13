"""Physical SCET hierarchy as a preconditioner for existing response solver."""
from .hierarchical_partition import correlation_hierarchy
from .hierarchical_response import HierarchicalResponse,aggregation,nonlinear_response

def scet_response(K,affinity,sources,*,dofs=1,max_groups=64,vertices=None,frequencies=None,
                  mass=None,damping=None,shift=0.,rtol=1e-9):
    """Full-operator residual remains checked; hierarchy only preconditions."""
    hierarchy=correlation_hierarchy(affinity)
    coarse=aggregation(hierarchy,dofs=dofs,max_groups=max_groups)
    solver=HierarchicalResponse(K,mass=mass,damping=damping,coarse=coarse)
    if vertices is None:
        return solver.solve(sources,shift=shift,rtol=rtol)
    return nonlinear_response(solver,sources,vertices,frequencies=frequencies,shift=shift,rtol=rtol)
