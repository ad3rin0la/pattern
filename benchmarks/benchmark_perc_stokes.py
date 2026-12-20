"""Reproducible manufactured-data benchmark; not a molecular simulation."""
import json
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
try:
    from tope.quantum.perc.stokes import (SpaceTimeComplex, SharedChannels,
        ConservativeTensorComputer, CochainTransfer, strip_green)
except ModuleNotFoundError as exc:
    if exc.name != "tope":
        raise
    from stokes import (SpaceTimeComplex, SharedChannels,
        ConservativeTensorComputer, CochainTransfer, strip_green)


def run():
    rows = []
    for n in (16, 32, 64, 128):
        mesh = SpaceTimeComplex(n+1, n+1)
        rng = np.random.default_rng(22)
        x = rng.normal(size=(mesh.sizes[0], 32))*np.exp(-np.arange(32))
        channels = SharedChannels.fit([x], np.eye(32)[:, :2], 1e-5)
        engine = ConservativeTensorComputer(mesh, channels)
        j = engine.flux(x)
        d0, d1 = mesh.differentials()
        transfer = CochainTransfer.build(mesh, list(range(0,n+1,2)), list(range(0,n+1,2)))
        result, cert = engine.response(0, x, 1e-8)
        ref = spsolve(sparse.eye(mesh.sizes[0])+d0.T@d0, x)
        rows.append({"vertices":mesh.sizes[0], "coefficient_rank":channels.rank,
                     "nilpotency_nnz":(d1@d0).nnz,
                     "commuting_defect":max(transfer.defects().values()),
                     "conservation_max":float(np.max(np.abs(d1@j))),
                     "green_iterations":cert["steps"],
                     "relative_response_error":float(np.linalg.norm(result-ref)/np.linalg.norm(x)),
                     "relative_certified_bound":float(cert["total_error_bound"]/np.linalg.norm(x))})
    strips = []
    for nt in (16, 64, 256, 1024):
        mesh = SpaceTimeComplex(4,nt)
        rhs = np.random.default_rng(6).normal(size=(mesh.sizes[0],4))
        out, levels = strip_green(4,nt,1.,rhs)
        residual = np.linalg.norm(mesh.hodge(0).apply(out)-rhs)/np.linalg.norm(rhs)
        strips.append({"time_vertices":nt,"elimination_levels":levels,
                       "relative_residual":float(residual)})
    return {"manufactured_fields":rows,"fixed_width_strips":strips}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
