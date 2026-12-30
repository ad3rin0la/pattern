# Persistent SU(2) trajectory search

Use one engine per trajectory with a fixed local basis convention, site order and target sector.

```python
from tope.quantum.perc.compression.persistent_recursive import PersistentRecursiveEngine

engine = PersistentRecursiveEngine(sites, target, tolerances=(1e-6, 1e-5, 1e-6))
for frame in trajectory:
    result = engine.step(frame.h, frame.positions, force_ops=frame.force_operators,
                         reference=(frame.energy, frame.flat_forces),
                         residual=electronic_residual, correlation=frame.correlation)
```

The residual callback takes the current model, Hamiltonian and energy and returns
the norm of the electronic residual. Supply independent reference data in matching
units. The regression suite computes a variance from spin products for small
systems. That quadratic expansion is unsuitable for large Hamiltonians.
Force operators must account for basis response where applicable. A passing
audit only establishes agreement with the supplied checks.

A passing inherited tree skips all sweeps. Otherwise the controller retries
one sweep at a time, tests observable-aware truncations and tries two-node
expansion at internal bonds after exhausting the sweep budget. It also evaluates
fresh charts from positions, correlations and cells. A failed frame leaves the
last accepted tree intact. Use transport(model) to update a private copy in place
before auditing when the basis changes.

Each trial records tree, stage, depth, errors, score and acceptance. Costs count
reduced coefficients for construction, projection input, sweep visits plus final
state storage, and transfer. Expansion trials add their output sizes to correction
work. These are greedy candidate proxies, excluding search overhead and audit
time. Persistence is in memory and reuse is at whole-tree granularity.
