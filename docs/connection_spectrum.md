# PERC connection spectrum

Use this opt-in backend for a sampled manifold within one symmetry sector.
Each vertex has the same fiber width. Each stencil lists oriented directions
in the same order as the generator action columns. For example, for one
direction with a scalar fiber and identity transport

```python
import numpy as np
from tope.quantum.connection_spectrum import (
    generator_metric, connection, ConnectionTree, Patch, certificate,
)

_, frame = generator_metric([1, 0], [[0], [1]])
mass = np.array([1., 2., 1.])
op = connection(mass, 1, [
    (i, [(i+1, np.eye(1))], frame, [1]) for i in range(2)
])
action = np.sqrt(mass[:, None]) * np.ones((3, 1))
tree = ConnectionTree(0, lambda *_: Patch(op, 1, action), 1e-8)
root, error = tree.update()
print(error, certificate(op, root.basis, np.eye(3)))
```

Use columns such as state, many-body Hamiltonian action and weighted response
in a common frame. Include quadrature via sqrt(mass) on each vertex block
and divide reconstructed samples by that factor. The real quotient frame F
satisfies F F* = g^+ after relative truncation. Grade k divides each
stencil difference by k, a configurable modeling choice via supplied grades
or frame scaling. Construct commutator directions upstream. This is a
discrete stiffness form with lumped mass, without continuum error estimates.

For deeper trees supply parent operators on stacked retained child coordinates.
Report changed leaves to update. Supply unitary old-to-new transport only for
compatible spaces. The tree absorbs active transported directions by SVD,
then searches the orthogonal residual. An empty measure means no search.
Measures store candidate eigenvalues and residual powers before enrichment.
Check returned error even when eigensolves converge. Increase count or use
a full small solve if high-frequency probes are missed. Partial ARPACK
requires at least two omitted rows. It may fail to resolve degeneracies.
Certificates audit projection, orthogonality and operator leakage on supplied
columns. Use separate physical checks for energy and force accuracy.

projector_jvp differentiates an isolated low cluster of a complete local
eigendecomposition. Include mass and link derivatives in the whitened
operator perturbation. It does not differentiate discrete rank changes,
source sorting or reference updates. No automatic MD force coupling or
uniform molecular scaling guarantee is implied.
