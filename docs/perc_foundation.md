# PERC: native quantum and generalized physical-operator foundation

This consolidates the former PESC QM/MM research branch under the canonical
`tope.quantum.perc` namespace. External PennyLane SCF and block2 bridges are
not carried over: the canonical solver is native PyTorch. The experimental
old branch remains intact. Existing PESC public names remain aliases.

## Implemented reference components
* `electronic.rhf`: integral-driven real closed-shell RHF, density residual,
  symmetric orthogonalization, optional Hermitian core correction. Atomic units.
* `mps.two_site_dmrg`: native product-operator/MPO-like variational two-site
  sweeps with canonical SVD, local dense eigensolve cap and energy history.
  `fermion_string` generates Jordan-Wigner strings. The solver does not enforce
  particle/spin sectors automatically; the caller must supply a suitable
  Hamiltonian or sector penalty. No full dense many-body state is allocated.
* `reactive`: migrated differentiable higher-order scalar energy and embedding.
  The historical ReactiveHamiltonian name is retained; it is not a diabatic
  matrix or a complete reactive force field.
* `foundation.PhysicalCCANN`: geometry-dependent typed cells, scalar-fiber
  incidence QCCANN, smooth expert mixture and energy-gradient forces, fidelity
  and charge/spin conditioning. It has no trained weights. Angstrom/eV convention.
* `training`: provenance, deterministic grouped splits, masked multitask loss,
  dataset manifests (not download/format adapters).

## Native solver example
```python
import torch
from tope.quantum.perc import rhf
h = torch.diag(torch.tensor([-1., .5], dtype=torch.double))
r = rhf(h, torch.zeros((2,)*4, dtype=h.dtype), torch.eye(2, dtype=h.dtype), 2)
print(r.energy)
```

## Development roadmap
1. Native Cartesian Gaussian integral generation, point-charge electrostatics,
   basis parsing and geometry-driven RHF are now implemented; see
   [native integral documentation](perc_integrals.md). Analytic derivatives
   including Pulay terms, spin and DFT remain future work.
2. Native electronic Hamiltonian to compressed MPO, particle-number/spin
   symmetry, iterative local eigensolvers, discarded weight, RDMs, orbital
   optimization and gauge tracking. Benchmark against independent references.
3. Variational QM/MM energy functional with reciprocal embedding, MM reaction
   forces, boundary/link atoms, polarization, PBC and long-range electrostatics.
   A supplied one-electron correction is not complete QM/MM.
4. Train physical-cell CCANN on OMol25/SPICE energy and forces, Transition1x
   reactions, HORM Hessians, QH9 Hamiltonians. Keep basis, method, units, charges,
   spin and fidelity explicit; never mix absolute energies indiscriminately.
   Add aligned electronic targets, dataset-specific streaming adapters,
   multi-fidelity delta heads, response training and active learning using
   existing cost/gauge diagnostics.
5. Add chemically balanced diabatic states, proton/electron transfer, explicit
   long-range baseline, conservative integration, adaptive resolution and
   sampling. Validate energy drift and reaction barriers before production.
6. Extend to materials, electrolytes, interfaces, coarse-grained dynamics,
   memory kernels and thermodynamically consistent transport. Hold out entire
   reaction, composition and system families. Compare against established
   equivariant potentials at matched accuracy and cost.

Tests: `python -m pytest -o addopts='' tests/test_perc_foundation.py`.
No datasets downloaded, training conducted, or benchmark claims made by this
change. These reference primitives do not constitute a validated standalone
quantum chemistry or molecular dynamics engine.
