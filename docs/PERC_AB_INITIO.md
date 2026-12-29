# PERC active-space calculations

The `tope.quantum.perc.ab_initio` package connects Pattern's Gaussian integrals and two-site DMRG sweeps with a determinant reference and tensor response utilities. Use the same orthonormal orbitals and scalar energy offset for both solvers.

```python
import numpy as np
from tope.quantum.perc.integrals import molecular_integrals
from tope.quantum.perc.ab_initio import ActiveHamiltonian

ints = molecular_integrals([1, 1], [[0., 0., 0.], [0., 0., 1.4]])
model = ActiveHamiltonian.from_native(ints)
ref = model.reference(np.diag([1., 1., 0., 0.]), sweeps=0)
energy, state, history = model.dmrg([1, 1, 0, 0], penalty=2., bond_dim=8)
print(ref["total_energy"], energy, ref["response_bound"])
```

Positions use bohr. The adapter takes real dense CPU AO integrals and applies symmetric orthogonalization. Spin orbitals alternate alpha and beta. Direct construction accepts Hermitian one-body integrals and antisymmetrized two-body integrals with the 1/4 convention. The scalar offset enters total energies. The DMRG and MPO paths accept a particle-number penalty. Verify the final sector and convergence independently. Initial occupations alone do not constrain sweeps.

- `reference` alternates selected CI and orbital rotations before full diagonalization, then solves the isolated ground-state tangent equation with merged blocks. The reported response bound applies to the state derivative for the supplied one-body perturbation. Cumulants use the returned orbital frame. Determinant enumeration and partition sums restrict this path to tiny systems.
- `dmrg` sends product strings directly to the existing PyTorch sweep engine. `mpo()` constructs a NumPy direct sum for small tensor experiments. Its intermediate bond count grows with the number of terms. Neither path calls the determinant reference.
- `tensor.response` adapts the MPS bond cap for a contractive fixed point. Use an independently justified norm bound on the iteration map. A molecular Hamiltonian itself generally fails that requirement. The tensor ground routine is experimental.
- `solve` enriches a Galerkin basis from residuals. Inherited vectors must already share the new gauge. `certify` provides the dense weighted comparison. Block certificates use preconditioned coordinates. Floating-point bounds assume exact arithmetic.

Run `python -m unittest discover -s tests -p 'test_perc_ab_*.py'` with Pattern dependencies installed. The tests compare an interacting fixed-number matrix to MPO contractions and compare the native H2 sweeps to the reference.

The [Transformer–DNC design](PERC_TRANSFORMER_DNC_COMPRESSION.md) describes future learned representation control. These routines do not train that controller or establish uniform molecular scaling.

## Adaptive correlated reference selection

`ActiveHamiltonian.adaptive_reference` is an opt-in dense benchmark. For
a fixed electron count, supply a mapping from candidate names to triples
(seed matrix, orbital ordering, maximum frame dimension). Rows follow
`joint.bits`. Supply full Hermitian determinant derivatives, including
offset and basis changes, in one consistent orthonormal representation.

```python
# model and np from above. This derivative measures a parameter response.
from tope.quantum.perc.ab_initio.joint import hamiltonian
D, _ = hamiltonian(np.diag([1.,1.,0.,0.]), np.zeros_like(model.v), 2)
choice = model.adaptive_reference(
    {"full": (np.eye(6), range(4), 6)}, [D.toarray()],
    tolerances=(1e-8, 1e-7, 1e-8), weights=(1., 1., 1., 1.))
if choice is not None:
    print(choice.trial, choice.energies, choice.forces)
```

The oracle diagonalizes H once. For each seed S it joins transported old
states, S, HS, each derivative action on S and each exact external response
block. For target eigenvector i and external eigenvector a the latter has
coefficient $D_{ai}/(E_i-E_a)$. Only the external gap must be open.
Normalize each nonzero block by its Frobenius norm and call the stack J.
Each retained left singular prefix B defines a projected Ritz problem.
Let X contain its lowest k states and R their full eigenresidual.

Minimize the weighted sum of the following measured costs over feasible
prefixes and orderings. The default weights are illustrative.

1. Algebra cost $r+\|(I-BB^*)J\|_F$ measures dimension and sampled leakage.
2. Tensor cost sums relative-cutoff Schmidt ranks across orbital cuts
   after fermionic reordering, keeping the root index on the right.
3. Resonance cost $\|R\|_2/\Delta_{ext}$ uses the exact external gap.
4. Temporal novelty $\|(I-PP^*)X\|_F^2/k$ uses aligned old states P,
   or zero on a cold start. The returned link is $P^*X$.

Hard gates compare maximum ordered energy error, Euclidean error of the
equal-weight mean force vector $-\mathrm{Tr}(X^*D_jX)/k$, and spectral
residual norm against separate tolerances. Forces are derivative expectations,
without differentiation through the discrete selection. Only particle
number is enforced. Expand the manifold on an external gap failure.
On None keep memory unchanged and increase the budget or use the exact
solver. A Transformer–DNC caller can propose seeds and cache accepted states
after alignment. No automatic memory writes or learned controller are enabled.

Run `python -m pytest tests/test_perc_ab_variational.py -qs`. The H2 scan
uses independent geometries, a symmetry-adapted pair and a full seed.
At 1.4, 3 and 5 bohr the winning dimension was 2 of 6, with energies
−1.13727594, −0.98515682 and −0.93488935 hartree. Central differences
of independently diagonalized total energies check the bond forces.

This search measures finite sampled closure. It uses exponential determinant
storage and exact response information. A polynomial dimension bound
$C(1+m)^s$ together with an absolute tail $Ae^{-\nu m}$ would give a
polylogarithmic dimension by taking $m=\lceil\log(A/\epsilon)/\nu\rceil$
for $0<\epsilon<A$, provided the retained words are represented exactly.
Neither hypothesis, uniform frame stability, nor bounded regional absorption
follows from the scan. Testing reactive trajectories also requires cross-basis
transport, spin-sector checks and independently converged force references.
