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
