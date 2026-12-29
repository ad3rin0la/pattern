# Molecular spinor geometry

Use one SU(2) frame per orthonormal spatial orbital. The default frame is
identity. This example solves the half-filled Hubbard dimer (electronic
energy in units of the hopping magnitude).

```python
import torch
from tope.quantum.perc import SpinorHamiltonian, SpinorBundle, spin_rotation

frames = SpinorBundle(spin_rotation(torch.eye(3)[:2]))
eri = torch.zeros((2,)*4, dtype=torch.double)
eri[0,0,0,0] = eri[1,1,1,1] = 4
ham = SpinorHamiltonian.from_spatial([[0., -1.], [-1., 0.]], eri, frames)
result = ham.solve([1,0,0,1], [[0,0,0], [1,0,0]], twoS=0)
assert abs(result.energy - (2 - 8**0.5)) < 1e-9
```

For external local blocks use SpinorHamiltonian(frames, blocks, eri).
The (i,j) block acts from j to i in up/down order. The solver checks
U_i† H_ij U_j = h_ij I and real symmetric h. Supply real spatial ERIs
in chemists' convention in the common frame. The existing Jordan-Wigner
compiler constructs both spin channels there. Occupations, observables
and the returned tree use that same common frame. The default solver
uses adaptive SU(2) × U(1) tree sweeps. Existing term and MPO inputs
remain supported by molecular_su2_dmrg.

SpinorBundle.from_links(n, links) integrates a flat connection on CPU.
Use double precision. Disconnected components need consistent root
conventions for any intercomponent couplings. temporal(previous) changes
spin coordinates on matched orbitals only. It does not track orbital motion.
The Laplacian acts on an (n,2) field with undirected edges listed once.

## Solver selection

The unified native closed-shell calculation with method="dmrg" now
uses the SU(2) singlet tree for two or more spatial orbitals. It builds a
Cholesky MPO in RHF molecular orbitals. A supplied spinor_bundle acts on
those orbitals. The default uses identity frames. The routing coordinates
are squared-coefficient weighted atomic centers. They are a heuristic.
Direct MPO contraction restricts candidate trees to ordered reassociations.
The singlet one-particle density uses tree expectation values. No full
state vector is required.

The default bond_dim now caps reduced multiplet multiplicities on this path.
Set engine="sector" to retain the previous fixed-projection MPS calculation
and its bond dimension convention. A single orbital uses that trivial sector
path automatically. Native nuclear forces for DMRG remain central differences.
The nuclear-coordinate solve includes the molecular constant. A standalone
SpinorHamiltonian represents electronic integrals only.

| Input and operation | Route |
| --- | --- |
| Dense ham with interleaved occupations | ham.solve or PERCSolver.solve_spinor with reference, reduced, compiled or native engine |
| Dense ham with spatial sites | su2_dmrg and the adaptive tree drivers |
| Dense ham with legacy MPS | two_site_dmrg or sector_dmrg with interleaved occupations |
| Dense or Cholesky ham with active-space search | Pass ham as source to solve_active_space, direct, recursive, complementary, weighted or Schmidt drivers |
| Closed-shell mean field | ham.scf(electrons) for RHF or ham.scf(electrons, grid=(ao, weights)) for RKS |
| Charge-MPS and response | ham.charge_mpo or pass ham to the solver's electronic field, block response, DNC response and physical instruction methods |
| Native H₂ or larger charge-field calculation | solve_molecular_field with optional spinor_bundle in the symmetrically orthogonalized AO basis |
| Ab initio reference and tensor solvers | ham.active(electrons, constant) converts dense integrals to antisymmetrized spin orbitals |
| Frozen spatial reference and embedding | ham.columns or pass ham as the integral source |
| Cholesky spin-orbital MPO | ham.factor_mpo returns the operator and rounding diagnostics |

Charge-MPS uses one occupation code per orbital (0 empty, 1 up, 2 down,
3 paired). Spin-orbital solvers use two bits per orbital. Pass the same
common-frame operator to the state and response solvers. For repeated
response calls, build the charge MPO once. Native engines still require
their matching compiled kernel. Packed ERIFactors must be float64 on the
frame device. Use the column or MPO paths for factors. Dense product strings
and dense antisymmetrization are restricted to small active spaces. Budget
the original Cholesky approximation separately from MPO rounding.

## Scope and tests

Spin-free backends operate in a common frame after checked reduction.
There is no general SOC solver, curved connection, complex spatial hopping,
or force derivative through a discrete tree choice. Integral-column,
charge and ab initio adapters detach tensors. Tree truncation audits are
relative to larger variational calculations unless given an external
reference. External reference providers and learned atomistic potentials
retain their own coordinate APIs.

Run the package regressions from the repository root with a C++17 compiler,
BLAS development files, PyTorch, PyG, NumPy, SciPy, SymPy, opt_einsum,
PySCF and pytest installed.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q tests/test_perc*.py tests/test_active_mlip.py tests/test_angular.py tests/test_continued_mlip.py tests/test_dmrg_teacher.py
```

The spinor tests cover Clifford multiplication, gauge covariance, rejection
of incompatible local blocks, singlet and triplet energies, a native
hydrogen calculation, and comparisons across tree, MPS, factor, mean-field
and active-space paths. CUDA and Metal coverage depends on available devices.
