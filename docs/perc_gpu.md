# PERC tensor execution

Use the same PyTorch interface on Apple Metal and NVIDIA CUDA.

```python
from tope.quantum.perc.execution import Execution, available_devices

print(available_devices())
run = Execution("auto")  # or "cpu", "mps", "cuda", "cuda:0"
resident = run.factors(eri)  # existing real ERIFactors
density = run.tensor(p)
j, k = resident.jk(density, batch=32)
values, vectors = run.eigh(j - k / 2)
run.synchronize()
```

Execution() defaults to CPU. Auto prefers CUDA, then MPS, then CPU.
Explicit requests fail if unavailable. CPU and CUDA use FP64. Metal uses
FP32 and explicitly transfers small symmetric eigensystems to CPU for
FP64 diagonalization, returning FP32 results. This cannot recover precision
lost during contraction. Factor residuals exclude conversion error.

Pass execution=run to WordEnvironment.reduced to return device blocks.
The native upward pass remains CPU-only. Do not feed device pointers to
native CPU kernels.

## Two-site DMRG and direct integrals

Pass `execution=run` to `mps_solver.two_site_dmrg` for real product terms.
The batched left and right environments persist across alternating sweeps.
Cache memory scales with term count times the sum of squared bond dimensions.
Local effective Hamiltonians remain dense and subject to local_limit.
Metal uses CPU FP64 for both local eigendecomposition and the SVD split.
CUDA uses device FP64. This path is separate from native SU(2) tree sweeps.

```python
from tope.quantum.perc.integrals import molecular_integrals

mol = molecular_integrals([1, 1], [[0, 0, 0], [0, 0, 1.4]],
                          eri_format="cholesky", execution=run,
                          cholesky_tolerance=1e-6)
j, k = mol.eri.jk(run.tensor(p))
```

The Python provider prepares primitive pairs on CPU. For unscreened all-s
bases it evaluates the Coulomb diagonal and requested columns on device.
For mixed Cartesian s/p/d bases, the unscreened Python path evaluates
Hermite Coulomb columns on device. Higher shells, screened inputs and C++
providers stream columns from CPU. Factor storage and residual updates stay on device. Pivot control
and validation synchronize scalars. One-electron matrices remain CPU FP64.
Choose a tolerance above FP32 resolution on Metal.

## Two-site finite-difference regression

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 python -m benchmarks.perc_gpu
python -m pytest -o addopts= -q -rs tests/test_perc_execution.py
```

The H2 fixture uses STO-3G at 1.4 bohr. It expands only this small
transformed interaction into four spin orbitals and applies a particle
number penalty. The reference uses dense CPU FP64 integrals and exact
diagonalization in the two-electron sector. Both share one-electron
integrals and Jordan-Wigner conventions. The force is the negative central
difference for atom 2 along z with a 0.005 bohr step. This checks agreement
at a fixed step and does not establish analytic force accuracy.

One local PyTorch 2.10.0 run with automatic Metal fallback disabled gave

| Path | Energy (Ha) | Force (Ha/bohr) | Seconds for three geometries |
|---|---:|---:|---:|
| Dense CPU | -1.137275943617 | -0.00528573418 | 0.074 |
| CPU DMRG | -1.137275943617 | -0.00528573418 | 0.077 |
| Metal DMRG | -1.137274742126 | -0.00538825989 | 2.228 |

Times include setup and synchronization without dedicated warmup. Small
energy differences amplify FP32 rounding in the force. CUDA was unavailable.
Use `python -m benchmarks.perc_gpu --devices cuda` on an NVIDIA host and
check the JSON for availability before interpreting results.

## SU(2) tree execution

Use `tree.sweep(terms, sweeps=8, tolerance=5e-6, execution=run)` on
`compression.su2_dmrg.SU2TreeDMRG`. This accepts product terms or an
ordered MPO. Operator preparation, Clebsch–Gordan basis construction and
final block export use CPU. Magnetic cores, basis projections and the
inside and outside messages stay on the selected device across sweeps.
A core update invalidates its ancestor contractions and the outside
messages that depend on it. Metal transfers small generalized eigenproblems
to CPU FP64. CUDA solves these in device FP64. The solver rescales the
metric and rejects energy-increasing local updates. Energy convergence
alone cannot certify the ground state.

Batching bounds individual product contractions. All batches retain their
messages and all nodes retain their local bases, so total memory can exceed
the per-node limit. Native Wigner, compiled, adaptive-rank and distributed
solvers are separate paths.

## Analytical nuclear forces

```python
from tope.quantum.perc.execution import Execution
from tope.quantum.perc.gradients import device_rhf_forces, device_tree_forces

run = Execution("auto")
xyz = [[0., 0., 0.], [0., 0., 1.4]]
scf, rhf_force = device_rhf_forces([1, 1], xyz, run)
energy, tree_force = device_tree_forces([1, 1], xyz, run)
```

Coordinates are in bohr, energies in hartree and forces in hartree/bohr.
Both routines compute first derivatives by automatic differentiation of
stationary energy expressions, with no geometry displacements. RHF uses
the energy-weighted density for the Pulay correction. The tree calculation
includes the derivative of symmetric orthogonalization and contracts all
operator derivatives, including terms with zero coefficient at the input
geometry. It uses a canonicalized balanced tree at fixed multiplicities.
Convergence and a stable electronic state are assumptions for these forces.

The dense differentiable path covers isolated real Cartesian s, p and d
shells. It uses 40-point Gauss–Legendre quadrature for the Coulomb kernel.
RHF defaults to at most ten spatial functions. The tree force reference
allows two to four. Autograd storage grows with the number of primitive
quartets. This is a small-system implementation. It does not differentiate
the pivoted Cholesky approximation or support embedded MM gradients.

Run `python -m benchmarks.perc_analytic` for H2 or add `--devices cuda`
to select CUDA. Unavailable devices are reported explicitly. The comparison
uses independent dense CPU energies displaced by 0.0001 bohr at 1.4 bohr.

Local PyTorch 2.10.0 results with implicit MPS fallback disabled (absolute
errors against CPU FP64, H2/STO-3G)

| Method | Metal energy error (Ha) | Metal axial force error (Ha/bohr) |
|---|---:|---:|
| RHF | 2.05e-7 | 1.10e-7 |
| SU(2) tree | 2.48e-7 | 1.55e-7 |

The H4 test at 1.5 bohr spacing projects the reference Hamiltonian onto
36 determinants with two electrons of each spin. It compares the tree
energy and atom 2 axial force to dense diagonalization and central
differences. In a separate H4 run the tree energies were -2.1654696996 Ha
(CPU) and -2.1654701233 Ha (Metal). CUDA hardware was unavailable.
The p/d integral regression uses a mixed custom basis. Polarized RHF forces
were tested with p functions. In a separate H2 d-shell check, both atoms had one s
primitive (exponent 1) and atom 2 had Cartesian d functions (exponent 0.7).
At displacement (0.3, -0.2, 1.4) bohr, the Metal RHF atom 2 z force differed
from a CPU central difference (step 0.0001 bohr) by 3.36e-7 Ha/bohr.
Large basis sets and performance scaling remain untested.
