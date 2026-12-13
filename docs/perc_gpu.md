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
Higher angular momenta, screened inputs and C++ providers stream columns
from CPU. Factor storage and residual updates stay on device. Pivot control
and validation synchronize scalars. One-electron matrices remain CPU FP64.
Choose a tolerance above FP32 resolution on Metal.

## Molecular regression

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
