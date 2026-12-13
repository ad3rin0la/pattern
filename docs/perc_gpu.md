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
native CPU kernels. This interface does not move the DMRG sweep, integral
generation or nuclear force evaluation to GPU.

Run from the repository root with a matching PyTorch build.

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 python -m pytest -o addopts= -q -rs tests/test_perc_execution.py
```

Check skips before claiming GPU coverage. The tests compare synthetic
Coulomb and exchange matrices, a quadratic energy and density derivative,
eigenpairs and symmetry sectors against CPU FP64. These are numerical
checks, not molecular accuracy or performance benchmarks.
