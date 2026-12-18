# Tensor continuation benchmark

This is a solver test on an isolated proton relay extracted from the ten capped
carbonic anhydrase geometries. The SI 002 atom numbers are 142, 144, 141, 159,
160, 161, 147, 148 and 149. We assume a neutral singlet and use RHF/6-31G,
the last three occupied and first three virtual orbitals at each frame, and
six active electrons. No Zn, environment, orbital tracking or embedding is
included. Energies across frames do not define an enzyme barrier.

From the repository root with PySCF, NumPy and PyTorch installed, run

```sh
D=benchmarks/carbonic_anhydrase
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m benchmarks.carbonic_anhydrase.continuation --relay ct5c00022_si_002.txt --save /tmp/relay.json
python -m benchmarks.carbonic_anhydrase.continuation --relay ct5c00022_si_002.txt --load "$D/relay_controller.json" --device cuda
python -m benchmarks.carbonic_anhydrase.continuation --fcidump frame5.FCIDUMP --load "$D/relay_controller.json"
```

See README.md for SI access. The runner checks its SHA-256. External FCIDUMPs
must have six orbitals and three electrons per spin. Supply the embedding
constant in ECORE. Verify the orbital definition and embedding independently.
The reference uses PySCF iterative FCI with full-space direct diagonalization
disabled. PySCF also generates the Slater determinant matrix. Agreement checks
the eigensolve and compression, not the integral generation.

## What was measured

CPU run with PySCF 2.15.1 and PyTorch 2.16.0. The GRU controller uses
GyroMemory content addressing, usage allocation, erase/add writes and temporal
links. Each frame resets memory and reads determinant features. Training
minimizes conditional cross entropy against non-seed CI weights on frames 0–5.
Only controller parameters transfer. The lowest diagonal determinant and eleven
selected references initialize Davidson. Frames 6–9 took 29 iterations total
for each policy. No acceleration demonstrated. The saved JSON includes both
policies and the residual after each truncation. Neither required dense fallback.

PERCSolver.solve_tensor_continuation accepts a torch Hamiltonian in Hartree and
ordered site dimensions. The caller must check accepted. For this benchmark
two sites encode the 20 alpha and 20 beta occupation strings. Bond 8 failed
the 1e-7 Hartree residual criterion. Accepted bonds of 16 or 20 cost more than
400 dense amplitudes. Energy agreement alone would hide that tradeoff.

TensorPurification.rounded and local operate directly on tensor trains.
The Davidson driver still stores the determinant Hamiltonian, trial vectors
and a quadratic controller link matrix. It expands the factor for its final
residual. The driver is a small active-space option, separate from native SU(2)
DMRG and molecular force dispatch. CUDA moves neural operations and solver
linear algebra to the GPU, with host convergence checks. PySCF stays on CPU.
CUDA was unavailable during development.
