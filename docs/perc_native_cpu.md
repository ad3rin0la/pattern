# PERC compiled CPU backend, phase 1

The Python reference remains the default. An optional C++17 shared library
implements Cartesian Hermite Gaussian overlap, kinetic, attraction and ERI
kernels, batched contracted AO-pair columns and analytic RHF/Pulay gradients.
No external quantum chemistry engine is used. Linux/macOS GCC/Clang; use
OpenMP-enabled GCC or an appropriately configured compiler for multicore.
FP64, s through g Cartesian functions; no periodic/ECP/spherical support.
Build explicitly (no import-time compilation):

    python -m tope.quantum.perc.native.gaussian --openmp

Then use molecular_integrals(...,backend="cpp"), molecular_rhf,
molecular_rks or rhf_analytic_forces with the same backend keyword.
PERC_NATIVE_LIBRARY or native_library=path chooses the library. Set
OMP_NUM_THREADS before Python starts. Python still manages basis setup,
SCF and compression, using compiled Torch/LAPACK for linear algebra.

Hermite coefficient iteration includes an OpenMP SIMD directive and
independent AO-pair/column evaluation and force outer loops use OpenMP.
These are AO-pair batches, not optimized shell-class SIMD quartets;
no verified vectorization throughput, scheduling efficiency, or speedup
is asserted. C++ dense mode still allocates the full ERI tensor;
Cholesky uses a diagonal and pivot columns and geometrically growing
contiguous factor buffers. No analytic gradients for truncated ERIs.
THC fitting adds rank-revealing LAPACK least squares and optional
pivoted QR selection of AO-product interpolation columns, with a cap
on the pair-by-grid design. It is not a matrix-free large-scale ISDF.

Validation and profiling:

    python benchmarks/perc_cpu.py --isolated --tests --openmp --threads 2
    python benchmarks/perc_cpu.py --isolated --system h2 --threads 1 --repeat 3 --profile perc.prof
    python benchmarks/perc_cpu.py --isolated --system water --openmp --threads 4 --repeat 3
    python -m pstats perc.prof

The isolated harness bypasses unrelated top-level ToPE imports; full
package import/installation tests remain separate. Benchmark reports raw
timings, energies, errors, thread count and OpenMP availability; does not
invent measurements. Compare identical hardware, precision, tolerances,
compiler and thread count. No peak memory claim from parameter sizes.

Tests cover Boys functions over a broad argument range, s/p/d contracted
integral parity, fixed-MM analytical forces and central differences,
compressed RHF/RKS parity, batched Cholesky and THC fit equivalence.
All numerical test and benchmark results must be measured.
