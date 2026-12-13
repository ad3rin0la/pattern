# Native C++ Wigner backend

`NativeWigner` explicitly compiles and loads `wigner_kernels.cpp` using C++17
and a system CBLAS implementation. CPU real FP64 only. Example:

```python
from tope.quantum.perc.compression import (build_wigner, NativeWigner,
    IntegralColumns, native_integral_dmrg, joint_native_search)
kernel = NativeWigner(build_wigner('/tmp/perc_wigner.so'))
src, meta = IntegralColumns.fcidump('FCIDUMP')
result = native_integral_dmrg(src, orbital_positions,
    target=(meta['electrons'], 0, meta['twoM']), native_kernel=kernel,
    cap=2, sweeps=4, local_limit=512, compression_caps=(1,),
    rotation_budget=1, two_node_budget=1)
```

C++ executes binary contractions compiled from opt-einsum paths and Wigner
9j/CG tasks. Per-node batches reuse scratch, with BLAS-packed sector GEMMs
for larger operations and small-loop contractions otherwise. Python still
builds schedules, coordinates eigensolves and evaluates symbolic recoupling.
This is not vendor grouped-batched GEMM, CUDA, or a GPU-resident eigensolver.
Native plans are held by the loaded kernel instance. A scheduled input may
be mutated in place only if it was contiguous when scheduled. Do not mutate
shapes, output aliases or storage while a native schedule executes.

`RecursiveHamiltonian` keeps unsquared one-body density channels, generating
paired local physical operators only at the leaves. Reduced environments
retain paired virtual dimensions, which remain a significant bottleneck.
It does not implement the complete complementary QC-DMRG P/Q/R algebra.
An omission budget bounds the sum of omitted two-body channel norms in the
fixed-electron-number sector (sum of the largest absolute spin-orbital
pair products of eigenvalues). Geometry and correlations rank candidate
omissions but cannot relax the bound. Cholesky residual and MPO rounding
bounds are separate. These are operator bounds, not response error bounds.
`joint_native_search` compares screening budgets, uses the existing bounded
state rank/topology search per budget, re-evaluates the selected candidates
with unscreened factorized operators and independently audits requested
observables against a pilot or external reference. The cost counts stored
operator elements and fresh Wigner jobs as proxies, not measured FLOPs.
It does not exhaustively optimize all combinations or guarantee the true
full-integral ground-state energy. Use an external reference when needed.

The implicit two-node expansion uses row intervals instead of dense fusion
identity maps; child environments are assembled by CG/9j contraction and
scatter. A per-sector SVD is followed by an observable audit, with exact
untruncated split retained on rejection. Paired environments still consume
memory. The global finite-field response is a sum of two optimized trees
with phase alignment and reduced cross-state overlaps, not a global
Sternheimer solution; only spin-scalar perturbations in a common sector
and topology are supported. Check field, rank and sweep convergence.

`project_active_space` performs exact frozen-doubly-occupied/empty-orbital
projection of a real spin-free integral source. The nested Fe2S2 test uses
actual Li–Chan FCIDUMP data (Git blob 40d15c3ba7b65d45f7c118bdda2801a2faae4fe1,
https://github.com/zhendongli2008/Active-space-model-for-Iron-Sulfur-Clusters/blob/master/Fe2S2_and_Fe4S4/Fe2S2/fe2s2).
The 15 parent occupied orbitals were selected by lowest one-body diagonal;
activate the three highest of them and three lowest remaining orbitals.
The packed six-orbital projection uses 14 significant digits. Nested 2/4/6
spaces are not optimized active spaces or the historical rotated BenchmarkQC
spaces. Only 2/4 nested native solves completed; 6 has a singlet FCI reference
and operator construction. No full CAS(30e,20o) solve. The separate archived
4e4o calculation uses BenchmarkQC data; retain its existing provenance and
license. Orbital index coordinates are proxies where centers are unavailable.

`benchmark_native_wigner.py` and `benchmark_nested_active.py` reproduce the
bounded CPU results. The former's timing excludes compilation, is a median
of three runs, and includes warmed plan caches; CPU performance varies.
No large-scale or GPU speedup claim. Full repository CI not run.
