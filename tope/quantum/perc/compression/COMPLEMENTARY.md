# C++ spin-coupled complementary environments

The exact real restricted spatial-integral Hamiltonian is assembled at an orbital cut into integral-weighted scalar products of irreducible spinor words. C++ enumerates the allowed spin-half coupling paths, time-reverses annihilation spinors, applies fermionic grading, and accumulates the pair (P), particle-hole (Q), three-operator (R), hopping, and local scalar channels. `ComplementarySU2` propagates reduced word environments and their adjoints through the tree using native Wigner schedules. There are no squared density MPOs and no global magnetic state. The coefficient table still materializes the unordered pair-pair integral matrix and caches individual coupled words; this is not the optimal O(n^2) QC complementary-operator recursion. No explicit Coulomb threshold is applied. The local dense audit is independent and capped.

```python
from tope.quantum.perc.compression import (build_complementary, GroupedWigner, IntegralColumns, adaptive_complementary_dmrg)
k = GroupedWigner(build_complementary('/tmp/perc_comp.so'), allow_fallback=True)
s, meta = IntegralColumns.fcidump('FCIDUMP')
r = adaptive_complementary_dmrg(s, positions, target=(meta['electrons'], 0, meta['twoM']), native_kernel=k,
    cap=2, compression_caps=(1,), sweeps=3, two_node_budget=1, rotation_budget=1,
    max_channels=4000, local_limit=512, observables=operators, tolerances=tolerances)
```

The target tuple is (N, 2S, 2M), and the example assumes a singlet FCIDUMP. Vendor grouping requires a compatible LP64 `cblas_dgemm_batch` (Intel MKL in the tested CPU PyTorch wheel). The C++ scheduler executes independent binary steps in bounded groups; same-stage GEMMs are grouped by dimensions. Inputs and outputs must not alias across jobs. Small products and excessive packing workspace fall back to the prior scalar/CBLAS path. `mode='vendor_serial'` invokes the same vendor batch API with one matrix per call, isolating grouping from the library change. No CUDA validation.

## Measured results

`complementary_results.json`: 64 GEMMs (32x48 times 48x32), one CPU thread, median of ten timed iterations excluding compilation. The grouped path is faster than the original system CBLAS, but essentially tied with same-vendor singleton batches. The archived Fe2S2 CAS(4e,4o) result used cap=2, balanced tree, three sweeps and no dense state initialization; energy, charges and spin observables passed the established tolerances. Sweep convergence at fixed rank does not certify a global minimum.

`full_cas_results.json`: source SHA identifies the original Li-Chan 30e/20o FCIDUMP. The full archive was accessible to a connector-side numerical calculation, but could not be downloaded to the local runtime. An independent mirror of the native coefficient projection counted 49,242 word environments at the balanced cut, beyond the configured 4,000 cap. Numerical near-zero counts are platform-dependent; even at 1e-14 there are 49,042 words. The full native DMRG was **not** completed or initialized from this parent archive. A nested 6e/6o native sweep was attempted with an 18-second budget and did not finish. A separate seniority-zero singlet CI on all 20 orbitals converged in its restricted subspace (15,504 paired determinants); its projected residual is not the residual of the full Hamiltonian. The full-CAS reference is from Li and Chan, not a new result. `seniority_zero.py` independently reproduces the restricted projected Hamiltonian using SciPy. `benchmark_full_cas.py` provides a native C++ preflight/optional capped full variational run for a local FCIDUMP. Reaching full CAS will require streaming and canonicalizing complementary channels, recursive accumulation of subsystem Hamiltonians and shared environment storage rather than raising the cap blindly.

Run the regression suite from the package parent with `pytest -q`. A full Pattern checkout CI was not run in this development environment.
