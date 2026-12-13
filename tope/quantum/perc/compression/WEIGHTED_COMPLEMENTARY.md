# Integral-weighted recursive complementary operators

`weighted_kernels.cpp` compiles a real restricted spatial integral-column Hamiltonian into an exact sparse tree operator network for up to 31 orbitals. It canonicalizes normally ordered fermionic monomials in the tree leaf order (stable sorting by spin orbital, sign of odd permutations, Pauli-zero duplicate creators/annihilators), then recursively accumulates internal Hamiltonians and weighted triples. Each node has identity/parity, primitive one/two-spin-orbital word channels, weighted triple channels keyed by a single external spin-orbital operator, and one subsystem Hamiltonian. At a join, the term partition is 1+1, 1+3, 3+1 or 2+2. The 2+2 P/Q coefficient maps are applied by native sparse accumulation to the complementary child's reduced environment *before* Wigner contraction. The recursion never retains individual cubic/quartic word environments. Two parity variants suffice: the left child receives parent tail parity XOR right word length mod 2. Internal channels are spin-orbital resolved, not fully irreducible operator labels; numerical environments are Wigner-Eckart reduced and the total Hamiltonian is SU(2) scalar. Leaves can be represented in a shared orthonormal irreducible local operator basis (at most 16 components), using exact basis changes up to floating roundoff. This is a quadratic **principal-label** construction on balanced cuts, not a quadratic coefficient count or runtime claim: the native compiler transiently enumerates quartic monomials and stores sparse transition rows; numerical contraction complexity depends on multiplicities, coefficient graph and Wigner block patterns.

`weighted_complementary.py` implements cache-invalidation, LRU eviction of numerical messages and bounded native schedule batches; if a local schedule exceeds retention budgets, it streams schedules per Lanczos application. A single oversized message fails explicitly. Caps bound retained cached numerical entries and native job retention, not all allocation, C++ compiler preprocessing, Python metadata, or BLAS workspace. `WeightedSU2` extends the existing native Wigner solver; explicit precompiled `WeightedTree` can be reused across rank sweeps of the same topology. It implements native sparse FP64 AXPY aggregation; grouped vendor GEMM runs through the existing `GroupedWigner`. `warm_rank` embeds a lower-rank tree into the larger chart; tiny noise is optional to activate new directions. The rank runner retains the lowest completed variational energy. No global FCI state is constructed during sweeps; dense audits are capped.

`orbital_information` computes one- and two-orbital occupation-basis RDMs and mutual information with graded site reordering. It is ordering/basis dependent. `screen_integrals` ranks whole spatial ERI symmetry orbits by correlation and geometry, then screens only within a conservative triangle operator-norm bound. For an unordered pair-pair record of magnitude v, the bound is 2|v| times its within-pair and pair-exchange permutation multiplicities. Spin summation remains intact. `screened_weighted_search` solves candidates and evaluates **unscreened** energy and requested observables against a high-rank pilot (not a certified ground state), selecting the least cost feasible rank/screening budget for the supplied fixed topology. This screens integral coefficients, not an approximate low-rank recoupling of internal spin multiplets. Exact shared leaf canonicalization is distinct from approximate integral screening.

## Build and run

```python
from tope.quantum.perc.compression import (
    build_weighted, GroupedWigner, IntegralColumns, weighted_tree,
    WeightedSU2, warm_rank, adaptive_weighted_dmrg,
)
from tope.quantum.perc.compression.spin_tree import orbital_site, balanced
kernel = GroupedWigner(build_weighted('/tmp/perc_weighted.so'), allow_fallback=True)
source, meta = IntegralColumns.fcidump('FCIDUMP')
chart = balanced(range(source.n))
H = weighted_tree(source, chart, kernel)
model = WeightedSU2([orbital_site()]*source.n, chart,
                    (meta['electrons'], 0, meta['twoM']), 1,
                    native_kernel=kernel, local_limit=20000)
energy = model.sweep(H, sweeps=4)
model2 = warm_rank(model, 2)
energy2 = model2.sweep(H, sweeps=4)
```

Use C++17 and LP64 CBLAS; vendor grouped GEMM optional. For the full published source:

```bash
python -m tope.quantum.perc.compression.benchmark_weighted_cas FCIDUMP --build --caps 1 2 4 --output preflight.json
# Explicitly request expensive sweeps on a sufficiently provisioned machine:
python -m tope.quantum.perc.compression.benchmark_weighted_cas FCIDUMP --caps 1 2 4 --sweeps 4 --local-limit 20000 --max-cached-elements 32000000 --output ranks.json
```

The first command is preflight only. The second is unvalidated for the 20-orbital source and may hit workspace/time caps. `weighted_full_preflight.json` is an independent JS mirror of the recurrence applied to the actual parent FCIDUMP accessible through the GitHub connector; its full data bytes could not be transferred to the local native execution container. The native 20-orbital stress test is synthetic dense ERIs; its raw label inventory exactly matches the full-source preflight. The full CAS(30e,20o) energy was not calculated. Native molecular benchmarks in `weighted_results.json` used grouped sparse accumulation before canonical shared leaf basis; `weighted_ungrouped_results.json` is the preceding row-by-row version. `weighted_leaf_results.json` validates the shared local basis. `weighted_stress_results.json` records synthetic full-size compiler and rank-local dimension estimates. The nested CAS(6e,6o) is a frozen-occupied/discarded-virtual projection of the original Li–Chan integral source using a one-body diagonal selection heuristic; the archived four-orbital model uses a different orbital frame. Absolute energies of the two must not be interpreted as a single nested series. All calculations use FP64 CPU and report sweep convergence separately from observable accuracy. No GPU benchmarks or full repository CI claims.
