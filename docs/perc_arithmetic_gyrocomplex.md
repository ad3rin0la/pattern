# PERC arithmetic gyrocomplex engine (experimental)

This is a bounded arithmetic layer for the existing PERC product-operator,
ATG-CCANN, hyperspherical and spin-adapted tree DMRG interfaces. It does not
replace the physical Hamiltonian, nor does it claim a molecular low-rank
theorem. The parent is the consolidated `claude/pattern` branch, commit
`942f1cb2e6a925a885c48fa25e5f96999d5655cc`. The separate
`codex/perc-manybody-hf` effective-interaction branch was inspected, not merged.

## Exact structure vs physical coefficients

For a product Hamiltonian $H(R)=\sum_j c_j(R)G_j$, write the fixed real
structural factors in exact rational local bases. The product words are sparse
tensor products of local basis words, with no global Hilbert matrix. Across
these words the compiler selects original independent columns $P$ and
proves $G_j=\sum_{i\in P}C_{ij}G_i$ over Q. The live runtime weights are
$w=Cc$. This is exact algebraic compression of the **given** operator
inventory, not fitting electronic integrals or rounding a learned Hamiltonian.

* Modular column elimination finds independent witnesses. We combine compatible
  pivot patterns with CRT, perform bounded rational reconstruction, and verify
  every identity over Q. A nonzero modular minor proves characteristic-zero
  independence; exact spanning proves the matching upper bound. Bad primes
  (including denominator divisors or late greedy pivots) cannot certify a false
  identity. Bounded exact Q fallback is explicit.
* Local factors are fixed real floating matrices whose represented values must
  be exact dyadics with denominator at most the configured bound. Non-dyadic
  floating factors, differentiable local factors, and MPO input are rejected;
  use the unchanged existing solver paths for them. Physical coefficients
  remain floating and differentiable through the cached sparse structural map. The native
  DMRG reference path is not itself a differentiable electronic solver.
* Entry caps guard local/global expansions and elimination. They are not
  arithmetic bit-length or operation-count guarantees. Dense coordinate
  storage and sparse word fill-in can grow quadratically/exponentially.
  There is no uniform near-linear complexity theorem.

## Example

```python
import torch
from tope.quantum.perc.arithmetic import ArithmeticHamiltonian
from tope.quantum.perc.compression.reduced_benchmark_helpers import hubbard
from tope.quantum.perc.compression.su2_dmrg import group_spinorbital_terms
from tope.quantum.perc.compression.spin_tree import orbital_site

H = group_spinorbital_terms(hubbard(2))
plan = ArithmeticHamiltonian.compile(H)
print(plan.module.certificate)  # rank, pivots, exact rational row map, prime witness
r, u = plan.sphere()            # w = r*u; no quantization
result = plan.solve(
    [orbital_site()]*2, [[0.], [1.]],
    coefficient_sphere=(r, u),
    target=(2, 0, 0), candidate_trees=[(0, 1)], caps=(1, 2),
    audit_reference={"energy": (4.0 - 32.0**0.5)/2},
)
```

Reuse the plan using `plan.terms(new_coefficients)` (same structural word
order). The public `mps_solver.su2_dmrg` and
`correlated.molecular_su2_dmrg` accept `engine="arithmetic"` (reference
tree solver with structural preprocessing); all other engine modes remain
unchanged. Existing `atg_ccann.compiled_linear_messages(..., method="modular")`
can opt in to certified modular dependency discovery. Its default is unchanged.

For arbitrary-order fermion operators use
`compile_fermion_hamiltonian(n_spin_orbitals, [(coefficient, word), ...])`.
A word is an ordered list of `(spin_orbital, creation_bool)`; the existing
Jordan–Wigner compiler handles signs and Pauli zeros. Hermiticity, electron
number and spin invariance are the input model's responsibility. This shares
the existing product-operator IR and accepts arbitrary body order. There is
no standalone generative many-body compiler in this base checkout; the
unmerged `manybody_hf.py` branch has a different mean-field interaction
API. The new `compile_connected_interactions(n_spatial, interactions, one_body=..., constant=...)`
adapter accepts its explicit `(rows, cols, g)` convention and compiles
Hermitian arbitrary-order interaction words into the existing correlated
product-operator IR, without requiring ERIs. It does not modify or merge the
separate branch's HF implementation.

## Arithmetic hyperspherical and topological modules

| Module | Capability | Validity scope |
| --- | --- | --- |
| `exact.py` | Exact sparse rank/relations, noncommutative product-table closure, height | Exact input columns in a fixed rational frame; closure checked explicitly |
| `sphere.py` | Stereographic rational anchors; real/complex normalized coefficients; tangent projection, great-circle parallel transport, phase alignment | Differentiable away from zero radius, antipodal transport, or ambiguous phase; coefficient norm is not wavefunction norm |
| `harmonics.py` | Exact sphere moments, harmonic polynomial Gram/triple couplings, bounded full rational harmonic frames, degree-resolved coupling plans, exact SU(2) CG coefficients | Normalized sphere measure, arbitrary integer ambient dimension within offline budget; no scalable high-degree SO(d) recoupling claim |
| `atlas.py` | Immutable structural modules, element/charge/spin/basis atlas, explicit compatible frame changes; Klein gyrocell with coefficient sphere | Sector labels and word semantics supplied by caller; structural reuse only, no fitted periodic-table parameters |
| `topology.py` | Exact signed incidence and rational Betti numbers from existing AdaptiveComplex; sparse differentiable weighted Hodge action; bounded Green pseudoinverse reference | Diagonal positive metrics, ordinary simplicial chain complex; not integral torsion, sheaf gluing, or a scalable Green solver |
| `compiler.py` | Product-operator compilation and spherical coefficient chart, native tree DMRG adapter | CPU reference solver with configurable entry caps; arbitrary MPO and learned factors excluded |

Exact harmonic frames are constructed as the rational kernel of the
homogeneous polynomial Laplacian and checked against the existing
`hyperspherical.harmonic_dimension`. Coupling plans project onto each target
degree in a rational (not necessarily orthonormal) frame. The full set of
allowed target degrees is needed for complete product representation. CG
coefficients are exact algebraic numbers with doubled spin labels and
Condon–Shortley convention; converting them to Q generally loses information.

Rational anchors are normalized structural directions, not constraints on
physical electronic states. The atlas prohibits treating different electron
number or spin sectors as interchangeable merely because their generator
dictionaries overlap. The gyrocell's positive Klein weights and independent
Euclidean coefficient hypersphere are distinct mathematical objects.

For Hodge topology, integer $B_k B_{k+1}=0$ is checked on sparse incidence.
Rational Betti numbers certify nullity. With diagonal metrics $M_k$,
$D_k=M_{k+1}^{1/2}B_{k+1}^{T}M_k^{-1/2}$; the symmetric Laplacian is
$L_k=D_{k-1}D_{k-1}^T+D_k^TD_k$. Sparse action uses two incidence
contractions. Green inversion is bounded dense eigendecomposition with a
nullity and near-null check, not a production differentiable pseudoinverse.

## Reproducible benchmark

```bash
python benchmarks/perc_arithmetic_gyrocomplex.py --isolated \
    --output benchmarks/perc_arithmetic_gyrocomplex_results.json
```

The four-way comparison uses the **same** native spin-adapted tree DMRG
optimizer, independent determinant FCI reference and fixed electronic accuracy
targets (default $10^{-5}$ Hartree total energy, $10^{-4}$ charge and
spin-pair expectations; model units for Hubbard). All four modes re-audit the
original Hamiltonian after selection. The numerical baseline is the existing
bit-identical product-word compact representation with chain topology and
variational multiplet truncation; geometric mode searches extra distance-based
tree candidates; arithmetic mode compiles exact dependencies on the chain;
joint mode also uses the hyperspherical coefficient chart with geometric
tree selection. This is an ablation of operator compression and *existing*
geometric tree optimization, not an independent new hyperspherical electronic
variational optimizer. Candidate search overhead and compilation are included
in timings. Single-run timings are indicative, not hardware-independent speedup.

Cases: native STO-3G H2 and H4 at 1.8 bohr with symmetric orthogonalization;
archived Fe2S2 CAS(4e,4o) (orbital-index positions are a proxy, not molecular
geometry); and two disconnected nonlocal Hubbard dimers with known proximity.
The FCI uses the same integrals but independent determinant application.
The existing compact baseline drops terms smaller than 1e-13, independently
audited against FCI. The benchmark does not inject redundant operators.

### Recorded CPU results

All 16 of the four-way electronic cases met the fixed targets. The following
single-run totals include chart search, original-Hamiltonian re-audit and
arithmetic compilation (independent FCI/input setup excluded for all modes).

| Case | Existing terms → exact independent terms | Numerical (s) | Geometric (s) | Arithmetic (s) | Joint (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| H2 STO-3G | 38 → 26 | 0.080 | 0.075 | 0.086 | 0.093 |
| H4 STO-3G | 732 → 360 | 3.885 | 4.901 | 3.013 | 3.972 |
| Fe2S2 CAS(4e,4o) | 732 → 360 | 3.421 | 5.260 | 2.266 | 3.316 |
| Two Hubbard dimers | 12 → 12 | 0.520 | 1.133 | 0.524 | 1.146 |

Maximum energy error: 5.71e-7 Hartree (Fe2S2). Maximum charge/spin error:
2.01e-5. Maximum original-versus-compiled expectation discrepancy: 8.89e-16
Hartree in these states. Maximum joint sphere round-trip coefficient residual:
1.12e-16. All global product-word certificates reconstructed at prime 101;
multi-prime reconstruction and exceptional-prime handling are separately
unit-tested.

For H4 and Fe2S2, the term inventory drops by 50.8%, but compilation costs
0.90–1.1 s and 0.57–0.66 s respectively across the two runs. The final-run
arithmetic-only total was 1.29x and 1.51x faster than the numerical baseline.
H2 and Hubbard show no useful arithmetic wall-time benefit. In the Hubbard
control, the geometric mode selects the actual dimer connectivity and
reduces variational parameters from 43 to 26 (cap 4 to 1), but the additional
candidate search costs more wall time. H4 selects a balanced chart with
60 rather than 43 parameters; joint topology is not uniformly advantageous.
The detailed raw numbers are in [the results JSON](../benchmarks/perc_arithmetic_gyrocomplex_results.json).

Carbonic anhydrase CAS(6e,6o) remains PERC's primary application validation
target but is **not** included: the independently reproduced embedded
Hamiltonian is not in this checkout (see the CA benchmark manifest). Fe2S2
here is the archived small active space, not the full catalyst. Nitrogenase,
forces, bond-rank scaling, learned atlas transferability, correlated molecular
dynamics, GPU performance, adaptive frame discovery/joint variational sphere
optimization and the uniform arithmetic-hyperspherical compressibility
conjecture remain unvalidated.

Unit tests: `tests/test_perc_arithmetic_gyrocomplex.py`. The isolated
benchmark harness excludes ToPE's optional protein-graph dependencies, so a
passing isolated run is not a full package-install validation.

### Regression test receipt

Final isolated PERC suite: **450 passed, 42 skipped, zero failures/errors**
(492 collected, 210.16 s on one CPU thread). This includes all 13 new
arithmetic gyrocomplex tests. The initial environment lacked optional PySCF
and CBLAS development headers; after installing PySCF 2.15.1 and making the
matching Debian libblas-dev CBLAS headers and linker path available, the
full isolated suite completed successfully. No repository code was changed
to suppress the dependency errors. CUDA/backend-dependent skips remain.

```bash
python benchmarks/perc_cpu.py --isolated --tests --threads 1
```

Runtime: Python 3.12.16, PyTorch 2.16.0+cpu, NumPy 2.3.5, SciPy 1.17.0.
This is an isolated PERC verification, not the complete ToPE graph,
GPU, distributed or production application suite.
