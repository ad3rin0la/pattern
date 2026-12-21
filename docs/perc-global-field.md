# PERC Global Field Engine — experimental integration

## Scope and branch audit

Base: `claude/pattern` at `e777397dc275c6250cdfd0f213f90e3c095613a0` (merged shared-density PR #21).

* `global_complex.py`, `global_tensor_operators.py`: reuse the fixed near/far
  chart and quadratic multipole expansion rather than duplicating it.
* `complex.py`: reuse ChainComplex, weighted MatrixFreeHodge and metric
  operators; the new regularized solve operates in original coordinates.
* `compression/cholesky.py`, `integrals.py`, `gradients.py`: reuse integral-direct
  density factorization and its fixed-pivot native analytic force path.
* `hyperspherical*.py`: existing angular/symmetry encoders remain available;
  basis construction and reduced SU(2) contractions are not replaced here.
* `codex/perc-density-field` (4 commits ahead, 0 behind): includes MPO purification,
  OperatorDNC and temporal modes. `codex/perc-stokes-spacetime` (15 ahead, 0 behind)
  includes charge-preserving MPS/MPO, solver residual and temporal benchmarks.
  These are not merged into this PR. `codex/perc-operator-memory` (19 ahead, 5 behind)
  includes neural banks and streaming-force work. The new memory is a small
  deterministic one-body dictionary and does not claim equivalent learned control.
* `codex/perc-continued-mlip` and `perc/cuda-resident-optimization` are ancestors
  of the base (6 and 55 commits behind, respectively).

Direct git clone was blocked by missing shell credentials. Files necessary
for the implementation and targeted tests were fetched through the GitHub
connector. Tests ran against those exact repository modules under namespace
packages; full package import, full CI and unrelated dependencies were not
validated locally. No changes to the base branch or experimental branches.

## Shared interfaces

```python
from tope.quantum.perc.global_field import GlobalFieldEngine, GlobalCCANN
from tope.quantum.perc.mlip import PERCCCANN, PERCMLIP, PERCEN
engine = GlobalFieldEngine()
model = PERCCCANN(global_field=GlobalCCANN(width=32, engine=engine)).double()
# Train via model.loss on valid reference samples first.
simulation = PERCMLIP(model)
# For the native reference, determine pivots once with molecular_integrals
# (eri_format="cholesky", backend="cpp") on the chart geometry:
# teacher = PERCEN(global_engine=engine, fixed_pivots=pivots, native_library=lib)
```

Default constructors retain prior behavior. Global-only CCANN has fixed-size
mean pooling, invariant centered radial features and nonlinear reconstruction;
no pair enumeration. It is not a pretrained potential, is not size consistent
and may alias physically different geometries. The fixed-factor teacher uses
the existing C++ analytic derivative path (including Pulay terms); a pivot
chart is required and may fail outside its valid region. No hard rank switching
inside a force calculation. The existing smooth MLIP reference blend retains its
switch derivative. The global-only model and the default pair model are
different potentials: retraining is required, not a checkpoint conversion.

All channels implement or adapt aggregate → propagate → reconstruct. A factor
field is U G U†; DF uses L[p,q,x], THC uses X[p,u] and B[u,x] with Z=BBᵀ;
THC J/K does not form a four-index array. THC still allocates an auxiliary
u-by-u matrix for exchange; fitting THC factors is out of scope. Collective
operators Q_x=dΓ(L_x) satisfy [Q_A,Q_B]=Q_[A,B]. For orthonormal spin orbitals,
H=dΓ(h-½Σ L_x²)+½Σ Q_x². The one-body callback defines the fermionic
representation; real spatial DF factors need spin doubling before use with
spin-orbital states. AO J/K uses the existing chemists' convention. Ordered
covariance is ⟨δQ_x†δQ_y⟩, derived from a normalized state rather than independent
marginal estimates. Higher cumulants and compressed MPS callbacks remain future
integration work. One-body dictionary closure is not correlated Fock-space closure.

Weighted chain Hodge:
B_k B_(k+1)=0; B_k†=M_k⁻¹ B_kᵀ M_(k-1).
Delta_k=B_k†B_k+B_(k+1)B_(k+1)†.
Solve M_k(Delta_k+μI)x=M_k J with sparse actions; for exact SPD metric and
boundaries the residual gives ||error||_M ≤ ||J-(Delta+μ)x||_M/μ. Inexact nested
metric solves and rounding are not included in the bound. Hodge CPU solve is
not currently differentiable. Topological Laplacian is not a Coulomb kernel.
The spectral grid channel is a caller-defined FFT convolution, not a full PME
implementation (particle assignment/Ewald self and surface terms are absent).
Fixed multipole chart uses existing exact near blocks and approximate far
blocks. Its opening parameter is not a certified force error estimate.

## Conditional theorem and what was tested

Let m_k ≤ C_m(k+1)^(d-1) be incremental generator multiplicity per interface,
||X_k||_phys ≤ A exp(-αk), and reconstruction have size-independent stability
constant C_R in the selected output norm. Then truncating to K gives
error ≤ C_R A exp(-α(K+1))/(1-exp(-α)). Taking
K=O(log(1/ε)) and summing multiplicities gives per-interface rank
O(log^d(1/ε)). This is conditional. Polynomial rank-controlled state
reconstruction, bounded interaction lists, matrix-free discovery cost and
variational force/temporal stability are additional hypotheses, not consequences
of the tail sum. Work for a single field apply may be O(N r^a) on a suitable
hierarchy, not necessarily for the electronic solve. CompressionBudget computes
the conditional bound for user-supplied constants; it does not infer them.

Run:
```sh
python -m pytest -q tests/test_perc_global_field.py tests/test_perc_mlip.py
python -m benchmarks.benchmark_perc_global_field --native
```

Local targeted **10 passed** (7 new and 3 existing): DF/THC J/K and RHF,
fermionic density square and ordered covariance, weighted Hodge residual,
spectral identity, multipole equivalence, one-body Lie closure/cap,
invariant model finite-difference force, smooth switching, training backward,
native fixed-pivot H2 forces and existing MLIP behavior.
CPU only; native test builds C++ library in a temporary directory.

### Measured results

See `benchmarks/perc_global_field_results.json` for raw observations.
CPU Torch 2.16, one thread. Median of seven warm applications; no dense kernel
built for the synthetic benchmark. Dense bytes are a hypothetical allocation,
not a measured peak or speedup. Known orthogonal Fourier modes have exponential
spectral decay by construction and all modes are excited. Force differentiates
the analytic source with a fixed operator. Not an ab initio molecular trajectory.

At 32,768 sites and operator tolerance 1e-6: rank 20; factor storage 5.24 MB
versus 8.59 GB hypothetical dense array, apply about 0.27 ms; response relative
error 4.35e-8; energy/site error 8.63e-10. Force max error 1.77e-6 **fails** the
same tolerance. Bounding the force tail using exact omitted mode amplitudes
and max source derivative selects joint rank 22 and measured force error
3.78e-7. This bound is specific to the constructed family, not a certification
of a generic molecular operator. Temporal reuse of two known channels gives
zero residual; independent diagonal channels with cap 4 leave 28 unresolved
at N=32. A capped dictionary cannot manufacture compression.

Native STO-3G H chains (1.4 bohr separation, Cholesky entry threshold 1e-8):

| H atoms | global ERI rank | packed bytes | dense ERI bytes |
| ---: | ---: | ---: | ---: |
| 2 | 3 | 72 | 128 |
| 4 | 10 | 800 | 2048 |
| 8 | 26 | 7488 | 32768 |
| 12 | 42 | 26208 | 165888 |
| 16 | 58 | 63104 | 524288 |

H8 RHF energy error 6.03e-9 Hartree vs dense. No dense reference for H12/H16.
Global rank grows with N: this does not disprove a *per-interface* rank
theorem, but rejects equating global DF rank with a size-independent channel
count on this sample. No evidence yet of uniform molecular correlation decay,
joint correlated-state rank inheritance, stable general force assembly,
molecular-scale learned DNC discovery or bounded temporal reuse.

## Remaining work / merge gates

- Run full repository tests and CI, including optional C++ build and GPU.
- Bridge MPO/purification and OperatorDNC in the density/Stokes branches with
  a shared physical metric, orbital gauge transport and rank certification.
- Supply matrix-free correlated operator application, higher cumulants,
  actual learned controller, error-driven smooth chart transitions, periodic
  particle-mesh energy/forces and a size-consistent equivariant CCANN.
- Validate correlated H chains, carbonic anhydrase CAS(6e,6o), Fe2S2 and
  nitrogenase; benchmark actual end-to-end work and peak memory. None of
  these multireference benchmarks were run here.
- The simple geometry pooling and one-body memory are research primitives,
  not production replacements for the existing PERC electronic solvers.
