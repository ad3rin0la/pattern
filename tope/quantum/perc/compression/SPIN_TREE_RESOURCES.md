# Spin-adapted observable resource extensions (PERC)

Standalone reference prototype for the eight development priorities. Python,
PyTorch, NumPy, SciPy, SymPy, NetworkX, pytest. Run from the directory containing
this package: `python -m pytest -q perc_spin_tree/test_extensions.py`.
Benchmarks: `python -m perc_spin_tree.metal_benchmark`,
`python -m perc_spin_tree.run_extensions`, `python -m perc_spin_tree.h2_response`,
`python -m perc_spin_tree.h2_dynamics`, `python -m perc_spin_tree.hardware_peak`.
For repository usage substitute `tope.quantum.perc.compression` for
`perc_spin_tree` in module invocations.

## Scope and limits

- SpinTree: U(1) particle number and SU(2) irreducible spin representations
  coupled by Clebsch–Gordan tensors. Variational parameters are reduced
  intertwiners; target N,S,M fixed, exact symmetry algebraically, floating
  point roundoff. Supports spin sites and spatial fermionic orbitals; graded
  permutation. CPU reference state audit and training use dense amplitudes
  (default maximum 4096); compiled local parity-even product contractions
  do not require global reconstruction. Each cap is multiplicity per irrep,
  not total magnetic rank. Zero-weight sectors discarded in initialization.
  Reduced coefficient counts exclude fixed CG/sector metadata and runtime
  intermediate memory. Arbitrary fermionic MPO contraction and scalable
  SU(2) DMRG integration not implemented.
- Candidate trees: geometry, correlation and hyperedge affinities, chain,
  balanced, agglomerative and seeded alternatives. GraphState supports
  arbitrary connected simple input graphs including cycles, but dense
  reference audits, bounded chart search and no structural spin symmetry
  or fermionic swap handling. Graph resource optimization uses storage and
  wire length, with correlation/topology in graph generation. Not a global
  network optimizer. Geometry costs exclude external physical legs.
- CCANN: fixed cell sets, downward closed except singleton atomic cells are
  implicit. Optional CorrelatedCellHead is an untrained invariant scalar
  correction; avoid double counting by training the residual against a common
  baseline. Existing model may still gate out long-range cells. Build chart
  union before MD; correlation inputs constant or differentiable. Tests use
  a compatible mock callback, not the full PhysicalCCANN package.
- Exact Cartesian response: nondegenerate finite Hamiltonian derivatives
  through fourth order by multivariate perturbation theory; rejects small
  gaps; static field only. H2 rank-two response subspace fails fourth order
  at all geometries; rank three passes. The full 120 tensor components
  include permutation-equivalent entries (34 independent symmetric components).
  No metal dipole/field derivative data supplied. Minimal basis H2 lacks
  perpendicular polarization. Finite-field independent check also included.
- Conservative MD: differentiable fixed chart blend, velocity Verlet; toy
  model and interpolated 1D H2 Born-Oppenheimer rank-one/full determinant
  charts. Not an on-the-fly electronic MD simulation. H2 force error
  1.08e-3 Ha/bohr exceeds the earlier 1e-4 criterion. No production use.
- Predictor: nearest-neighbor group-held-out ranker, empirical OOD distance,
  no certified feasibility. Fe2S2/FeH/FeS held-out first feasible rank = 1,
  but cost-only baseline also 1; no evidence of transferable advantage.
- CPU benchmarks: isolated processes, one torch thread, Linux ru_maxrss;
  exact disconnected singlet product with a local two-site observable; skip
  normalized disconnected factors analytically. Dense vector baseline,
  not optimized MPS/DMRG. Compilation and search excluded from repeated
  contraction times. No claim of molecular solver acceleration.

## Integral provenance

Compact derived numerical integrals from
https://github.com/asthanalab/BenchmarkQC/tree/main/datasets/benchmarkQC/systems
(source license reproduced in THIRD_PARTY_BENCHMARKQC_LICENSE.txt), packed at
13 significant digits with chemists' 8-fold symmetry. Source archives:

- `fe2s2_chan30e20o_historical_rhf_cas4e4o_point0/inputs/source_integrals.npz`
  SHA256 advertised by source: 5b263fd2bb30f8540fd21a8bce49d02c35ebad831b31e068b9e304aa1db6b4fa.
  This is a historical four-orbital cut of the Li–Chan parent, not CAS(30e,20o).
- `fes_anorccmb_cas6e6o_r2p0000/inputs/source_integrals.npz`
  SHA256 advertised by source: 70a2ca91177945035da6cef9a353f54619e97a2fc0ab6aec5b94567437e670d7.
  JW-equivalent reconstructed frame, original AO/MO centers unavailable.
- `feh_cas9e10o_augccpvtzdk_sfx2c_equilibrium_r1p5680/inputs/source_integrals.npz`
  SHA256 advertised by source: 799b479f93741fcc30d08a303476c5899055a335415f14c9e7607d28fe63fbc6.
  Deliberate projected CAS(5e,5o): freeze occupied indices 0,1, retain indices
  2..6, discard 7..9. Not the original CAS(9e,10o); no claim of full-space validation.
  Frozen energy shift and one-body effective term use standard closed-shell
  frozen-core contractions. Orbital index coordinates are geometric proxies
  and occupation-tensor bipartition MI is a routing proxy; physical spin
  and charge expectation audits are independent. The archive SHA256 values
  are source metadata, not independently recomputed full file checksums.
  Independent FCI diagonalization reproduced Fe2S2 and FeS energies.

Source original Fe–S models: https://github.com/zhendongli2008/Active-space-model-for-Iron-Sulfur-Clusters.

## Reproducibility

Seven standalone tests passed. JSON files contain detailed results. Results
may change slightly with numerical libraries/hardware; exact reference
matching and tolerance audits are the decision criteria. No full Pattern CI.
