# PERC: self-consistent energetic topology

Core experimental representation and solver policy, without Topotein. The interaction support is
an immutable face-closed simplicial complex with a separate active operator
mask. Physical scores are normalized by caller-provided units and thresholds.
Connected candidate discovery is bounded and can miss nonlocal interactions;
supply electronic/response edges and explicit seeds. The F2 persistence
routine is an explicit small-system simplicial reduction, not a scalable
multiparameter persistence implementation. Each observable can retain its
own support; the energy and its forces must derive from one scalar chart.

Use `from tope.quantum.perc.adaptive_topology import ...`.
Correlation hierarchy returns the existing GlobalComplex type; the rank
planner uses a dense SVD tail, and topology selection takes independently
audited errors. These are planning primitives, not a rewrite of the
native SU(2) DMRG tree or a proof of wavefunction accuracy. Schur reduction
is exact for the supplied nonsingular eliminated block, with source
correction and lifting. Frame alignment assumes a common whitened metric.

Self-consistent topology outer iterations require an explicit solve, proposal and independent
audit callback. They report cycles, iteration exhaustion and audited
stability. There is no automatic convergence proof or universal tail bound.
Omitted-cell audits are conditional on valid supplied norm bounds; missing
or unenumerated bounds fail closed. A smooth fixed union of candidate cells
and consistent energy zero enables conservative transition forces. The
reference Verlet driver does not mutate the support during a trajectory;
repartitioning requires an independently validated smooth chart transition.
Do not use an undifferentiated electronic score in a force calculation.

## Reproduce

    PYTHONPATH=benchmarks python -c "from perc_cpu import isolate; isolate(); import pytest; raise SystemExit(pytest.main(['-o','addopts=','-q','tests/test_perc_adaptive_topology.py']))"
    OMP_NUM_THREADS=1 python benchmarks/perc_adaptive_topology.py --system water
    OMP_NUM_THREADS=1 python benchmarks/perc_adaptive_topology.py --system electrolyte
    OMP_NUM_THREADS=1 python benchmarks/perc_adaptive_topology.py --system hydrogen --forces

The optional molecular benchmark uses existing independent PySCF counterpoise
references. It evaluates every subset of three fragments and audits the
omitted coefficients; it is retrospective and cannot establish a speedup.
Energy and force norm bounds use the triangle inequality for that finite
fragment expansion. No tail claim outside this universe. The regression
tests exercise closure, persistence, discovery, observable separation,
operator tail, Schur lifting, cycle detection and conservative dynamics.

## Scientific milestones not established by these primitives

* Prospective candidate discovery and speed/accuracy on larger water and
  electrolyte clusters; independent spin and nonlinear Cartesian response.
* Native correlation-guided tree DMRG rewiring with Fe-S regression and
  comparison against the fixed native solver.
* Carbonic anhydrase: independently reproduce the embedded CAS(6e,6o)
  integrals and ten-frame PES before adaptive energetic topology refinement. No computed enzyme
  barrier, force or spin result is claimed.
* Reactive adaptive QM/MM dynamics with chart transition, charge/spin and
  boundary audits, and full multiscale protein/transporter response.

## Native solver integration

`PERCSolver().solve(z,R,method="rhf",groups=...)` plans a
finite-system isolated-subset expansion (set method='rks' or
'dmrg' for alternate native solvers) from a bounded connected graph and
audits the result against a full native RHF (default), RKS or DMRG solve.
Input geometry and force tolerance are in angstrom and eV/angstrom. The
fragment charge convention is explicit; basis options indexed by atoms
must be supplied per subset. This is an isolated-fragment expansion, NOT
a counterpoise expansion, periodic solver, or an automatic QM/MM partition.
It raises when the pointwise audit fails. The full audit costs a reference
solve; no speedup is claimed. For reuse at new geometries, the returned
FragmentChart from plan_native_fragments must be independently validated.

```python
from tope.quantum.perc import PERCSolver
from tope.quantum.perc.solver import plan_native_fragments
solver = PERCSolver()
result = solver.solve([1,1,1,1], [[0,0,0],[0,0,.74],[0,0,4],[0,0,4.74]],
                      method="rhf", groups=[[0,1],[2,3]],
                      cutoff=8., max_order=2, forces=False)
```

`solver_resolution` binds native or trained local multimodal solver
options to fixed energy charts. `fragment_resolution` binds fixed fragment
complexes. `topology_policy` uses existing SmoothResolution transition forces
and a reference callback; unified `topology_options={"policy": policy}` audits the actual
blended energy and forces. Never use pointwise topology selection as an MD
force without chart blending. Numerical precision, electronic method, order
and rank are actual solver choices, not jointly trained automatic decisions.

`adaptive_schmidt_search` rebuilds native orbital trees using pilot mutual
information and active interaction cells, reoptimizes each tree and uses
the existing joint operator/state rank search under a common audit
reference. Its reference is variational unless an independent reference is
supplied. `topology_adaptive_dmrg` also passes correlation-informed trees into
the existing reduced-engine rotation search. Arbitrary warm-state transfer
and scalable MI remain open. The carbonic anhydrase electronic runner uses
adaptive topology by default (use `--fixed-topology` as the reference) for supplied provenance-checked embedded CAS Hamiltonians;
the real embedded integrals and independent embedding energies are still
required. No enzyme PES has been reproduced by this change.

`device_pairs` uses bounded blocks on the coordinate device (quadratic
work; CUDA/MPS execution not benchmarked). Combinatorial discovery still
uses CPU metadata. `topology_response` derives a coarse preconditioner for
the existing full residual-checked linear/nonlinear response solve.
`native_qmmm_resolution` combines native electrostatic RHF energies and
QM/MM forces with an explicit user-supplied MM/boundary residual; the
fixed chart can be mixed using the existing conservative policy and
integrator. It does not generate link atoms, choose reactive charge states,
or provide validated adaptive-boundary or polarizable MM forces.

Additional integration regressions: tests/test_perc_topology_solver.py.

## Unified execution contract

Adaptive topology is intrinsic to PERC's public solver dispatch. Native calculations with a supplied chemically valid fragment partition adapt by default; a frozen audited chart policy is selected through topology_options. Other calculations retain their full representation and report why, rather than silently introducing fragmentation. Use solve_fixed or adaptive_topology=False for reference controls. Energy/force tolerances are supported by the molecular entry point; spin and response tolerances belong to the corresponding operator or response solvers. The previous separate execution method names and modules are retired. No global performance, universal convergence or production reactive dynamics claim follows from this consolidation.

The unified solver also exposes solve_active_space (adaptive orbital tree and rank search by default, Hartree), solve_response (full operator with optional affinity-driven coarse preconditioner), and qmmm_resolution (fixed-region native chart builder). Each retains independent fixed controls; the benchmark and integration regressions exercise these methods.

## Further core development

Native fragment discovery accepts bound_provider(complex,state) returning per-cell observable norm bounds and an outside-candidate tail. Set bound_kind to certified or calibrated; the latter is an empirical assertion, not a proof. No full-system reference is called in this mode, and a full-system subset is forbidden. Bounds must account for the actual fragment method and geometry; unknown bounds fail closed. No general electronic-state-derived certified tail model is supplied.

Representation and select_representation jointly search candidate topology, order, rank, spatial level, precision, fidelity and tree with a caller-supplied real solver/cost/error evaluator. This is a bounded discrete search, not a trained universal policy. Device-connected cell joins use PyTorch on the input device; orchestration and existing electronic contractions are not fully GPU-native.

transport_state projects a small native SU(2) state into an arbitrary target tree with graded fermion permutation and an explicit overlap audit. This is dense, returns a native reference SU2TreeDMRG model, and does not migrate native kernel caches. Large-state continuous recoupling/reordering remains open.

adaptive_qmmm uses smooth products of whole-fragment promotion gates, charge-matched predefined charts and transition forces. The user supplies consistent MM/boundary residuals and independent reference. No covalent link-atom or reactive charge/spin changes are implemented. The CA benchmark accepts --compare for matched independent-reference fixed/adaptive timings; no speedup or real enzyme reaction surface is claimed without verified embedded Hamiltonians.

Electronic-bound callbacks can now inspect cached native subset density and SCF residuals. GroupedOmissionCalibration supplies one-sided held-out group margins (Bonferroni across observables), with infinite margins for inadequate calibration. Its predictor and independent labels are not trained by default. Candidate joins run on the coordinate device or candidate_device; explicit seed expansion uses CPU metadata. Bounded small-state transport is attempted as a warm start of alternate Schmidt trees; failed fidelity/cap audits fall back to a fresh state and are recorded. The dense cap remains essential.

Run `OMP_NUM_THREADS=1 python benchmarks/perc_topology_performance.py --output timing.json` for a native H2-dimer held-out control. This reports offline calibration time separately, alternating warmed wall-clock timings, independent fixed reference error and speedup only on accepted points. Deterministic geometries do not establish statistical coverage. The zero predictor in this control is deliberately not presented as a transferable electronic model.

## Learned and local topology development

LogRidge fits nonnegative electronic omission and measured cost targets on explicit training groups. Held-out group calibration, feature-range rejection, and an independent numerical evaluator control use. The native training control uses H2 dimers/trimers and actual density features and wall-clock labels; it does not train cross-chemistry transfer or rank/precision/fidelity differences. The joint controller ranks full candidate tuples before real audits. Device COO incidence and grouped bilinear kernels use PyTorch dispatch; GPU parity is tested only when the devices exist. Local SU(2) transport uses exact bounded recoupling and graded sibling swaps without dense reconstruction; memory/multiplicity caps reject unsupported moves, and backend caches must be rebuilt. Link boundaries redistribute cut MM charges and pull back link forces; user-defined MM/bond corrections and fixed closed-shell charge states are required. This is not a general reactive charge equilibration scheme.

Run python benchmarks/perc_topology_learning.py --output artifacts/topology-learning for training, held-out diagnostics and 4/6/8-atom native timing controls. The checkpoint-to-FCIDUMP exporter in benchmarks/carbonic_anhydrase/export_embedded_cas.py uses explicit occupied/virtual choices and a frozen-density RKS potential difference, not the published projector/FNO method. It requires actual converged checkpoints and records offsets, stationarity, orbital definitions and checksums; no physical enzyme results are claimed without execution.

The independent chemical-transfer control trains energy and force error targets on H2, He and LiH dimers, calibrates on separate geometries, and evaluates wholly held-out HF/water families. It records extrapolation errors and rejects inputs outside the training feature box; coverage for unseen families is not guaranteed. Independent PySCF labels must be recalibrated for native basis/method discrepancies. The checkpoint exporter also has a real 8-hydrogen B3LYP-to-CAS(6,6) regression; this validates the export interface, not the enzyme embedding protocol.


## Generalized incidence and validated topology

The existing PERC modules own all of the following; no separate framework.
- complex.py: ChainComplex, chain_defect, embedded_chains (real infimum and supremum bases), CellMetric and HodgeOperator. PERC.chain_complex and AdaptiveComplex.chain_complex construct face-closed supports without activating closure-only energetic cells. Their incidence methods operate on active physical cells by default. Unsigned incidence is not a boundary.
- hierarchical_incidence.py: generalized_incidence, incidence_gram, CellularSheaf. Matrix-valued cover maps must commute on every face-poset diamond. The signed coboundary is checked separately. Sheaf hodge takes dual-chain metrics; hodge_cochains accepts cochain metrics and returns the operator and explicit cochain/dual coordinate transformations.
- topological_renormalization.py: chain_map_defect and bounded real algebraic chain_reduce. The maps P, I and homotopy H satisfy PI=1 and 1-IP=BH+HB. Algebraic cancellation preserves real homology, not physical energetics, persistence or integral torsion. Existing Schur response reduction remains independent.
- hierarchical_response.py: hodge_response solves the full physical operator for every projected source, reports all nine source/output sector blocks, and audits reconstruction against a direct full solve. Input K and source must be in Hodge-whitened coordinates. No assumption of sector invariance.
- device_contractions.py: DeviceHodge uses existing differentiable COO scatter contractions for weighted sparse Hodge actions. Metadata is built on CPU, execution stays on the chosen device. Only real positive diagonal metrics are supported on this path; MPS float32 and CUDA parity require hardware.
- topology_refinement.py: optional independent topology_audit in joint representation selection; topological tolerances are explicit and separate from energy bounds.

HodgeOperator is matrix-free for the Laplacian action. SPD non-diagonal metric factorization, embedded homology, projector bases and chain cancellation are bounded dense references, not scalable sparse solvers. Real homology ranks depend on numerical tolerance. Existing F2 persistent homology is unchanged; no embedded persistence or sheaf persistence is claimed. A physical coupling operator can be signed/indefinite; a Hodge inner product must be SPD. Generalized incidence Gram operators are PSD but not conventional Hodge operators. See tests/test_perc_chain_algebra.py for controls.


## Sparse metrics, persistence and physical learning
OperatorMetric accepts sparse Gershgorin-certified SPD metrics or an explicitly caller-certified operator, with iterative residual checks. MatrixFreeHodge works in original coordinates (no dense square root or projector basis); projections solve compatible normal equations and audit harmonic constraints and metric orthogonality. Ill-conditioned problems may fail iterative convergence. Matrix-free response uses original-coordinate state sources rather than dual forces. Existing whitened Hodge API remains independent.

Embedded persistence computes real rank invariants on nested infimum/supremum chains without adding physical face scores; fixed sheaf persistence uses dual chain inclusions on a closed filtration (dual of cohomological restriction). Both are bounded dense numerical reference algorithms, not scalable persistence engines or persistence for retrained sheaves. ConsistentRestrictionMaps learns common latent orthonormal frames; the resulting partial-isometry map family obeys diamond consistency by construction but does not represent arbitrary sheaves.

Sparse filtered cancellation uses Markowitz pivots, CSR maps and explicit equal-birth restriction, and audits the chain contraction and filtration maps. Device pivot kernels operate on COO arrays with bounded fill, then host-level maps and independent parity audits; no full GPU reduction orchestration claim. Sparse intermediate multiplication may still exceed final nnz budget before checking.

Joint topology policy fitting includes distinct physical/topological errors and measured cost; final evaluation is independently audited. Run python benchmarks/perc_hodge_response.py --output artifacts/hodge-response.json for actual RHF water independent-particle electronic response, spring mechanical and toy ionic diffusion controls, measured joint-policy labels and sparse cancellation timings. These are not protein validation.

Protein geometry control: python benchmarks/perc_structure_topology.py local_ca.xyz --cutoff 2.5 --output ca-graph.json (or --independent-only to run SciPy controls). For a membrane structure, use --format pdb --cutoff 8 to build a C-alpha contact graph. The ten-frame CA independent result is stored in benchmarks/carbonic_anhydrase/contact_graph_independent_control.json with source hash. All ten graphs connected at 2.5 A; cycle ranks are graph-only, not filled-complex or pore homology. Actual PERC execution on those coordinates and membrane structure results are not yet verified. The benchmark is not an electrostatic, dynamical or chemical reaction calculation.


## Self-consistent learned energetic sheaf
The core joint snapshot EnergeticSheafRepresentation includes active interaction support and closure, validated base boundary, cell-dependent stalk dimensions, compositional restrictions, local SPD metrics, positive coupling strengths, interaction order, rank, fidelity, spatial level and precision metadata. EnergeticSheafModel learns descriptor-conditioned shared orthogonal frames via skew matrix exponentials, SPD metrics via factorization plus a floor, and positive strengths. Its expressive family is shared-channel partial isometries, not general sheaves. Closure-only faces remain auxiliary variables, not active coupling terms.

The physical reference model solves E(x)=1/2 sum x_c^T G_c x_c - sum b_c^T x_c +1/2 sum over active cofaces w_c ||x_c-T_fc x_f||^2. This deliberately treats the metric as a local energy stiffness in this particular quadratic model. It is not a general identity between physical stiffness and Hodge metric. A bounded differentiable dense training solve and sparse audited execution share this functional. fit_energetic_sheaf jointly supervises maps, metrics, weights, energy and response stalks; no audit labels are used for online fitting. solve_energetic_sheaf regenerates T/G/weights for each proposed support, stalk/rank/order/fidelity tuple, solves actual stalk states, independently audits and selects by explicit cost (default stiffness nnz proxy), and feeds damped stalk states back to descriptor construction. It requires stable physical state, support, dimensions and learned operators, and fails closed on nonconvergence or cycles. Candidate proposals, physical descriptor definitions, sources, reference audits and coordinate transport are caller-owned. Fidelity/precision metadata do not dispatch a new electronic calculation; the model currently predicts a real quadratic surrogate in float64. This is pointwise self-consistency, not a globally variational nonlinear electronic energy or conservative molecular dynamics. If operators depend on the solved state, the frozen-chart energy is not a derivative of the entire self-consistent feedback map.

Run benchmarks/perc_energetic_sheaf.py for a learned two-channel contact response on water geometries with held-out angles and independent direct block reference. This is a model harmonic response, not a calibrated force field or electronic response. Report failed heldout points, rather than claiming convergence on every geometry. Native molecular/electronic training data, transferable physical descriptors, adaptive nonlinear electronic embedding and force/response derivative audits remain outstanding.

Native electronic feedback adapter: PERCSolver.solve_native_energetic_sheaf evaluates actual closed-shell RHF/RKS/DMRG FragmentChart for each candidate, passes native energies, forces (optional), increments and available electronic diagnostics into describe and independent audit, and uses DMRG bond_dim=rank. It caches fixed-geometry calculations, defaults to subset-count cost proxy, and rejects unsupported precision/spatial/tree options. RHF provides density and SCF residual; RKS/DMRG currently provide energy and optional finite-difference forces, not full correlated density. The generic loop also accepts a physical_evaluate(res,feedback) provider and passes its result to describe/audit. The native adapter does not feed the learned sheaf potential back into the electronic Hamiltonian. Fully reciprocal electronic embedding must be separately implemented and audited.


## Reciprocal electronic–sheaf variational energy
coupled_active_space / PERCSolver.solve_coupled_energetic_sheaf solve the frozen-chart energy in Hartree:
E = <psi|H0|psi> + 1/2 x^T K x - b^T x + sum_a x_a <psi|W_a|psi>.
W_a is a caller-specified real symmetric spin-free spatial one-electron operator per active stalk component. The electronic solve uses H_eff=H0+sum_a x_a W_a; the reciprocal stalk solve uses K x=b-<W>. Energy accounting uses H0, not H_eff, to avoid double counting. The original determinant-sector eigenresidual, stalk gradient, energy descent, state step and energy change are checked independently. The optional relaxed real tangent Hessian after eliminating x detects local negative curvature, not global optimality. This is nonconvex; use multiple starting stalk values if competing minima are suspected. Normalized real fixed-particle/fixed-spin states only.

Backend fci uses independent determinant spin-sector diagonalization; su2 uses native reduced tree sweeps with warm states, weighted uses compiled weighted complementary channels (native_kernel required). All are currently restricted to 2–6 spatial orbitals by the independent full-sector residual and stability audit; no large active-space scaling claim. Integral source includes the nuclear/embedding constant. No calibrated electronic coupling operators are inferred. The sparse sheaf Hessian is frozen and the learned metric is treated as local stiffness only in this model. The adaptive coupled wrapper uses the existing outer fixed-point controller with reciprocal inner solve, rejects unconverged candidates, checks phase-invariant wavefunction changes and adapts support/stalk/rank/learned maps/metrics. Currently it requires a fixed electronic basis and dmrg fidelity; the FCI backend is an audit control. Changes of learned maps with state are OUTER chart updates, not differentiated terms in a single global functional. No conservative nuclear forces, nonquadratic stalks, arbitrary higher-body coupling, joint electronic orbital optimization or globally variational state-dependent representation are claimed.

Run python benchmarks/perc_coupled_sheaf.py --output artifacts/coupled-sheaf.json for actual native H2/STO-3G integrals at three separations, illustrative scalar coupling, independent PySCF spin-zero FCI minimized over the stalk, and PERC FCI/SU2 comparison. See tests/test_perc_coupled_sheaf.py for independent analytic singlet Hubbard control and variational derivative test.


## Nonlinear differentiable electronic–sheaf embedding
The new nonlinear fixed-chart reference functional is E(v,x)=v^T H v + x^T K x/2 - b^T x + sum q_a x_a^4/4 + sum (x_a + beta_a x_a^2/2) v^T W_a v. q is positive and K SPD, ensuring bounded stalk energy for fixed finite electronic operators. Nonlinear electronic potential and reciprocal stalk gradients derive from the same scalar. A bounded real spin-sector solve minimizes the lowest electronic eigenvalue plus environment energy over x; multiple starts are supported, but not a global certificate. Reject degeneracies, negative/near-zero constrained Hessian eigenvalues and residual failures. SpinSectorEmbedding supplies a frozen spin basis and differentiable projection of symmetric one-body operators. The stationary normalized KKT system supplies first-order implicit derivatives with respect to differentiable H, K, b, W, q and beta, including through learned metrics and restrictions from EnergeticSheafModel. The first-order attachment does not provide arbitrary higher derivatives or differentiate through changing support/orbitals, root switches or integral generation. Geometry gradients require externally differentiable descriptors, templates, integrals and basis conventions; no full analytic nuclear force claim.

TransferableSheafCoupling uses a shared network to mix physically supplied orbital-covariant operator templates, predicts positive quartic coefficients and bounded nonlinear coupling, independent of orbital count. Fit_nonlinear_embedding trains against energy, stalks and operator labels using stationary implicit gradients, prohibits declared holdout leakage. Transferability depends on physical template and descriptor quality; not universal. Native electronic baseline is frozen unless projected_H or delta_h is supplied. The nonlinear path uses dense real spin-sector FCI, not yet scalable SU2 DMRG response. The previous linear reciprocal DMRG backend remains available. Benchmark perc_nonlinear_transfer.py uses real PySCF molecular integrals and dipole matrices on H2, HeH+, held-out H4; environment coefficients are synthetic analytic targets, not ab initio environmental training. Independent spin-zero FCI scalar minimization supplies reference states and energies. Report held-out failures without claiming transfer automatically.

The unified solve_learned_nonlinear_energetic_sheaf entry point composes the two learned models and the stationary nonlinear solve in one graph. The adaptive nonlinear entry point uses the existing outer controller, rebuilding and independently auditing each frozen candidate chart. It intentionally detaches discrete chart selection; rerun the selected chart through the differentiable learned entry point. The coordinate-derivative regression changes the baseline one-body operator, learned physical metric, and coupling template together and compares the resulting gradient with fully re-solved finite differences. It is a model coordinate derivative, not a full nuclear force test.


## Differentiable correlated tensor-network embedding
nonlinear_tensor_embedding uses the real fixed-spin SU2TreeDMRG reduced multiplet tensors as variational coordinates, without determinant reconstruction. It factorizes the baseline integral columns into density-channel MPO components with explicit error/storage bounds; the differentiable one-body channel builder retains zero-coefficient channels so gradients do not vanish at a change of sparsity. The current differentiable path uses local magnetic contractions of SU(2) intertwiners, not compiled Wigner adjoints. Optional WeightedSU2 native sweeps initialize a chart, then joint nonlinear variational optimization is performed in local horizontal Grassmann coordinates (QR removes internal gauge; the root is normalized). The solver re-centers and checks electronic tangent and stalk gradients; these are variational manifold stationarity, not full-space eigenresiduals. A matrix-free Hessian-vector action and smallest-Ritz-value audit reject unstable or rank-singular response charts; MINRES adjoint residuals are independently checked. No dense global state or dense global Hessian is needed. First-order implicit gradients propagate through learned K/W/q/beta, sources and explicit delta_h; baseline ERIs, active orbitals and rank are frozen. The solver is CPU FP64, ordered leaves, fixed rank; no global minimum, full nuclear force, GPU backward or derivative across topology changes. The adjoint is a local derivative and does not support arbitrary higher derivatives. Workspace and tangent budgets still limit problem sizes.

PERCSolver.solve_nonlinear_energetic_sheaf and solve_learned_nonlinear_energetic_sheaf dispatch IntegralColumns to the correlated tensor solver; passing a SpinSectorEmbedding retains the old bounded determinant reference. The adaptive variant dispatches IntegralColumns to tensor candidate selection, caches restart tensors and uses phase-invariant local tree overlap when successive charts have the same tree. Different tree topology changes are discrete; no implicit differentiation through selection. Re-evaluate selected fixed chart with gradients enabled. The benchmark perc_tensor_embedding.py tests permutation-symmetric two-electron Hubbard systems at 2,4,8 orbitals with an independent analytic two-state singlet reference; reports failures as such. It does not establish scaling of general large half-filled active spaces.

Numerical stationarity/stability failures in a tensor candidate are rejected rather than accepted or silently regularized; if all candidates fail, the outer result is explicitly unconverged. Operator derivative parity is audited along symmetric matrix perturbations (the determinant reference stores one triangle).

Stationarity correction: the tensor solver uses factorized-MPO local generalized eigenproblem sweeps and reciprocal nonlinear stalk block minimization before joint L-BFGS. Stalled charts receive matrix-free trust-region Newton refinement and bounded small tangent-space root polishing (default at most 64 coordinates). Energy and gradient audits govern acceptance; the original 1e-7 tolerance is unchanged. The optional bounded root Jacobian is in local tensor coordinates, not determinant coordinates. The solver remains experimental until regression and larger-system checks pass.

Root cause of the stalk-gradient CI failure: one_body_channels still carried @torch.no_grad, detaching electronic coupling coefficients even with fixed_channels=True. Remove that decorator; static factor construction remains explicitly no-grad. The new direct MPO derivative regression checks both occupied diagonal and zero hopping derivatives, independent of variational optimization. No residual tolerance changed.

Conservative molecular force reference: coupled_molecular_forces solves the exact packed-pair real SU(2) variational Hamiltonian without ERI/rounding truncation, then evaluates its stationary energy derivative with differentiable native AO integrals, moving Löwdin orbitals, nuclear repulsion, and all supplied differentiable environment parameters (K,b,W,q,beta,delta_h,extra_energy). Exact one/two-body contractions use the same pair operators in the solve and force; energy parity is independently audited. Default 4 AO budget, max_exact_pairs=21, no general QM/MM point-charge integral derivative or orbital optimization, no force across chart changes. SmoothResolution can mix complete chart energies with transition forces. The H2 stretch benchmark checks fully re-solved central differences. This is a bounded complete fixed-chart reference, not production-scale analytic DMRG-SCF/QM/MM dynamics.

Executed independent molecular/structural controls: `benchmarks/independent_coupled_h2_reference.py` directly integrates normalized STO-3G s Gaussians and diagonalizes the two-electron spatial singlet. The five distances and independently re-solved finite difference forces are saved in the corresponding JSON and checked in the coupled force benchmark. `benchmarks/carbonic_anhydrase/reaction_path_geometry_control.json` records the ten actual published geometries' geometric relay coordinate and coordinate file SHA-256 hashes. No embedded CA integrals were supplied, so no CA electronic reaction energy or force is reported. The coordinate sign change occurs between frames 4 and 5; it is not evidence for an energetic transition state.
