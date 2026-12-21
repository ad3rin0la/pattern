# PERC Transformer–DNC: certified simultaneous electronic compression

## Status and objective
Design proposal, not an implemented integration or a proof of universal compression. The native electronic solver remains the authority for physical accuracy. Compress before electronic operations, not after determinant-space expansion.

State: (MPS/TTNS wavefunction, MPO Hamiltonian, orbital gauge U, hierarchy T, tangent map, generator library G, preconditioner A0, DNC memory, certificates).

Cycle: retrieve → predict → contract → certify → refine → store.

## Architecture
- Electronic tokens: local wavefunction and Hamiltonian tensors, connected cumulant factors, response generators, residuals, collective gyrotensor coordinates, particle-number and spin labels.
- Sparse combinatorial attention: Y_c = sum_{d in neighbors(c)} alpha_cd Transport_{d→c}(X_d). Use mutual information, coupling, connected correlation, response energy scale and residual as features. Preserve symmetry and gauge covariance.
- Hodge–Green communication: L_k = B_k†B_k + B_{k+1}B_{k+1}†; apply (L_k + mu I)^(-1) through matrix-free Krylov or multilevel methods, not dense inversion. Learn local and collective filters.
- DNC banks: wavefunction tensors, MPO factors, generators, cumulants, response/Krylov spaces, preconditioners, gradients, topology and certificate metadata. Store validity domain and gauge. Retrieve by electronic motif and transport to current coordinates.
- Novelty: nu(g)=||(I-P_memory)g||/||g|| for nonzero g. Write independent components above tolerance; recompress/evict under a memory budget and recertify. Smooth motion alone does not bound memory.
- Transformer proposes orbital rotations exp(kappa), bond allocations, MPO factors, topology merges/splits, generator selection, preconditioners, memory retrieval and collective coordinates. Native solver accepts or rejects; fallback to native refinement.
- Connected generating functional: W=log Z with Z the normal-ordered Grassmann-source expectation. Store reusable differentiable tensor subcircuits, not full RDMs; directional response delta W=delta Z/Z. Evaluate requested observable contractions only.

## Certification
For C=B+LC with ||L||≤rho<1, and reconstruction error ||R_M(X)-X||≤tau on encountered iterates, compressed iteration Ctilde_{j+1}=R_M(B+L Ctilde_j) obeys
||C-Ctilde_j|| ≤ rho^j ||C-Ctilde_0|| + tau(1-rho^j)/(1-rho).
Proof: triangle inequality and contraction give the one-step recurrence; sum the geometric series. Allocate tau≤epsilon(1-rho)/2 and initial error contribution ≤epsilon/2.
For a retained orthogonal generator projector P, source defect delta_B=||(I-P)B|| and leakage eta=||(I-P)LP||, the projected fixed-point error is bounded by delta_B/(1-rho)+eta||B||/(1-rho)^2. Add tensor truncation contributions with compatible norms. Independently certify full response residual, wavefunction/reference error, Hamiltonian approximation and observable/cumulant error; projected residual alone is insufficient. Learned estimates are not certificates.

## Training
Optimize energy, force, wavefunction, connected correlation, response and memory losses plus measured cost. Penalize sum of squared wavefunction and MPO bond ranks, cumulant generator counts, squared response ranks and memory size. Supervise with discarded Schmidt weight, closure leakage, contraction, orbital gradients, innovation, residuals and wall-clock cost. Compare against native solver at equal physical accuracy.

## Mathematical target
Transport response families into compatible reference spaces. Kolmogorov width d_n(C)=inf_{dim V=n} sup_{x in C} inf_{v in V}||x-v||_phys. Uniform stretched exponential decay A exp(-alpha n^beta) implies n(epsilon)=O(log(1/epsilon)^(1/beta)). Transformer supplies nonlinear transport; DNC supplies reusable linear generators. Transport and decoder complexity must also be bounded.
For specified molecular families seek simultaneous bounds on wavefunction bond rank, MPO rank, connected generator rank, response bond rank and local DNC memory, each polylogarithmic in N/epsilon, with uniform rho<1. With O(N) cells, bounded local storage factors, sparse attention and controlled reconstruction, total information storage is O(N polylog(N/epsilon)); at fixed intensive accuracy seek O(N). These are conditional storage bounds, not runtime guarantees or established molecular theorems.
Compose reusable local electronic motifs plus intermotif and innovation corrections. Bound each separately; global novelty can grow even if local novelty is bounded.

## Shared engine integration
PERC-EN: native correlated reference and certified corrections.
PERC-CCANN: transferable electronic motifs and interaction composition.
PERC-MLIP: energy/force proposals and adaptive electronic correction triggers.
For MD, retrieve, gauge-align, solve unresolved corrections, certify, then update memory. Track retrieval, transport, innovation and certification costs separately. Forces require independent accuracy and conservation validation.

## Implementation sequence
1. Tensor-valued tokens and native MPS/MPO interfaces.
2. Compressed generator memory and gauge-aligned transport.
3. Residual-driven enrichment and bounded memory recompression.
4. Symmetry-equivariant sparse combinatorial and Hodge–Green attention.
5. Orbital, topology, bond and preconditioner proposal policies.
6. Connected generating-functional memory and differentiable contractions.
7. Joint certified representation optimizer and native fallback.
8. Transported Kolmogorov-width diagnostics.
9. GPU-resident batched contractions and profiling.

Suggested modules: transformer/{electronic_tokens,tensor_attention,combinatorial_attention,hodge_green_attention,orbital_policy,compression_policy}; dnc/{generator_memory,wavefunction_memory,gradient_library,cumulant_memory,response_memory,gauge_transport,innovation_detection,memory_recompression}; response/{tensor_response,connected_functional,adaptive_preconditioner,closure_contraction}; joint/{electronic_controller,representation_optimizer,certified_update,complexity_monitor}. Reconcile with existing repository interfaces before implementation.

## Validation
Hydrogen chains (equilibrium and stretched), replicated interacting fragments, carbonic anhydrase CAS(6e,6o) and expanded active spaces/reaction trajectories, Fe2S2 regression, nitrogenase FeMo-cofactor. Measure all compression ranks, memory bytes, innovation, contraction, closure, energy/force errors, residuals and wall-clock simultaneously. Ablate transport, memory, attention, topology and preconditioning. Compare cold/warm starts at equal accuracy. Include gap closings, out-of-distribution geometry and memory eviction failures. Finite benchmarks cannot prove uniform asymptotic bounds. Universal efficient compression for arbitrary electronic Hamiltonians is not guaranteed.
