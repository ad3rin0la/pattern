# PERC differentiable adaptive resolution

The production Hamiltonian is a deterministic function of the physical
coordinates, not a function of a mutable rank-selection history. This
implementation extends the discrete cost/error allocator with a smooth
runtime layer. Offline candidate construction and scheduling remain
separate from on-trajectory evaluation.

## Common chart contract

Specify smooth deterministic candidate models on a common physical space,
with consistent energy zeros, units, atom/orbital order, electronic sector
and boundary conditions. Each promotion has a scalar differentiable
score s(R), lower and upper transition thresholds. The compact C2 quintic
g(s) is zero/one outside its interval. For a ladder of promotions,

    w_j = (product of earlier g) * (1 - g_j)
    w_last = product of all g

All weights are nonnegative and sum to one. A chart may be skipped only
when its weight and first derivative are exactly zero. Arbitrarily small
nonzero weights are not truncated.

For separately evaluated potentials, the controller implements

    E = sum_j w_j E_j
    F = sum_j w_j F_j - sum_j E_j grad(w_j)

The last term is the transition force. It is essential for conservative
dynamics. This interpolates complete potential surfaces, not raw cores.
For a common electronic Hamiltonian, blend the operators first, then solve
one stationary electronic problem. These two definitions are not equivalent.

## Native compressed electronic structure

    from tope.quantum.perc import molecular_integrals
    from tope.quantum.perc.compression import AdaptiveCholeskyRHF, Transition
    import torch
    z = [1, 1]
    R = torch.tensor([[0.,0.,0.],[0.,0.,1.4]], dtype=torch.float64)
    ints = molecular_integrals(z, R, backend="cpp", eri_format="cholesky")
    pivots = ints.eri.pivots
    model = AdaptiveCholeskyRHF(z, [pivots[:1], pivots],
        [Transition(lambda r: (r[0]-r[1]).square().sum(), 1.5, 2.5)])
    result = model.evaluate(R)

Coordinates are bohr and energies hartree for the native RHF example.
The native library must be built first (see perc_native_cpu.md).
The charts are fixed pivot lists; their represented rank and active set
change smoothly with the coordinates. The Coulomb operator is the
nonnegative weighted sum of chart Gram operators, hence PSD. A single RHF
solve uses the mixed operator. Analytic derivatives include fixed-chart
dL, weight derivatives, one-electron terms, and the Pulay term. Nested
prefix charts share integral generation and directional derivatives.
Fixed MM charges are supported, but only QM-coordinate forces are returned.
A singular chart or failed SCF raises; no silent pivot replacement.

## Other compressed operators

- BlendedERI: weighted Cholesky/THC J and K actions without dense ERIs.
  Differentiable when factors and gates are differentiable. Native analytic
  THC derivatives through moving interpolation points and refitting are not
  implemented. User-provided differentiable factors or energy/force
  callbacks are required.
- SmoothOperatorFamily: lazy ERI/MPO/TT candidate factories, geometry-dependent
  active set and exact operator sums; direct-sum ranks in transition regions
  can exceed either endpoint. No thresholded SVD in the force path.
- blend_mpo: Hermitian weighted sums of MPOs; the default symmetrizes.
  All chart MPOs must preserve the intended particle/symmetry sector.
  A differentiable stationary expectation or separately converged energy/force
  callback is required for molecular forces. General analytic correlated
  DMRG nuclear forces and response are not implemented.
- blend_tt: exact weighted TT direct sum, differentiable entries/contractions.
- ccann_resolution: complete nested cell-set energy candidates for body-order
  promotion; includes both cell contribution and message-passing changes.
- align_factor_block: detached orthogonal Procrustes for equal-rank blocks.
  Never independently gate columns after arbitrary rotation. THC alignment
  uses explicit point permutations; TT/MPO virtual-bond alignment reuses
  gauge_connection. These are reuse diagnostics, not differentiable SVD
  truncation or permission to mix arbitrary gauges.

## Spatial adaptation and thermodynamics

MassHierarchy lifts a coarse potential onto the original full-dimensional
coordinate space. Unresolved coordinates and momenta are retained, with
a caller-specified stable residual potential. A smooth energy mixture
changes the spatial resolution of the evaluated potential without changing
the phase-space dimension. The optional harmonic compensation
-logdet(K)/(2 beta) cancels the Gaussian unresolved-coordinate entropy
for a specified positive-definite harmonic block. It is not a general
free-energy compensation and is temperature-dependent.

verlet_step integrates the fixed adaptive Hamiltonian with full momenta.
It is symplectic under smooth fixed models, and energy conservation is
numerical (timestep dependent). audit=True checks reference energy and
forces at both endpoint evaluations and rejects a step by raising; it
does not silently switch to a different Hamiltonian. switching_work
reports E_new(R)-E_old(R) for external model changes at fixed phase-space
point; such changes are not automatically NVE or canonical.

canonical_step implements symmetric Gaussian Metropolis proposals and
optional delayed acceptance with the cheap adaptive model. Correcting
the second stage using the difference between exact and cheap energy
increments restores detailed balance for a fixed target Hamiltonian.
This is a reference equilibrium sampler, not a thermostat or dynamical
trajectory. A fixed interpolated potential samples its own ensemble;
agreement with a physical target requires validation or exact acceptance
correction. General reversible changes in DOF count, adaptive QM/MM
partition free energies, and non-Markovian coarse dynamics remain open.

## Audit and limits

The controller can compare physical energy and full force errors against
a supplied independent reference. Failed audits stop the calculation;
they do not patch the forces, switch ranks abruptly, or train a new model
during integration. Gate scores and fixed charts are caller-defined, not
yet trained/calibrated automatically by the CCANN. Use independent
reference calculations and representative geometry coverage to design
them. Model updates should be treated as external work or an explicitly
corrected sampling move. No general claim of thermodynamic consistency for
all changing-dimensional representations is made.

Tests: python benchmarks/perc_cpu.py --isolated --tests --openmp --threads 2
The new suite checks finite differences across transitions, energy drift,
audit rejection, operator mixtures/gauge invariance, body order, rank
selection, lifted spatial energy, Gaussian canonical sampling, and native
single-SCF Cholesky switching forces. Report actual CI results separately.
