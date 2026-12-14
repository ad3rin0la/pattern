# Hybrid hyperspherical–tensor-network PERC

Mathematical source: Fano, Green, Bohn and Heim, *Geometry and symmetries of
multi-particle systems*, J. Phys. B 32 (1999) R1–R37,
DOI 10.1088/0953-4075/32/1/001 (bibliographic reference; see the paper).
The hybrid integration is a new experimental implementation, not a result
demonstrated by that review.

## Layers and conventions

- The active/closure interaction complex remains the source of physical
  support. No auxiliary face silently activates an electronic interaction.
- Jacobi coordinates use x = xi/sqrt(total mass). The hyperradius is
  sqrt(sum_i m_i |r_i-Rcm|^2 / total mass). Distances follow the caller's units.
- Recursive angular basis on the unit sphere uses real harmonics normalized
  with respect to probability measure. The degree is K=Ka+Kb+2n.
  Cartesian one-dimensional leaves carry degree 0 or 1; binary internal
  nodes carry normalized homogeneous Jacobi polynomial coupling.
- Recoupling is an orthogonal change of coordinates in a *complete fixed K
  sector*, evaluated by bounded polynomial interpolation, independent
  validation and an orthogonality audit. It is not an orbital SU(2) gauge
  transformation or an exact symbolic Raynal–Revai implementation.
- Scalar spectral geometry uses R, a constant and averaged pair-projected
  even-degree zonal harmonics. This incomplete invariant descriptor can
  have cancellations (especially K=2) and cannot resolve arbitrary shapes.
- Existing EnergeticSheafModel constructs cover maps U_c U_f^T with shared
  latent rank and positive metrics. Composed maps along different paths
  agree within numerical precision; these maps are learned common-frame
  maps, not exact partial traces of hyperspherical electronic states.
- The existing native SU(2) tensor solver retains its orbital Hamiltonian,
  antisymmetric Fock-space algebra, fixed chart and stationarity audits.
  Physical coupling templates must be provided in a common orbital frame.

## Usage

```python
from tope.quantum.perc.hyperspherical import (
    jacobi_coordinates, jacobi_rotation, balanced, recouple, spectral_features
)
from tope.quantum.perc.hyperspherical_embedding import (
    solve_hybrid, force_environment, SpectralResolution
)

features = spectral_features(positions, masses, representation.complex.closure, 4)
# Feature width = 2 + floor(Kmax/2).
# The default coupling descriptors append max_stalk one-hot channels.
# Construct EnergeticSheafModel and TransferableSheafCoupling with
# corresponding input widths; fit parameters on physical reference data.
result = solve_hybrid(source, positions, masses, representation, stalk_dims,
                      sheaf_model, coupling_model, templates, sources,
                      kmax=4, latent_rank=1, target=(N, two_S, two_M))
```

The force_environment factory provides the environment callback accepted
by coupled_molecular_forces. The native force driver currently supports a
bounded isolated real fixed-chart model, exact packed ERIs and caller-
provided differentiable environment. It is not full protein QM/MM.
Do not change caps/topology within a conservative trajectory; use smooth
fixed-chart feature gates with derivatives or explicitly audited charts.

## Reference extensions and unresolved work

| Challenge | Present implementation | Still required |
|---|---|---|
| Basis growth | Lazy labels, selected recursive evaluation, bounded SVD split | Matrix-free hierarchical angular operator contractions and adaptive residual bounds |
| Fermionic statistics | Existing SU(2) orbital solver; small explicit space-spin projector | Antisymmetric real-space many-electron basis at scale |
| Cusps | Real-space Jastrow log factor | Physical cusp-enriched matrix elements, integration and force tests |
| K mixing | General angular Galerkin matrix | Molecular angular quadrature and integral convergence |
| Tree changes | Audited complete-sector recoupling, SVD discarded norm | Scalable analytic recoupling and correlated state transfer with error audit |
| Degeneracies | Polar block alignment, complement gap rejection | Multistate variational solver with state-averaged orbital response |
| Adaptivity | Independent cell spectral caps, audited candidate selection, smooth feature gates and energy-chart blending | Reference-calibrated cost/error bounds and full moving-chart response |
| Fragmentation | Smooth short-range connected correction with exact vanishing of cross-fragment increments | Electronic cluster separability and long-range multipoles, separated-fragment benchmarks |
| Dynamics | Bounded radial coupled-channel Hamiltonian and polar link | Converged nonadiabatic radial/time propagation, scattering boundary conditions, quantum-classical dynamics |

The complement projection and Feshbach helpers operate on user-provided
common-metric blocks; they do not generate molecular orbital/real-space
integrals. No determinant-space expansion is introduced into the native
correlated solver. Radial Hamiltonian is a dense Dirichlet reference.

## Tests and next benchmark

```bash
python -m pytest -o addopts='' -q tests/test_perc_hyperspherical.py
```

The test suite also checks independent angular candidate selection and transition forces from smooth energy blending. The test suite checks coordinate invariance, harmonic counting, harmonicity,
recoupling, Lie commutators/Casimir, sheaf compatibility, geometric force
derivatives, compression, complement algebra and a synthetic radial model.
These are mathematical/synthetic tests, not a carbonic anhydrase calculation.
Next: evaluate geometry features on the ten published carbonic anhydrase
frames, reproduce the embedded CAS(6e,6o) integrals, test physical coupling
templates and compare correlated energies/forces at fixed angular caps.


## Matrix-free extensions

The hyperspherical_tensor module implements degree-blocked AngularTree
evaluation and exact recursive overlap, selected analytical recoupling by
sphere moments, sum-of-products AngularMPO action and expectations, TT
canonicalization/rounding and residual estimates. AngularTree and TT
coefficient charts are distinct: no automatic conversion or physical
Coulomb operator construction is implied. Polynomial recoupling uses
explicit term budgets and can still grow combinatorially. TT rounding
reports discarded norm and is an offline rank decision.

The hyperspherical_dynamics module provides matrix-free hybrid block
actions, audited low-root eigensolves, Jastrow weak-form matrices,
common-overlap complementary projection, hybrid quadrature Ritz and
stationary generalized-eigenvalue derivatives. Physical antisymmetric
trial amplitudes, gradients, quadrature, and all coupling elements must
be supplied. This does not yet optimize multiple native SU(2) tree states
or shared orbitals simultaneously. Fixed-size moving-chart derivatives
include supplied overlap derivatives, not arbitrary rank switches.

CovariantRadial applies the radial stencil without global matrix assembly
and propagates via residual- and norm-audited Crank-Nicolson steps. Raw
neighboring channel overlaps account for the projected kinetic operator
on the grid. Boundary, time-step and channel convergence are required.
It is not a full quantum-classical molecular dynamics driver.

Additional tests:
```bash
python -m pytest -o addopts='' -q tests/test_perc_hyperspherical_tensor.py
```
No molecular performance or accuracy claim is made from these synthetic
controls. Next priorities: actual angular Coulomb factors, degree-conserving
tree-to-TT maps, compressed multistate variational sweeps, molecular trial
amplitude evaluation, physical quadrature and moving-basis force validation.
