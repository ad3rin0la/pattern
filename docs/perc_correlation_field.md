# Physically constrained electronic tensor-field computer

This extends the Stokes framework into an actual variational electronic
calculation and electronic time propagation. The native public entry points
are `PERCSolver.solve_electronic_field`, `solve_molecular_field`, and
`evolve_electronic_field`. The CPU reference kernel is in
`tope.quantum.perc.correlation_field`. The orbital path is the computational
complex; orbital order is supplied by the caller, not optimized yet.

## Representation and protected information

A spatial orbital has four local Fock states (empty, up, down, double).
Charge labels on the MPS virtual bonds enforce
q_right = q_left + q_physical. The final boundary charge fixes N_up,N_down
(and total N and S_z). Only allowed local coefficients participate in the
matrix-free two-site eigenproblem; split independently by charge and retain
the largest Schmidt values across blocks. The MPO has its own operator charge
flow q_right - q_left = q_out - q_in. With zero outer charges it maps each
particle/spin sector into itself. Fermionic strings are represented with
Jordan-Wigner parity, so the tensor describes an antisymmetric Fock state.
The initial product or model-proposed MPS is audited, canonicalized and
optimized. This preserves N, S_z and normalization, not necessarily S^2.

Selected 1-/2-body RDM entries are contractions of the same physical state.
They inherit N-representability, Hermiticity and Pauli bounds from that
state; no independent approximate RDMs are patched together. Full 1-RDM
output is optional and its O(N^2) output and contraction work are not
included in linear-size solver bounds. Use selected expectations rather
than constructing a full 2-RDM. CCANN may propose a ChargeMPS through
initial_state; the solver, not the predictor, enforces constraints. No
trained CCANN predictor or DNC controller is supplied. CorrelationMemory
provides an in-process cache of a state and its historical audit indexed by
an explicit orbital frame, size and conserved sector. Every retrieved state
is re-solved and validated on the current operator. It is a DNC-facing
interface, not a trained DNC.

## Variational solve and rank controller

Let H be the target Hermitian operator and Hhat be its charge-preserving
MPO approximation. Charge-resolved TT rounding performs a left QR sweep and
a right SVD sweep within matching charge subspaces. In exact arithmetic its
discarded Frobenius norm gives a spectral norm bound delta on H-Hhat.
Explicit Hermitian averaging cannot increase this bound for a Hermitian
target; it may double bond ranks. Streaming integral construction adds
batch errors by triangle inequality. A direct user-supplied ChargeMPO
requires a Hermitian input; the provided factories construct Hermitian
operators. Floating point rounding errors are not interval-certified.

The state optimization applies the local effective Hamiltonian via
four consecutive contractions, without building an electronic configuration
vector. Cached left/right environments are updated once per site per sweep.
Only for local dimensions <=2 or a failed ARPACK solve in a local sector
<=64 do we explicitly diagonalize a tiny local matrix. The solver records
maximum accessible local dimension, discarded Schmidt weight, retained
rank, energy and residual. Rank increases only if the assigned budget
has not met the accuracy criterion. In joint mode, operator rank candidates
are rejected if delta exceeds the operator error budget, and the selected
operator is audited before acceptance. If no smaller rounded operator
qualifies, retain the original MPO. No cap is presented as convergence.

A full represented residual is computed as a tensor network:
r_hat = ||Hhat psi - Ehat psi||, Ehat = <psi|Hhat|psi>.
Use exact MPO-MPS multiplication and direct-sum subtraction, then a
canonical QR norm, avoiding catastrophic variance subtraction near an
eigenstate. No dense determinant vector is created. For a normalized
state, the target residual is bounded by

    ||(H-Ehat)psi|| <= r_hat + delta.

This bounds distance to the spectrum (some eigenvalue). It does NOT prove
the state is the ground state. If independent sector lower bound L <= E0
is available, the variational ground energy error is at most
Ehat + delta - L. The independent lower bound may be analytic or supplied
by a separate certified reference. If it is inconsistent with the computed
upper bound, reject. A stationary excited state can fail this ground test;
restart from the original seed when increasing rank rather than blindly
reusing the excited eigenstate. Global minimization without a useful lower
bound remains unresolved. Numerical benchmarks use independent direct
diagonalization in small sectors only, and an analytic lower bound for
separated dimers. Ground-state fidelity requires a separate gap bound.

## Genuine spacetime current field

For conserved spin charge n_i:

    rho_dot[i] = i <[H,n_i]> = 2 Im <n_i H>.
    J_cut = -sum_{i<=cut} rho_dot[i].

The cut current is the commutator with the charge left of the cut, not a
learned flux. Named boundaries are closed; the final balance exposes a
global conservation discrepancy. The current is that of the represented
MPO; approximating the Hamiltonian changes the physical dynamics.

For nearest-neighbor Hubbard H, a symmetric forward/backward bond-gate
splitting propagates the MPS. At each gate, the exact local unitary conserves
both charges. Record left-site population loss BEFORE Schmidt truncation as
the integrated physical flux crossing that bond. After truncation, reject
a time step if the true population change plus recorded outgoing flux
exceeds a tolerance, or if summed discarded Schmidt weight is excessive.
Do not reconstruct a compensating flux after truncation. Adaptive rank retry
continues until the time cell passes or the maximum rank blocks it.

For accepted time vertices, use SpaceTimeComplex(n+1,T+1). The spatial
1-cochain is negative cell population; temporal 1-cochain is integrated cut
flux. D1 applied to this cochain gives the discrete continuity defect.
Its oriented interior cancellation is the Stokes structure proved in
docs/perc_stokes.md. This is a genuine time-integrated flux ledger for
the gate dynamics. Second-order Strang time-discretization error is
separate; refine dt for dynamics accuracy. Finite-dt energy conservation
is not guaranteed by general splitting. No nuclear dynamics or analytic
molecular forces are implemented here.

## Complexity theorem (conditional on measured channel sizes)

Let n be spatial orbital count, d=4, chi=max state Schmidt rank, w=max MPO
rank; let k be the local iterative eigensolver matvec count per update and
s the number of sweeps across rank stages.

- State storage O(n d chi^2), operator storage O(n d^2 w^2).
- Cached left/right environments O(n w chi^2).
- The explicit local matrix-free contraction costs at most
  O(w d^2 chi^3 + w^2 d^3 chi^2) for bounded d, plus a charge-sector SVD
  bounded by O(d^3 chi^3).
- Total sweep work is O(s n [k(w d^2 chi^3 + w^2 d^3 chi^2)
  + d^3 chi^3]), up to environment construction of the same bounded-rank
  polynomial order.
- Exact residual certificate uses temporary MPS bonds <=(w+1)chi,
  O(n d [(w+1)chi]^2) memory and O(n d [(w+1)chi]^3) QR work.
  Explicit memory caps prevent uncontrolled temporary allocations.
- At bounded rank, local nearest-neighbor gates have bounded dimension;
  sequential sweeps are O(n) per time step. Their disjoint-gate parallel
  implementation, GPU scheduling, and spacetime multigrid for real quantum
  dynamics are not demonstrated here.

None of these execution costs depends on the sector dimension
binomial(n,N_up)*binomial(n,N_down). If chi and w grow only polylogarithmically
with inverse accuracy and solver iteration counts are uniformly controlled,
then work and memory are linear in n times polylogarithms in inverse accuracy.
This is not a universal theorem that molecular correlation ranks are bounded.
Physical correlations can grow across cuts, and a large basis of long-range
integral terms may have a large MPO rank. Constructing a dense ERI input
or streaming all four-index terms has its own cost. The streaming adapter
bounds intermediate bond storage and accounts for rounding error; it does
not remove O(n^4) integral enumeration. Pattern's integral-direct
complementary operators remain the next production integration target.

## Public API examples

```python
from tope.quantum.perc import PERCSolver, ChargeMPO, CorrelationMemory
solver=PERCSolver()
h=ChargeMPO.hubbard(8,hopping=[1,0,1,0,1,0,1],interaction=4)
memory=CorrelationMemory()
out,operator_trials=solver.solve_electronic_field(
    h,[1,2]*4,max_rank=8,sweeps=2,
    memory=memory,frame="localized-orbitals-v1",
    ground_lower_bound=4*(4-(32)**.5)/2)
print(out.certificate)
trajectory=solver.evolve_electronic_field(out.state,.05,4,max_rank=32)
print(trajectory["stokes_residual"])

# Small real molecule, positions in bohr, correlated energy in Hartree.
# No forces or global ground-state guarantee without a supplied lower bound.
out, trials=solver.solve_molecular_field([1,1],[[0,0,0],[1.4,0,0]],
                                        max_rank=4,sweeps=2)
```

## Benchmarks and tests

`tests/test_perc_correlation_field.py` is both a pytest-collectable file
and standard-library runner. For local CPU work the existing Stokes module
was on PYTHONPATH. All 11 cases pass. Includes real H2 STO-3G integrals
computed independently using contracted 1s Gaussians (same H basis data
as Pattern), independent small sector oracle, complex hopping, rank
growth, stationary-excited-state ground rejection, shared memory frame
validation, operator rounding, streaming integral construction, RDM
checks, spacetime conservation and a two-site unitary/Strang refinement test.
No torch was installed locally, so native molecular method and full
PERCSolver import have not been exercised; those need the installed
Pattern environment.

`benchmarks/benchmark_perc_correlation_field.py` reproduces
`benchmarks/perc_correlation_field_results.json`:
- Separated half-filled Hubbard dimers U=4, t=1, with analytic energy
  n/4*(4-sqrt(32)); the shifted local dimer operator H_i-(U/2)N_i has its
  minimum in the two-electron sector, so at global half filling the
  sum is a rigorous lower bound. 2 through 64 spatial sites; rank 4,
  compact MPO rank 6, largest sector about 3.36e36, maximum residual
  4.03e-14. CPU timings are illustrative, not GPU or asymptotic wall time.
- Fully connected chains (4,6 sites) require state ranks 16,64 at
  the stringent absolute 1e-8 accuracy; these are not uniform-rank
  evidence. Small-sector diagonalization is only the test oracle.
- H2 at 1.4 bohr: -1.137275943617065 Ha, rank 4, adaptive operator rank
  35 -> 32 after rejection of insufficient ranks.
- 5 real-time Hubbard steps, dt=.05, four rejected under-ranked trials,
  accepted spacetime Stokes residual 4.26e-12. No fabricated compensatory
  flux during truncation.

These are genuine solver tests but are not evidence for bounded ranks in
metal clusters, nitrogenase, broadly entangled quantum dynamics, or large
ab initio molecular systems.
