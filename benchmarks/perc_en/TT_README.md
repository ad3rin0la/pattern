# PERC-EN joint electronic–nuclear tensor trains

## Scope
This is an additive source patch for Pattern, not a full checkout or an upstream commit. Copy `tope/quantum/perc/electron_nuclear.py` into the matching package directory. `tests/validate.py` is a standalone benchmark driver. `validation_snapshot/` is an isolated import tree used to test against the exact native PERC sources retrieved from `ad3rin0la/pattern`, default branch `claude/pattern`:

- `mps_solver.py`: Git blob `e2dee0dcfa5b4e0a16c66ad08b09195a09e3d134`
- `compression/tensor_train.py`: Git blob `a057369413539e6fddf29f136bf7c9cc8078da5b`

Both were verified locally using `git hash-object`. The snapshot contains a copy of the new module as well. Do **not** overwrite other native Pattern files with the snapshot. The full Pattern package and CI were not run (no local clone; direct Git network access failed). No repository changes were pushed.

## Run
Python 3.10+, CPU PyTorch, NumPy, SciPy. From this directory:

```sh
PYTHONPATH=validation_snapshot OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python tests/validate.py
```

The optional `--stress` additionally attempts a six-mode problem and can be very expensive. The original combined execution exceeded 200 seconds during this problem; no completed stress result exists. Default tests reconstruct and overwrite `results.json` with new timings/results. The shipped results record the original completed tests and incomplete stress attempt.

## Interface
- `Hamiltonian(terms, n_electronic)`: static Hermitian product-term Hamiltonian, electronic spin orbitals first, then nuclear modal sites. Supports explicit adjoint pairs. All calculations use CPU complex128. Native Jordan–Wigner strings permit fermionic hopping and arbitrary products; caller supplies correct integrals, active space, particle/spin sector, energy units, and nuclear mode model.
- `oscillator(n, quantum, mass)`: finite harmonic-oscillator modal basis, not a coordinate grid. `quantum` is hbar omega in eV; mass in proton masses; coordinate operator in angstroms.
- `join(electronic, nuclear_vectors)`: join native electronic MPS and modal nuclear product initial state. For a general correlated initial state pass an existing joint native `TensorTrain` to `run`.
- `Observable(name, terms, tolerance, diameter=None)`: independent tolerances. If a diameter is supplied, it **must** be an independently valid spectral width. Otherwise a safe product-term bound is used.
- `AdaptiveEN(H, observables, Controls(...)).run(initial, t_end, dt)`: returns final TT and accepted-step history. Rank caps and truncation scores are tracked per bond. The electron–nuclear interface is distinct from intra-electronic and intra-nuclear bonds. Failure to satisfy the error budget triggers rank growth or timestep reduction; eventually raises rather than silently accepting an uncertified step.
- `ground_state(H, occupations, ...)`: native joint two-site MPS sweeps with uniform trial bond caps, local effective Hamiltonian size limit and full local discrete residual bound. Ground-state certification additionally requires an independently valid lower bound on the next eigenvalue; without it only a residual is reported. This is not a spin-adapted SU(2) production solver.

## Residual certificate
Let `x` be the normalized state at a step's start, `h` the timestep, `E=<x,Hx>`, `K=H-EI`, and `s=t/h`. Define `p(s)=sum(j=0..k) s^j v_j`, `v_0=x`. For each j, the termwise TT action yields `a_j` and an exact-arithmetic norm bound `e_j >= ||K v_(j-1)-a_j||`. Set `v_j=-i h a_j/(hbar j)`. The scaled-time ODE defect of this polynomial is bounded after integration on [0,1] by

```
D = sum(j=1..k) h e_j/(hbar j)
    + h/(hbar (k+1)) (||a_(k+1)||+e_(k+1)).
```

This follows by integrating the coefficient defects, each weighted by `s^(j-1)`, and the last uncancelled term weighted by `s^k`. Hermitian finite H gives unitary exact propagation, so Duhamel yields a state-norm bound. The compressed endpoint sum is charged every rounding error by the triangle inequality. Normalization costs `abs(||p_compressed||-1)`; restoring the shift phase does not change the norm. Thus the step bound is the sum of recurrence defect, terminal defect, endpoint rounding and normalization. The global-in-time bound is the sum over accepted steps in this local finite problem.

For each term, acting on the TT is exact (apart from roundoff); additions are block sums followed by orthogonal QR/SVD rounding. The square root of the sum of squared discarded singular values bounds one rounding operation. The sum of such errors bounds the entire action. Bond scores are used only to select enrichment, never as a substitute for the actual bound.

For two normalized pure states their trace distance is no larger than their vector norm difference. An observable with spectral diameter w therefore has expectation error <= w times the accumulated state bound. The electron/nuclear reduced density matrices have trace distance no larger than the joint trace distance. The difference of the Schmidt tail at a fixed rank is bounded by that trace distance (Ky Fan variational principle). Energy drift is separately checked for the static Hamiltonian. The resulting controller uses the most restrictive state-budget conversion, not yet adjoint-specific adaptation.

For the ground state, if E is below an independently valid lower bound L1 on the first excited-state energy, `res/(L1-E)` bounds trace distance and `res^2/(L1-E)` bounds the variational energy error in exact arithmetic. The reported residual is the norm of a rounded TT action plus its action truncation bound. The test uses a reference-assisted gap (not a rigorous numerical lower bound in interval arithmetic).

## Completed validation
Synthetic interacting two-site Hubbard model (hopping 0.35 eV, onsite repulsion 1.2 eV, number-sector penalty), native DMRG initial electronic state, two coupled oscillator nuclear modes. No molecular ab initio claim. Direct SciPy sparse propagation and eigensolves serve as bounded independent references only.

- Per-bond complex TT rounding: measured error and bound both 0.5827412330593865; deliberately severe truncation.
- Compressed action: actual error 0.34527672454, certified bound 0.76323900981 (deliberately low cap).
- 480-component two-mode dynamics, 0.8 fs: standard max state error 2.9224e-4, final bound 6.61475e-4; 122 final TT coefficients; tighter max error 9.6441e-5, final bound 1.60327e-4. All sampled observables/Schmidt errors below their bounds.
- Joint ground state (256-dimensional reference): cap 2 rejected; cap 4 accepted, actual residual 3.367e-15 eV, residual estimate 1.389e-14 eV. Measured energy difference 1.61e-15 eV is floating-point scale; the formal exact-arithmetic Temple bound is smaller and should not be interpreted as a floating-point enclosure.
- 65,536-component six-mode stress attempt incomplete. No inferred scaling exponent or speedup.

## Known limitations and next work
1. Finite harmonic modal and electronic basis errors, embedding error, truncation of physical couplings, roundoff, and Hamiltonian construction errors are not enclosed. Nuclear modal dimensions do not adapt yet; only TT ranks and timestep adapt. Nonlinear/nonseparable potentials require product-term decompositions and independently bounded operator error. No nuclear continuum convergence study or molecular benchmark has been done.
2. Termwise sums are intentionally simple. Large cancellation between product terms causes conservative intermediate rounding errors; repeated rank trials and uncached contractions cause substantial overhead. In the 480-component test, the compressed method is far slower than full sparse propagation. Integrate native compressed MPO/environment caches and residual-directed warm-started caps before performance claims.
3. No exact spin/particle-number symmetry enforcement in the TT rounding; the example uses number-sector penalties. No spin-adapted SU(2) integration, moving electronic basis, geometry-dependent gauge connection, nonadiabatic molecular data, conservative forces, or interacting-cluster embedding yet.
4. The proof is for an isolated finite static local Hamiltonian, not an extensive global wavefunction norm. Interacting clusters require local Hamiltonian error terms and propagation/influence bounds.
5. No exact floating-point enclosure; estimates and measured values at machine precision require roundoff allowances. Numerical tests use explicit slack. Reference-assisted ground-state certification is conditional on the supplied gap.
