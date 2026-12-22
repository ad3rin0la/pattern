# Transferable atomic fields for PERC-MLIP

This opt-in prototype tests whether a common atomic representation improves
small-cluster interpolation. It ships without fitted parameters. Use finite
neutral systems, integer atomic numbers, angstrom coordinates and eV labels.

~~~python
from tope.quantum.perc.tgpt import TGPT
from tope.quantum.perc.mlip import PERCCCANN, PERCMLIP, PERCEN

model = TGPT({1: -12.696}).double()  # illustrative H offset
potential = PERCCCANN(width=4, global_field=model).double()
teacher = PERCEN()
# For a supported closed-shell geometry z, x
sample = next(teacher.labels([(z, x)]))
potential.loss(sample).backward()  # optimize model.parameters() for scalar training
engine = PERCMLIP(potential)
# Only after fitting and independent validation
# energy, force = engine.evaluate(z, x)
~~~

Save constructor options alongside state_dict. Keep the reference zero
consistent across model and teacher. Use PERCMLIP(model, reference=teacher,
score=score) for an externally calibrated differentiable invariant switch.
The switch includes the energy-difference times weight-gradient term.
No automatic reliability score is supplied.

## Architecture audit against 942f1cb

| Existing path | TGPT contribution | Outstanding work |
|---|---|---|
| many_body.py uses H/He cluster keys and explicit subsets up to four sites | Indexed element library, shared state and smooth distinct-neighbor moments for arbitrary N | Test chemical transfer and explicit orbital-resolved cells |
| gyrosimplex.py provides Lorentz lifting and projection | Reuse both via gyro_sum and project | Establish physically calibrated electronic vertices and frame transport |
| mlip.py provides global_field routing, EN labels, force loss and Verlet | Compatible scalar predict and loss, no default behavior change | The global route bypasses local experts. Frozen local chart calls are unsupported |
| spin_teacher.py provides fixed-projection labels | Optional symmetric two-state matrices per supplied sector | Fit diabatic matrix elements in a consistent gauge. No spin symmetry enforcement or SOC |
| continued_mlip.py provides continuation machinery | Stateless scalar surface | Validate memory transport and adaptive retrieval before DNC use |
| Global response and DIFF | Dense neutral solve, field descriptors, PyTorch derivatives | Sparse solvers, mutual induced dipoles, periodic fields, response caching |

## Construction and guarantees

Write C for the compact quintic gate and s for an element sigmoid.
For distinct sites define w_ij = C(r_ij) exp(-r_ij) s_i s_j and
d_i = sum_j w_ij. Bond weights b_ij = w_ij/(1+d_i+d_j-2w_ij)
decrease under extra competing weight at fixed w_ij. At each site,
mix its vertex with neighbor vertices using weights 1 and b_ij.
The three latent coordinates are half-tanh outputs, with norm at most
sqrt(3)/2. Projecting the positive Lorentz sum gives a convex combination
with normalized gamma-weighted coefficients, hence stays inside the ball.
These coordinates have no identified spin or density interpretation.

For p_k = sum_j b_ij^k, the pair and triple neighbor sums are
(p_1²-p_2)/2 and (p_1³-3p_1 p_2+2p_3)/6 by expansion. Including the center
gives three- and four-site stars without enumerating subsets. Their weights
already depend on the environment, so this is not a strict body-order truncation.
The squared norm of sum_j b_ij unit(x_j-x_i) contains angular cross terms.
Only scalar and vector channels are present.

Let B have one column sqrt(w_ij)(e_i-e_j) per unordered edge, L = BBᵀ,
and chi the learned coordination-dependent electronegativity. Minimize

    J(u) = ||u||²/2 + ||Bu||²/2 + chiᵀBu.

The Hessian I+BᵀB is positive definite. Stationarity yields u = -Bᵀ(q+chi)
with q = Bu, so (I+L)q = -L chi. The minimum is chiᵀq/2.
Each connected component has zero net charge because its indicator annihilates
L. The inverse has spectral norm at most one. This solves the auxiliary
functional only. The readout also depends on q, so full differentiation
through the solve is essential. The softened charge and field terms and
two sinc shells are descriptors with learned coefficients. They imply no
exact electrostatic asymptotics or self-consistent polarization.

All distance operations commute with relabeling. Vector fields transform
under O(3), and contractions and sums give an invariant scalar. Thus its
negative gradient is equivariant, with zero net force and torque in exact
arithmetic. Away from collisions the gate is C² at cutoff and the solve
remains nonsingular. At infinite fragment separation cross gates vanish,
the solve splits and cross kernels decay. The scalar energy therefore adds
for fixed finite fragments. This argument does not extend to independently
sorted eigenvalues of the two-state blocks or to time-dependent weights.

Dense storage costs O(N²) for fixed channel count and the direct solve costs
O(N³). No uniform compression or near-linear complexity follows.

## Hydrogen experiment

Run python -m benchmarks.perc_tgpt with project dependencies installed.
Locally torch_geometric was unavailable, so the repository tests/conftest.py
import shim was loaded first. The benchmark calls no scatter routines.
The native closed-shell RHF teacher provided 13 geometries per size,
nine training and four held out at each size (indices 1, 4, 7, 10).
All fits share a fixed illustrative H offset of -12.696 eV, seed 17 and
ridge penalty 1e-9. Fit only the linear readout to per-atom energy and
component-mean squared force residuals. Library embeddings stay frozen.
No hyperparameters were fit on the test cases.

| Readout | H₂ eV/atom MAE | H₂ eV/Å MAE | H₄ eV/atom MAE | H₄ eV/Å MAE |
|---|---:|---:|---:|---:|
| Radial 10 | 1.4907 | 0.2797 | 0.4425 | 1.5764 |
| Radial 20 | 1.6408 | 0.3872 | 0.6152 | 1.8284 |
| TGPT 20 | 0.1500 | 0.2272 | 0.1626 | 0.6098 |

Median energy plus force time in ms, arm64 CPU, PyTorch 2.10, one thread,
double precision, three warmups and ten timed evaluations on linear chains.

| Readout | 4 | 16 | 64 | 128 |
|---|---:|---:|---:|---:|
| Radial 10 | 0.596 | 0.792 | 2.025 | 5.214 |
| Radial 20 | 0.653 | 0.576 | 2.178 | 10.924 |
| TGPT 20 | 3.440 | 4.271 | 8.013 | 18.601 |

See benchmarks/perc_tgpt_results.jsonl. Equal fitted width is not equal
accuracy. At illustrative joint limits of 0.2 eV/atom and 0.7 eV/Å on both
sizes only TGPT qualifies, so no matched-accuracy speedup can be reported.
Larger chains have timing data only. The tiny split cannot isolate which
features helped or establish transfer to unseen molecules.

Next compare a calibrated equivariant control and a feature ablation across
multiple seeds on held-out H₃ spin sectors and H₄ dissociation paths. For
carbonic anhydrase, require separate Zn coordination and protonation holdouts,
consistent embedded reference energies, forces and barrier errors, followed
by energy-drift tests. No enzyme, transition metal or MD accuracy is established.
