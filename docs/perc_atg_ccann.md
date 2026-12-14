# Arithmetic tensor geometry CCANN (ATG-CCANN)

Experimental extension of PERC; the existing PhysicalCCANN, QCCANN and
orbital Hamiltonians are unchanged. Inspired by the shared-index geometric
cost in Arithmetic tensor geometry (December 11, 2026), not a theorem that
continuous learned molecular messages admit bounded rank or linear scaling.

## Unified representation

- Hasse: MessagePlan compiles active vertex/cell incidence and cover edges;
  closure-only faces are auxiliary, with no direct physical load.
- Arithmetic: exact_operator_basis uses sparse rational elimination on
  declared structural operator words. compiled_linear_messages applies
  independent maps to grouped inputs, retaining gradients when maps share
  the declared dependencies. Normalized identical linear vertex-to-cell
  Hasse paths collapse to one incidence; multiplicity is (p-1)! in a full
  simplex closure. Nonlinear/weighted intermediate paths are NOT equivalent.
- Hyperspherical: invariant_stalk supplies radius and scalar even-K
  pair-projected angular features. These are incomplete scalar invariants,
  not full SO(d) irreducible representations.
- Representation: block-diagonal common latent frames per K; optional
  spectral_push_forward masks caller-provided intertwiners by allowed
  degree changes. No automatic physical intertwiner construction.
- Tensor networks: one shared multilinear CP product per active cell,
  with per-degree multiplicity gates; projection is computed once per site.
- Geometry: smooth RMS pair-distance times channel activity is a learned
  communication-cost surrogate, not the theorem's planar convex-hull cost.
  planar_index_cost gives the finite-alphabet planar diagnostic separately.
- Energetic sheaf: K-block common orthogonal frames give path-consistent
  transports; matrix-free positive graph stiffness couples latent states.
- Variational: conjugate gradient solves Kx=b with explicit residual audit;
  a differentiable implicit adjoint solves K y = cotangent. The stationary
  energy -b^T x/2 supports conservative first derivatives and force training
  via double backward on a fixed smooth chart.

A shared hyperedge product does not equal an arbitrary independent pairwise
message inventory. Closure-only faces may mediate active-cell interactions.
The rank and angular gates mask sources and coupling strengths; storage is
still allocated at the configured full chart size. Reported active channel
counts and path counts are logical diagnostics, not measured FLOPs or bytes.

## Usage

```python
from tope.quantum.perc import ATGPhysicalCCANN, MessagePlan, AdaptiveComplex
plan = MessagePlan.build(AdaptiveComplex.build(len(z), cells))
model = ATGPhysicalCCANN(width=32, rank=8, kmax=6)
out, force = model.energy_forces(z, positions.double(), masses, plan,
                                 create_graph=True)
loss = (out["energy"] - energy_reference)**2 + (force - force_reference).square().mean()
loss.backward()
```

Use optional modal_width and a differentiable modal_builder for scalar
electronic/modal inputs. Feature values must be invariant scalars;
vector/tensor modalities need appropriate intertwiners. No fitted weights
are provided. Fixed nonperiodic candidate chart; use complete physical
candidate coverage. Smooth compact gates ensure a cell interaction vanishes
outside its cutoff. Long-range interactions require an independent baseline.

## Joint electronic variational bridge

native_tensor_parameters converts the ATG stiffness into the existing
bounded dense-stalk native nonlinear tensor embedding convention, and
returns K,b,W,quartic,beta,extra_energy. Coupling templates are supplied by
the caller in the moving physical orbital frame and consistent units.
solve_atg_tensor_embedding reoptimizes both the native electronic state
and ATG stalks. Do not add the isolated ATG quadratic energy a second time.
The same parameter builder can be used in coupled_molecular_forces's
environment callback. That driver still has its existing small fixed-chart
exact-integral limits. This bridge is not a matrix-free electronic/stalk
joint solver at arbitrary scale.

## Validation

```bash
python -m pytest -o addopts='' -q tests/test_perc_atg_ccann.py
```

Tests cover exact arithmetic basis and gradient parity, path multiplicity,
invariance and frame consistency, first/second implicit derivatives, force
finite differences and force training, spectral caps, dense native stiffness
parity, separation and degree-masked transport. They are synthetic tests,
not evidence of trained molecular accuracy.

Next: compact device kernels for exact zero gates; symmetry-resolved
SO(3) and hyperspherical irreps; sparse joint electronic/latent solver;
physical response-driven rank calibration, independent observable audits
and carbonic anhydrase reaction-path benchmarks. Benchmark measured memory,
time, transmitted coefficients, and observable errors against existing
CCANN, with explicit cell-discovery costs and long-range controls.
