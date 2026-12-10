# Joint resolution training, uncertainty and broader native references

The first fragment-order controller was accurate but over-promoted. This
extension keeps its public API and adds a separate JointResolutionCCANN.

- Candidate-conditioned E/F log-error heads use independent tolerances.
  An OR of C2 gates promotes if either head requires refinement.
- Local signed log energy and log force-norm labels come from Möbius
  coefficients, not attention attribution. The optional local potential
  retains the chosen base terms, and differentiates the higher-cell gates.
  Exact coefficient evaluation depends on all relevant subset calculations;
  local gating does not make those dependencies free. Local predictions
  are not ensemble-calibrated bounds in this revision.
- The score's correlation auxiliary head learns normalized DMRG correlation
  energy and occupation nonidempotency, and feeds the candidate error
  head. No non-differentiated solver outputs are injected into forces.
- Group bootstrapping produces independent ensemble members. Calibration
  takes the group maximum of the positive residual over all candidates and
  E/F heads after mean plus standard deviation. The empirical maximum
  offers no universal guarantee. Optional split conformal uses the
  finite-sample order statistic and returns infinity (always reference)
  when there are too few groups. Exchangeability of complete groups is
  required even for that probabilistic guarantee.
- Joint fine tuning uses measured local E/F jets and differentiates the
  gate contribution to force. It includes a smooth activity-cost proxy.
  Actual inference costs count every active chart; the benchmark uses a
  declared operation/storage proxy rather than measured speedup. Refine
  calibration after training. Saturated gates can limit cost gradients.
- JointPolicy integrates fixed smooth charts, calibrated ensemble scores
  and explicit transition forces with the existing audited Verlet API.
  Freeze parameters, chart identities and energy references for production.

## Reference experiments

benchmarks/perc_joint_resolution.py creates eight H2 trimer geometry
families, separated 4/2/2 into training/calibration/test. Candidate
descriptors include fragment order, Cholesky rank, spatial level and
numeric precision. The native rank candidate is evaluated with pivots
fixed at the sampled geometry. This is a pointwise reference; a production
chart family must be fixed throughout each support region. The FP32
candidate uses an FP32 RHF solve and approximate analytic force from the
FP32 density/energy-weighted density with FP64 derivative kernels.
It is an error/cost calibration candidate, not a conservative FP32 PES.
Do not insert FP32 arithmetic rounding into JointPolicy as an exact
differentiable chart. Use numerical precision adaptively only with
higher-precision variational/residual checks, or as an explicitly
corrected equilibrium proposal.

A separate H2 correlated pilot uses native all-orbital DMRG and central
differences of independently reoptimized energies, plus 1-RDM natural
occupations. RHF and DMRG target fidelity datasets are separate. DMRG
sweep convergence and occupation checks are not general ground-state
proof; the H2 reference test also compares a known small-system FCI energy.

Extended reference generation includes 4-, 5-, 6-fragment H2 chains,
water trimer, Li+/F-/water and Li+(water)2. Fragment charges are explicit;
all native calculations require closed-shell even electron numbers.
Default extended outputs are ENERGY ONLY; --extended-forces requests
dense RHF force coefficients separately. No metal transition d-shell
claim: built-in STO-3G supports H-Ne, so Li+ is an initial metal-ion
coordination example. Correlated dispersion, counterpoise/ghost basis,
charged-fragment spin assignment, broad ion and transition metal basis
data, force-supervised transfer training, and correlated many-fragment
references remain important next tasks. Failed reference cases are
reported and excluded rather than fabricated.

Run:
    python benchmarks/perc_joint_resolution.py --isolated --openmp --threads 2 --output joint.json --checkpoint joint.pt

The separate GitHub Actions job publishes JSON and checkpoints. The
main native test suite covers separate E/F heads, local labels, conservative
joint-policy derivatives, insufficient conformal calibration, fragment
charges, H2 DMRG, precision audit and high-order energy contracts.
The benchmark is not a universal calibrated controller; report measured
held-out pass rates and cost, including adverse results.
