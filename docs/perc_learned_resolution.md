# Learned adaptive resolution and differentiable spectral filtering

## Gauge and rank
For positive scale t, smooth_spectral_filter(A,t) computes
A (A† A + t² I)^(-1) A† A using a positive-definite solve (or the smaller
left Gram matrix). It is a smooth rational matrix function at singular
value degeneracies. It does not reduce exact rank, and forming the Gram
matrix may be expensive. Gauge rotations of fixed complete operator blocks
remain reuse diagnostics. Hard rank selection/SVD truncation stays outside
the derivative. Smooth chart blending determines active computational rank.

## Native reference labels
fragment_expansion enumerates frozen-geometry fragment subsets, pads
atomic force vectors to common coordinates and applies the subset Möbius
transform to both energies and forces. The sum through order k gives
the candidate potential, and the full subset gives the reference. This
requires 2^N-1 subset solves; max_fragments bounds enumeration. Fragment
charge/spin conventions must be consistent. The initial native RHF subset
adapter is neutral closed shell only.

The benchmark uses five families of neutral H2 trimers, five separations
per family, RHF/STO-3G, no ghost functions or geometry relaxation. Many-body
order here is molecular-fragment order, NOT atom count or electronic
operator order. RHF lacks correlated dispersion; BSSE, basis dependence
and limited chemistry prevent generalization claims. The benchmark saves
full energies/forces, three-body coefficients, geometry, method, tolerances
and checkpoint. The pairwise reference is the cumulative fragment MBE,
not an untrained PhysicalCCANN prediction.

## Trainable score
ResolutionCCANN uses rigid-motion-invariant atom/cell features and QCCANN
incidence messages. It predicts one nonnegative log1p error per promotion,
supervised against measured energy plus force norm ratios:
t_k=log(1+|E_k-E_ref|/tol_E+||F_k-F_ref||/tol_F).
There is a per-cell auxiliary readout, not individually calibrated by
global labels. Inputs are deterministic geometry and fixed cell sets;
history-dependent solver diagnostics are not fed into MD gates. Additional
gauge-invariant electronic features would need consistent differentiation.

score_loss penalizes underestimated scores more heavily. empirical_margin
adds the largest observed positive validation residual per head. It is
empirical, not a finite-sample probabilistic or worst-case guarantee.
Entire geometry families are kept separate, and the held-out test includes
actual transition forces, not just candidate error classification.
learned_transitions wraps the score into the existing C2 geometry gates.
Freeze the weights and candidate definitions before production. An
optional adaptive_loss trains against the blended E/F label jets including
grad(w) and a smooth cost proxy; recalibrate after fine-tuning. The benchmark
uses supervised training only, with no post-test threshold tuning.

Run:
    python benchmarks/perc_resolution.py --isolated --openmp --threads 2 --output calibration.json --checkpoint score.pt

The benchmark reports pass counts, score coverage, active candidate counts
and AO^4 cost proxy (not a measured speedup); even failed generalization
is reported. No guarantee that the controller saves work or meets a
physical tolerance on arbitrary molecules. Use independent reference
audits in production. Extend to rank/precision/spatial candidates by
supplying consistent candidate E/F labels and cost descriptors; the initial
calibration only concerns 2-to-3 fragment order. Correlated and experimental
benchmarks, local cell labels, and automatic candidate generation remain
open.
