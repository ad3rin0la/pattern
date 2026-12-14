# PERC-EN compressed MPO acceleration

Additive patch: `tope/quantum/perc/electron_nuclear_mpo.py` imports the earlier
PERC-EN `electron_nuclear.py` and native PERC TensorTrain/MPS interfaces. A
self-contained snapshot of those dependencies is provided for reproducibility.
No repository writes were made. CPU complex128, PyTorch 2.10.0+cpu, NumPy
2.3.5, SciPy 1.17.0, Intel Xeon Platinum 8370C, one computational thread.

## Changes
- Compile the sum of native ProductTerm operators as a direct-sum MPO; QR/SVD
  round its flattened physical indices, retaining the discarded Frobenius norm.
- Apply the shifted MPO to the state, round once after all terms can cancel.
  Cache the identity branch for shifts and batched original-term energy contractions.
- Reuse rank headroom, enrich implicated bonds together; the existing polynomial
  propagation defect, endpoint rounding, normalization, accumulated error budget,
  energy gate, and observable certificates are unchanged. Actual ranks remain adaptive.

For original Hermitian H, compressed W, input x and rounded action y,
`|| (H-EI)x-y || <= ||H-W||_F ||x|| + rounding_tail`.
The first term is a bound from the compiler, not a sampled error estimate.
All bounds are exact-arithmetic statements for the finite basis model; floating
point roundoff, nuclear modal cutoff, embedding and electronic basis errors are not enclosed.
MPO compilation currently uses a dense *bond-space* direct sum, not an optimal
hierarchical compiler, and absolute Frobenius tolerances can retain roundoff-scale
singular directions as system size grows. Neither MPO nor state is guaranteed
small for strongly entangled systems. No full state/operator is assembled in
production propagation; full states are reconstructed only by reference tests.

## Run
From this directory, use these commands (set one BLAS/OpenMP thread):

```
export PYTHONPATH=validation_snapshot
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmark.py --cases small,tight --reps 3
python benchmark_optimized.py --cases small,sixfast,eight,ten --reps 3 --output optimized.json
python checks.py
python sector_benchmark.py --modes 6,8,9 --reps 3
python sector_benchmark.py --modes 6,8,9 --reps 3 --end .8 --output long_results.json
python strong_benchmark.py
```

`benchmark.py` uses the original energy contractions in its MPO-only ablation.
`benchmark_optimized.py` uses batched original-term energies and compares the
original rank controller with rank reuse. All times are measured wall-clock
medians of 3 runs. Small benchmark common initial-state preparation is excluded;
MPO compilation and sparse assembly are reported separately. Diagnostics are
included in propagation timing; independent reference error checks are excluded.
Sparse timing uses SciPy expm_multiply at the common output grid plus energy,
observables, norm and Schmidt diagnostics. The sector benchmark restricts the
sparse Hamiltonian to one spin-up and one spin-down electron, and includes any
out-of-sector TT leakage in measured full-space state error. Sparse setup is
measured once per case, whereas MPO setup is measured each repetition.

## Results
- `results.json`: original product-term vs initial MPO-only ablation.
- `optimized.json`: same-controller batched MPO and rank-reuse MPO, plus six,
  eight and ten nuclear modes. Ten-mode result has only a finite-basis analytical
  residual envelope, not an independent full-space reference.
- `tight_optimized.json`: higher-accuracy rank-reuse case.
- `checks.json`: 12 shifted MPO action checks at restrictive and generous caps,
  including nonzero MPO approximation errors. All pass.
- `sector_results.json`: sector-restricted reference at 0.2 fs, six/eight/nine modes.
- `long_results.json`: 0.8 fs repeated-step sector-restricted reference for completed cases.
- `strong_results.json`: eight-mode 0.8 fs test with increased coupling of modes
  beyond the first two, from 0.001/(j+1) to 0.08/sqrt(j+1) (same other parameters).

These are synthetic correlated Hubbard-vibronic controls. The original larger
fixture deliberately has weak extra modes. This is a demonstration of a
compression-friendly physical regime, not a demonstration of general molecular
scaling, native spin-adapted TDVP, GPU acceleration or enzyme simulation.
No peak RSS or production memory claim is made. The full-space state coefficient
count is distinct from total MPO and intermediate storage.
