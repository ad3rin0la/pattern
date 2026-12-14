# PERC-EN molecular benchmark extension

Run on Intel Xeon Platinum 8370C CPU, single thread, Python 3.13, PyTorch 2.10.0+cpu, SciPy 1.17.0, NumPy 2.3.5. Timings are wall time in seconds, not asymptotic estimates. Each case includes setup and propagation separately; the 12 fs eight-mode and 40 fs local-shell cases each have two independent timing runs. These are finite oscillator-basis benchmarks, not new ab initio electronic structure calculations.

## Hamiltonians and physical scope

* `pyrazine.py`: the four-mode, two-state linear vibronic coupling (LVC) Hamiltonian, Quantics package article, Figure 6, printed page 28: https://discovery.ucl.ac.uk/id/eprint/10089048/1/paper_revised.pdf . Coordinates are dimensionless Q=(b+b†)/sqrt(2); all energies in eV, time in fs.
* `extended.py`: first eight modes of the published 24-mode linear model, Table 2 at https://jianliugroup-pku.github.io/GroupPage/tutorial-nadbms/tutorial-nadbms.html . Four primary modes plus four model bath modes; not the full 24-mode model, not the 1999 second-order ab initio parameterization. The two electronic states are precomputed effective states, not a correlated spin-orbital electronic MPS.
* `modal_shell.py`: same four-mode Hamiltonian in an exactly parity-restricted local CSR block. Dynamically enlarges the retained total occupation shell. This is a new hybrid local solver, not an all-TT solver.

All trajectories start in upper diabatic electronic state and oscillator ground states. The full reference exploits the conserved parity (electronic state + coupling-mode occupation modulo 2), including in the extended model. The references use scipy.sparse.linalg.expm_multiply, which generally solves to higher accuracy than the requested PERC tolerance. This comparison is not a claim of acceleration over every possible optimized sparse or MCTDH/TDVP integrator.

## Run

From extracted folder:

```sh
export PYTHONPATH="$PWD/validation_snapshot"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python pyrazine.py --m 12 --T 20 --output p12.json
python extended.py --dims 8,8,8,8,3,3,3,3 --T 8 --output e8.json
python extended.py --dims 8,8,8,8,3,3,3,3 --T 12 --cap 32 --output e8_12.json
python extended.py --dims 8,8,8,8,3,3,3,3 --T 12 --cap 32 --output e8_12_repeat.json
python basis_refine.py
python modal_shell.py --dims 20,20,20,20 --T 40 --outdt 4 --dt .5 --order 14 --output shell20.json
python modal_shell.py --dims 20,20,20,20 --T 40 --outdt 4 --dt .5 --order 14 --output shell20_repeat.json
```

The dependency snapshot is copied unchanged from the previously tested PERC-EN MPO package. No GitHub modifications made. A larger four-mode TT case (20 oscillator levels each, 20 fs, rank cap 48) exceeded the 50 s execution limit; in an eight-mode 10/3-level case the TT propagation finished in 6.25 s but the reference failed to complete within a combined 55 s limit. Neither is counted as a speedup. `full_taylor.json` is a negative diagnostic for fixed full-space 14th-order Taylor with 0.5 fs steps (unstable; not used as a reference). No claim of wall-clock superiority is made for the basis-refined 10/4-level case because no matching full reference was run.

## Error certification

The existing MPO solver retains the previous polynomial-defect + rounding + normalization certificate in the chosen finite basis. The local-shell solver instead uses exact sparse projected actions with an explicit outside-shell matrix B=(I-P)HP. For p(s)=sum s^j v_j on s in [0,1] and v_j=(-i h/(j hbar))(PHP-E)v_(j-1), bound the integrated residual by h/hbar sum ||B v_j||/(j+1) plus h/((k+1)hbar)|| (PHP-E)v_k ||, then add normalization change. Exact zero-padding on enrichment introduces no projection error. Step bounds accumulate by unitarity. The upper electronic-state population has spectral diameter one. Exact-arithmetic certificate applies to the finite basis, does not enclose roundoff or nuclear basis/model truncation. Comparisons to full reference are at saved output times; energy drift is monitored at every accepted step. The shell implementation enumerates the finite index set when rebuilding its basis; no asymptotic near-linear scaling claim is justified.

## Results

* Four-mode 12-level TT, 20 fs: accurate but slower than sparse (5.566 vs 0.624 s propagation).
* Eight-mode 8/3-level TT, 12 fs: two runs, propagation 5.787/5.272 s versus sparse 12.303/12.323 s. Final certificate 0.001719; maximum measured state error 0.000188; upper-state population error 4.91e-7. Max observed population change on refinement to 10/4 oscillator levels is 0.001670; this is an empirical diagnostic, not a rigorous basis error bound.
* Four-mode 20-level local shell, 40 fs: two end-to-end runs 7.398/5.928 s versus 13.540/12.868 s. Final certificate 0.001562; maximum measured state error 4.50e-5; population error 2.93e-7. Mean active dimension 75032 vs 160000 parity-sector amplitudes. The 16-to-20-level reference population change over 40 fs at 4 fs sampling is 0.0004775. No full basis-convergence proof.

These benchmarks extend the trajectory duration and physical relevance of PERC-EN's earlier synthetic tests. They do not validate full ab initio molecular Hamiltonians, the full 24-mode model, carbonic anhydrase, nanosecond trajectories, or production molecular dynamics.
