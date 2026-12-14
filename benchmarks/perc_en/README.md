# PERC-EN: certified electron–nuclear dynamics

The integrated source modules are `tope/quantum/perc/electron_nuclear.py` and `electron_nuclear_mpo.py`. They use the existing native PERC MPS and TT implementations. The historical TT/MPO and molecular README files retain the original standalone-package instructions and limitations; use the following commands for the repository layout.

From the repository root, in an environment with Pattern, CPU PyTorch, NumPy and SciPy installed:

```sh
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmarks/perc_en/molecular/pyrazine.py --m 4 --T 1 --outdt .5 --output /tmp/perc_en_smoke.json
cd benchmarks/perc_en/molecular
python extended.py --dims 8,8,8,8,3,3,3,3 --T 12 --cap 32 --output e8_12_reproduction.json
python modal_shell.py --dims 20,20,20,20 --T 40 --outdt 4 --dt .5 --order 14 --output shell20_reproduction.json
python basis_refine.py
```

The last command writes basis_refine.json; copy the archived result first if needed. The joint Hubbard validation driver is in tests/validate.py relative to this directory; it writes results.json here. The archived raw results are tt_results.json, long_results.json, strong_results.json and molecular/{e8_12,shell20,basis_refine}.json. The historical timing runs and not all standalone synthetic drivers are included in this integration. See the standalone release packages for the rest.

The eight-mode published pyrazine reduced LVC calculation demonstrated ~2.23x propagation speedup at 12 fs; the four-mode adaptive occupation-shell calculation demonstrated ~1.98x end-to-end at 40 fs. These are distinct algorithms. The four-mode all-TT case was slower than sparse propagation. The certificates apply only to the finite Hamiltonian, excluding roundoff and physical basis/model errors. No full 24-mode, ab initio enzyme or carbonic anhydrase trajectory has been validated.

Before integration, the 1 fs four-mode smoke test in the hash-matched native dependency snapshot passed (state error 3.0814e-5, certificate 1.3488e-4). This is not a full repository CI result.
