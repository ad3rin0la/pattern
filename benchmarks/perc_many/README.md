# Many-body MLIP benchmark

Use double precision in angstrom and eV. From the repository root

```python
from tope.quantum.perc.mlip import PERCMLIP
engine = PERCMLIP.from_many_body("benchmarks/perc_many/many.json", ms=1)
# neutral H3 with N_alpha - N_beta = 1
energy, forces = engine.evaluate(z, positions)
```

The new path supersedes the independent HydrogenCCANN benchmark for these experiments. Keep the old checkpoint for regression only. Gaussian radial readouts are fitted separately by composition and spin projection on shared edge, atom and higher-cell messages. Bond order and the spectral prior are fixed functions. The electronic term is an energy residual. This model has no guarantee of size consistency. Enumerating cells limits this implementation to four atoms.

Supported sectors (twice Ms) are H2 (0,2), H3 (1), H4 (0), HHe (1), He2 (0). Only H and He isolated energies are calibrated. Spin projection does not guarantee total spin. The default adaptive option sends all H4 to DMRG and uses a heuristic support and bending score elsewhere. Forces on the reference path cost 6N+1 solves. Use adaptive=False to reproduce raw results.

Run from this directory with PYTHONPATH pointing at the repository root

```sh
export PYTHONPATH="../..:$PYTHONPATH"
python smoke.py
python audit.py
python paths.py
python validate.py
# Optional regeneration
python expanded.py > data.jsonl
python labels.py > spin.jsonl
python fit.py
```

The 33 DMRG energies are cross-checked by full CI using the same STO-3G integrals. Training uses energies only. The 16-case development audit averages absolute energy error per atom and Cartesian force MAE equally across geometries. It yielded 1.34 meV/atom and 0.0255 eV/angstrom after tuning. The two additional stress cases must be included when judging generalization. Bent H3 and a wider H4 rectangle gave 2.035 and 0.113 eV/atom errors. Four force components above the 0.01 eV/angstrom reference threshold had wrong signs on bent H3. Adaptive bent H3 energy agreed with full CI within 1e-6 eV.

The 101-point scans showed one extra minimum on H2 stretching and two on the H3 approach. The H3 sampled maximum differed by 0.00036 eV and the H2 endpoint difference by 0.00017 eV. These are development paths, not optimized barriers or independent chemical validation. Do not use this checkpoint for production dynamics.
