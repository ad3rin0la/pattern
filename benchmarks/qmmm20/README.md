# PERC-QMMM-20

[Twenty proposed protocols](cases.csv) cover embedding, covalent boundaries,
adaptive dynamics, reactions, enzymes and metal clusters. Start with the five
flagship rows for adaptive water, aqueous SN2, COMT, DHFR and cubane spin gaps.
The catalog specifies reference types. Coordinates, validated reference arrays
and production simulations are still needed. The existing
[carbonic anhydrase work](../carbonic_anhydrase/README.md) provides context for case 15.

## Run from the repository root

```sh
python3 benchmarks/qmmm20/score.py
python3 -m unittest discover -s tests -p test_perc_qmmm20.py
python3 benchmarks/qmmm20/score.py measurements.json
```

Example measurements.json with synthetic data for checking arithmetic only

```json
[{"id":"18","unit":"kcal/mol","prediction":[1,3],"reference":[1,1],
  "residuals":[4,1],"seconds":[8,2],"qm_atoms":[60,20],
  "spectrum":[1,3,2],"rank":1,"innovation":[1,0.1],"epsilon":0.1}]
```

Supply one row per matched comparison. Use aligned energy differences with a
common zero. Report separate barriers for different reactions and environments.
The default metric comes from the catalog. Set metric explicitly for secondary
tests. [GOALS](score.py) defines units (A means angstrom) and both proposed
thresholds. Flags apply only to that row. Use MAE except for force component
RMSE, maximum absolute gradient discrepancy and maximum Euclidean switch jump
(flat XYZ triples before and after switching at identical coordinates).
Check analytical gradients against central differences with a step-size sweep.

## Optional diagnostics

- residuals gives consecutive residual norms in iteration order.
- qm_atoms and seconds give baseline and PERC values in that order. Interpret
  time_ratio as speedup only after verifying matched accuracy and hardware.
- spectrum contains joint residual singular values. The scorer sums their
  squares beyond the retained rank.
- innovation contains singular values after projecting out the inherited
  subspace in an aligned orthonormal gauge. Count values strictly above epsilon.

Record geometry and atom ordering, partition, charge, spin, embedding, basis,
force field, solver tolerances, hardware, memory and timing scope with each run.
For dynamics include timestep, temperature, independent seeds, uncertainty,
NVE drift per atom per time, solvent radial distributions and exchange counts.
For free energies verify window overlap, sampling convergence and standard state.
For spin gaps record active space, bond dimension and discarded weight.
Keep case 13 electronic barriers separate from activation free energies.

## Protocol references

- [Adaptive liquid water](https://doi.org/10.1039/C1CP22600B)
- [Aqueous chloride substitution](https://pmc.ncbi.nlm.nih.gov/articles/PMC6625882/)
- [COMT region convergence](https://arxiv.org/abs/1505.05730)
- [Enzyme QM/MM and boundary treatment](https://pmc.ncbi.nlm.nih.gov/articles/PMC3371381/)
