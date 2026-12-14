# PERC nitrogenase benchmark datasets

Advanced strong-correlation application benchmark; carbonic anhydrase remains the reactive QM/MM baseline. The files here are an acquisition and validation layer, not a completed PERC electronic-structure benchmark.

## Import

From the Pattern repository root, using Python 3.9+:

```bash
python benchmarks/nitrogenase/import_datasets.py
python benchmarks/nitrogenase/import_datasets.py --dataset e4_xyz
python benchmarks/nitrogenase/import_datasets.py --dataset zhai2026
python benchmarks/nitrogenase/import_datasets.py --all --offline
```

Use `--all` to fetch all registered files, including the 2.7 GB Zhai archive; allow additional disk space for the Li76 extracted FCIDUMP. The default downloads six core datasets. The optional Rubin archive contains independent tensor-factorization reference integrals. `--offline` checks cached files without network access; select the same dataset IDs used when downloading. A JSON report records each acquired file's size, SHA-256, available upstream digest verification, active-space metadata and errors. For datasets without published checksums, the recorded SHA-256 is an observed fingerprint, not independent proof of authenticity. For reproducible runs archive the report alongside results. The importer does not unpack the large reference archives, except the single Li76 FCIDUMP member. The PMC supplementary endpoint may require manual download if automated requests are blocked; put the exact archive at `external/e4_xyz/SC-010-C9SC03610E-s002.zip` and validate offline.

## References and intended tests

| ID | Active space / content | Source |
|---|---|---|
| fe2s2 | 30e,20o | Li & Chan, [2017](https://doi.org/10.1021/acs.jctc.7b00270) |
| fe4s4 | 54e,36o | Li & Chan, same paper |
| reiher54 | 54e,54o; MS2=0 | [Reiher et al. 2017](https://doi.org/10.1073/pnas.1619152114) |
| reiher57 | 65e,57o; MS2=3 | Reiher et al., same paper |
| li76 | 113e,76o | [Li et al. 2019](https://doi.org/10.1063/1.5063376) |
| pdb3u7q | 1.00 Å crystal structure | [RCSB 3U7Q](https://www.rcsb.org/structure/3U7Q) |
| e4_xyz | Optimized QM-region geometries | [Thorhallsson et al. 2019](https://doi.org/10.1039/C9SC03610E) |
| zhai2026 | Inputs, outputs, reference scripts | [Zhai et al.](https://doi.org/10.1126/sciadv.aeg7106); [archive](https://doi.org/10.5281/zenodo.22116121) |
| rubin2025 | Integrals for factorization comparisons | [Zenodo](https://doi.org/10.5281/zenodo.17066718) |

Hydrogen evolution study [Jiang & Ryde 2024](https://doi.org/10.1039/D3CP05181A) is registered as a manual source; the supplementary binary endpoint has not been verified.

The original Reiher FCIDUMPs are published at [Microsoft QDK chemistry data](https://github.com/microsoft/qdk-chemistry-data/blob/main/data/hamiltonians/FeMoco-Reiher2017/README.md). Use the original standard chemists' integral ordering and include the scalar core energy exactly once; the former LIQUiD-indexed download is unsuitable for a standard FCIDUMP reader. The two Reiher Hamiltonians have different geometries and charge/spin sectors. Neither should be treated as the same physical Hamiltonian as the Li76 resting-state model.

## Next validation gates

1. Validate actual downloads and integral formats, then compare native PERC integral contractions and energies against an independent reader/solver on small explicitly defined active spaces. Preserve orbital ordering, frozen-core conventions, spin and scalar energy.
2. Establish matched-sector Fe2S2/Fe4S4 baselines before full Reiher and Li76 calculations. Report wall time, hardware, peak memory, bond dimensions, operator ranks, residuals and energy error at matched accuracy.
3. Compare Li76 against Zhai reference runs only after verifying Hamiltonian identity, orbital basis and energy offsets. Do not treat extrapolated energies or resource estimates as direct variational calculations.
4. Prepare 3U7Q and E4 geometries with explicit protonation, charge, spin, ligands and QM/MM boundary choices; no automatic reactive Hamiltonian is implied by crystallographic coordinates.

## Data and licensing

Pattern's MIT license does not relicense upstream inputs. The Zhai archive is GPL-3.0-only; Rubin's archive is CC BY 4.0. Other files retain their original terms. Keep acquired files in the ignored external directory and cite original authors. No external code or binary dataset is vendored here. The importer is not a substitute for a solver or full FCIDUMP semantic audit. The upstream URLs and published hashes were checked against source pages, but this initial contribution has not executed the real downloads or nitrogenase calculations.
