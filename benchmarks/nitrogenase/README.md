# PERC nitrogenase benchmark datasets

The [verified import report](verified_hamiltonians.json) covers all five electronic Hamiltonians. A clean download and offline validation reproduced the same report. PySCF 2.15.1 independently confirmed the orbital and electron counts, MS2, scalar energies and counts of nonzero symmetry-unique integrals. No PERC solver energies or timings have been measured here.

## Reproduce the Hamiltonian checks

Run from the repository root with Python 3.9 or newer. The importer uses only the standard library.

```bash
python benchmarks/nitrogenase/import_datasets.py --hamiltonians
python benchmarks/nitrogenase/import_datasets.py --hamiltonians --offline
cmp benchmarks/nitrogenase/external/import_report.json benchmarks/nitrogenase/verified_hamiltonians.json
```

| ID | MS2 | One-body records | Two-body records | Scalar energy (Hartree) |
|---|---:|---:|---:|---:|
| fe2s2 | 0 | 210 | 22,155 | 0 |
| fe4s4 | 0 | 666 | 222,111 | 0 |
| reiher54 | 0 | 1,485 | 1,103,355 | −13,212.970326 |
| reiher57 | 3 | 1,653 | 1,367,031 | −13,164.048069 |
| li76 | 3 | 2,926 | 4,282,201 | −21,021.2140122 |

Each file ends with one scalar record. Include that offset once when computing total energies. Microsoft publishes the two Reiher SHA-256 hashes. The other three hashes are local fingerprints from the first import, checked against fresh downloads from pinned Git commits. Li76 also has a separate SHA-256 for its extracted FCIDUMP.

Run `python -m pytest -o addopts='' -q tests/test_nitrogenase_import.py` for the offline tests. The independent reader checks skip when PySCF or the corresponding cached inputs are missing.

## Structure and reference archives

The default import adds 3U7Q to the five Hamiltonians. Use `--all` to include the E4 geometries, the 2.7 GB Zhai archive and the Rubin integrals. To validate a cache, repeat the same selection with `--offline`.

```bash
python benchmarks/nitrogenase/import_datasets.py --all
python benchmarks/nitrogenase/import_datasets.py --all --offline
```

Every run replaces `external/import_report.json` with results and errors for that selection. A failed download leaves other successful imports in the cache and yields a nonzero exit status. Archive checks read members for CRC errors without installing or running the contents. Only the Li76 FCIDUMP is extracted. For manual downloads, put the original file at `external/<id>/<filename>` using [datasets.json](datasets.json) and run with `--dataset <id> --offline`.

### Reference archive verification

The Zhai ZIP was reconstructed from the authors' [June Git revision](https://github.com/hczhai/femoco-scripts-2026/commit/b8d30dcb88b787bdc1f5d02798a83e0750ec277a) because Zenodo was unreachable during verification. The November revision changed only the README. Repackaging the June README with the original Git archive metadata reproduced the registered Zenodo MD5 (`b90890b2a6e4aa31100d9bde1a8b4b50`). All 9,197 files matched the June Git tree. The registry also records the observed ZIP SHA-256.

The offline tests compare the archive's Fe2S2, Fe4S4 and uncompressed FeMoco integrals with the standalone inputs. All three match byte for byte. Individual reference runs can still transform the orbitals or apply offsets.

The 3U7Q structure, E4 geometries and Rubin archive remain unverified. The network denied the downloads from RCSB, PMC and Zenodo.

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

1. Compare native PERC integral contractions and energies against an independent reader/solver on small explicitly defined active spaces. Preserve orbital ordering, frozen-core conventions, spin and scalar energy.
2. Establish matched-sector Fe2S2/Fe4S4 baselines before full Reiher and Li76 calculations. Report wall time, hardware, peak memory, bond dimensions, operator ranks, residuals and energy error at matched accuracy.
3. Compare Li76 against Zhai reference runs only after verifying Hamiltonian identity, orbital basis and energy offsets. Do not treat extrapolated energies or resource estimates as direct variational calculations.
4. Prepare 3U7Q and E4 geometries with explicit protonation, charge, spin, ligands and QM/MM boundary choices; no automatic reactive Hamiltonian is implied by crystallographic coordinates.

## Data and licensing

Pattern's MIT license does not relicense upstream inputs. The Zhai archive is GPL-3.0-only; Rubin's archive is CC BY 4.0. Other files retain their original terms. Keep acquired files in the ignored external directory and cite original authors.
