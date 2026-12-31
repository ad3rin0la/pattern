# PERC — Persistent Energetic Response Complex

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

PERC is the main Python package in Pattern. It models molecular energies and
physical response with native quantum solvers, compressed operators and
adaptive topology. [ToPE](#tope-for-enzyme-modeling) is an optional PERC
application for predicting enzyme properties from structure. Both are
experimental research software.

## Installation

Use Python 3.9 or newer and PyTorch 2.0 or newer. Install from this repository.

```bash
git clone https://github.com/ad3rin0la/pattern.git
cd pattern
python -m pip install -e .
```

The core runs on CPU without the enzyme data pipeline or graph extensions.
Choose the extras you need from the same checkout.

| Use | Install |
| --- | --- |
| ToPE models, data tools and training | `python -m pip install -e ".[tope]"` |
| PySCF reference calculations | `python -m pip install -e ".[reference]"` |
| Full test suite | `python -m pip install -e ".[dev,reference,tope]"` |

For ToPE, match the PyTorch Geometric extension wheels to your PyTorch and
CUDA versions. Native compression tests require a C++17 compiler and BLAS
development headers. The [CPU workflow](.github/workflows/repository-tests.yml)
shows a complete setup.

### Migrating from ToPE

The distribution name changed from `tope` to `perc`. Use a fresh virtual
environment or uninstall the old distribution before installing this checkout.
The compatibility package keeps existing Python imports working. The four
`tope-*` commands still use their original names and require the ToPE extra.

| Previous import | Current import |
| --- | --- |
| `from tope.quantum.perc import PERC, PERCMLIP` | `from perc import PERC, PERCMLIP` |
| `from tope.quantum.perc import molecular_rhf` | `from perc.quantum import molecular_rhf` |
| `from tope.simulation import MatrixProductState` | `from perc.simulation import MatrixProductState` |
| `from tope.models import ToPEModel` | `from perc.tope import ToPEModel` |

## First calculation

Compute the ground-state energy and forces of H₂ at a bond length of 0.74 Å.

```python
from perc import BOHR_PER_ANGSTROM
from perc.quantum import molecular_rhf, rhf_analytic_forces

z = [1, 1]
R = [[0., 0., 0.], [0., 0., 0.74 * BOHR_PER_ANGSTROM]]
hf = molecular_rhf(z, R)
print(hf.energy.item())  # hartree

hf, forces, mm_forces = rhf_analytic_forces(z, R)
```

Native electronic-structure APIs use atomic units (bohr, hartree).
PhysicalCCANN and DiabaticCCANN use angstrom/eV. Use consistent reference
energies, charge, spin, basis and electronic fidelity when combining models.

## Package structure

```text
perc/
├── complex.py, response.py, solver.py   # Physical cells and response
├── quantum/                             # Electronic structure and gauge connections
├── topology.py                          # Adaptive energetic topology
├── compression/                         # Compressed operators and tensor networks
├── native/                              # C++ Gaussian backend
├── geometry/                            # Grassmann geometry
├── simulation/                          # Tensorized dynamics and trajectory coding
├── mlip.py                              # Molecular potentials
└── tope/                                # Optional enzyme application
    ├── models/ and training/
    ├── data/ and attribution/
    └── topology/                        # Protein-specific representations
tope/                                    # Legacy import compatibility
```

## PERC-MLIP simulation entry point

Use `PERCMLIP` for isolated neutral molecules. `PERCEN` produces closed-shell
RHF labels and optional online corrections. `PERCCCANN` uses PhysicalCCANN's
dynamic expert weights and conservative forces. Its initial weights are random.
Train and validate on independent configurations before simulation.

```python
import torch
from perc import PERCMLIP, PERCEN, PERCCCANN

# geometries contains (long atomic numbers, float64 positions in angstrom)
teacher = PERCEN()
model = PERCCCANN().double()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
labels = list(teacher.labels(geometries))
for epoch in range(epochs):
    for sample in labels:
        optimizer.zero_grad()
        model.loss(sample).backward()
        optimizer.step()

engine = PERCMLIP(model.eval())
energy, forces = engine.evaluate(z, positions)
frames = engine.trajectory(z, positions, velocities, masses, dt=0.1, steps=100)
```

Consume frames to run velocity Verlet. Units are eV, angstrom, fs and amu.
For adaptive correction pass `reference=teacher, score=score` to PERCMLIP.
Supply a smooth invariant scalar tensor function of (z, positions) calibrated
on held-out errors. A quintic switch blends aligned total energies between
scores 0 and 1 and includes the switch derivative in forces. Each positive
score triggers a full reference solve. The default pair enumeration is quadratic.
This experimental interface has no pretrained weights or periodic boundary handling.

## PERC architecture

PERC represents physical interactions as arbitrary-order cells. It uses
quantum reference calculations, compressed operators and learned resolution
to model electronic and mechanical response.

- [Multimodal PERC](docs/perc_multimodal.md) predicts conservative forces and energies for finite atomistic systems with optional electronic supervision.
- [Global many-body PERC](docs/perc_global_manybody.md) adds hierarchical cells, compressed tensor contractions, nonlinear response and joint error audits.
- [Self-consistent energetic topology](docs/perc_adaptive_topology.md) uses adaptive partitions or conservative charts when supplied. Otherwise the solver keeps the full representation.

### Capabilities

| Layer | Implemented research components |
| --- | --- |
| Energetic topology | Sparse many-body couplings, Möbius inversion, Hasse incidences, energetic filtrations, Hodge operators and persistence |
| Response | Complex QCCANN, Dyson response, damped oscillators, coherent interference and nonlinear frequency mixing |
| Electronic structure | Cartesian Gaussian integrals, closed-shell RHF, restricted Kohn–Sham LDA, analytic RHF/Pulay forces and fixed-charge embedding |
| Correlated states | Native MPS/DMRG and SU(2)-adapted tree DMRG; reduced multiplets, matrix-free local Lanczos, mixed-canonical metrics, implicit two-node fusion and reduced density matrices |
| Embedding and learning | Variational induced-dipole RHF, higher-order reactive energy primitives, PhysicalCCANN and DiabaticCCANN |
| Compression | Integral-column Hamiltonians, recursive weighted complementary P/Q/R channels, fermionic canonicalization, physical operator Schmidt maps, spin-resolved pair factors, state-projected environments, Cholesky, THC, MPOs, tensor trains and Hasse networks |
| Adaptive resolution | Smooth rank, fragment-order and spatial potential charts; fixed-pivot Cholesky derivatives, transition forces, local many-body supervision, joint cost/error learning and uncertainty calibration |
| Execution | Python/PyTorch reference paths, C++17/OpenMP Gaussian integrals and RHF forces, C++ Wigner/BLAS contraction schedules, optional MKL grouped-batched GEMM and sparse native weighted accumulation |

The fundamental interaction coefficient for a subset $S$ is

$
J_S=\sum_{A\subseteq S}(-1)^{|S|-|A|}G(A).
$

This separates genuinely cooperative contributions from lower-order terms.
A complete fragment expansion requires subset calculations; sparse input
and compression do not eliminate that cost automatically.

For geometry-dependent potential charts, PERC includes the conservative
transition-force term:

$
E(R)=\sum_j w_j(R)E_j(R),\qquad
F(R)=\sum_j w_j(R)F_j(R)-\sum_j E_j(R)\nabla_R w_j(R).
$

The joint controller uses separate energy and force error heads, local
Möbius-coefficient targets, correlation-energy and natural-occupation
auxiliary targets, grouped ensemble calibration, and transition-force-aware
cost training. Candidate descriptors include fragment order, Cholesky rank,
spatial level and numerical precision. Precision candidates are audited
against higher-precision references; FP32 rounding is not treated as an
exact differentiable potential chart. Fixed chart identities and energy
references are required for conservative production trajectories.

### Adaptive spin-adapted electronic structure

The `perc.compression` package supports an integral-direct
weighted operator tree. It canonicalizes fermionic words and recursively
accumulates subsystem Hamiltonians and complementary operators. Reduced
Wigner environments use SU(2) recoupling, cached upward/downward messages,
and native C++ numerical contraction schedules. Sectorwise norm metrics
avoid a dense local norm matrix. Geometry and orbital mutual information
guide topology and integral screening; selective growth/pruning allocates
multiplet multiplicity independently per edge and (N,S) sector. Exact
sparse and collective operator paths are audited against the unscreened
Hamiltonian and independent observable tolerances. Collective compression
has not yet demonstrated a speed advantage on the archived molecular tests;
the sparse C++ path is the default reference for performance comparisons.

| Guide | Contents |
| --- | --- |
| [Native SU(2) DMRG](perc/compression/NATIVE_SU2_DMRG.md) | Multiplets, variational tree sweeps and audits |
| [Compiled Wigner](perc/compression/COMPILED_WIGNER.md) | Cached environments and reduced norm coordinates |
| [Native Wigner](perc/compression/NATIVE_WIGNER.md) | C++ BLAS kernels and recursive Hamiltonians |
| [Complementary algebra](perc/compression/COMPLEMENTARY.md) | Spin-coupled words and vendor grouped GEMM |
| [Weighted complementary recursion](perc/compression/WEIGHTED_COMPLEMENTARY.md) | Shared channels, sparse accumulation, rank continuation |
| [Schmidt compression](perc/compression/SCHMIDT_COMPRESSION.md) | Physical operator metric, pair factors and selective multiplet allocation |

### Arithmetic tensor geometry CCANN (experimental)

[ATG-CCANN architecture and usage](docs/perc_atg_ccann.md) integrates exact
structural dependency compilation, shared hyperedge CP messages, scalar
hyperspherical sectors, compatible energetic frames and a matrix-free
implicit variational sheaf solve. A bounded bridge retains the native
correlated electronic Hamiltonian and jointly reoptimizes its latent
stalks. Geometric message costs are planning surrogates, not general
scaling guarantees; compact execution and molecular calibration remain open.

### Logical gyrosimplexes (experimental)

[State charts and numerical controls](docs/perc_gyrosimplex.md) covers
PERC-EN logical readout, positive cell messages on an ATG-CCANN plan,
coherent reference states and finite-sample chart refinement. The four-mode
pyrazine benchmark compares geometric and ordinary mixtures with the same
phase transport. Existing propagation and energy models are unchanged.

### Hybrid hyperspherical–tensor-network PERC (experimental)

[Mathematical conventions, API and validation gates](docs/perc_hyperspherical.md).
The hybrid layer adds recursive Jacobi-polynomial harmonics, bounded audited
coordinate recoupling and SO(d) generators, invariant spectral cell features,
and a bridge to the native SU(2) nonlinear tensor/sheaf solver and fixed-chart
analytic force driver. The orbital Hamiltonian remains unchanged. Cusp,
complement, fragmentation and radial-channel kernels are reference primitives,
not validated real-space electronic or enzyme dynamics. Angular order is a
separate control; scalable joint adaptive optimization remains outstanding.

### Primary application benchmark: carbonic anhydrase

The primary application target is the proton-transfer reaction path of
carbonic anhydrase (Ettenhuber et al., JCTC 2025,
[DOI 10.1021/acs.jctc.5c00022](https://doi.org/10.1021/acs.jctc.5c00022)).
The published path has ten geometries, a 4,108-atom full system, a
178-atom capped QM region, and a CAS(6e,6o) embedded reference. Frame 5 is
the initial electronic target, followed by frames 0 and 8 and all ten
frames. Larger active spaces are proposed tests, not published results.

- [Application benchmark protocol](perc/compression/CARBONIC_ANHYDRASE_BENCHMARK.md)
- [Preparation scripts, derived diagnostic data, and source provenance](benchmarks/carbonic_anhydrase/README.md)
- [Actual geometry measurements](perc/compression/ca_geometry_results.json)
- [Embedded Hamiltonian manifest example](perc/compression/ca_manifest_example.json)
- [Synthetic solver smoke control](perc/compression/ca_solver_smoke.json) (not an enzyme calculation)

Download the published coordinate supplements using the preparation
README. They are not redistributed here because a file-specific reuse
license was not established. Validate the published coordinate inputs
and run the benchmark:

```bash
python -m perc.compression.benchmark_carbonic_anhydrase geometry \
  ct5c00022_si_001.txt ct5c00022_si_002.txt --output ca_geometry.json
# Requires independently reproduced embedded CAS(6e,6o) FCIDUMP inputs:
python -m perc.compression.benchmark_carbonic_anhydrase solve \
  ca_manifest.json --build --output ca_benchmark.json
```

**Validation status:** actual geometry mapping and derived structural
diagnostics are complete. The B3LYP/pcseg-1 preparation script is a
starting point, not complete projective embedding. Genuine embedded
integrals, correlated enzyme energies, the reaction barrier, force and
response references, and QM/MM dynamics remain outstanding. The archived
extended Hückel diagnostics are not credible enzyme energy references.
The Fe2S2 CAS(4e,4o) and nested CAS(6e,6o) results are retained as independent
solver regression benchmarks; full CAS(30e,20o) has not been completed.
The application benchmark is not yet evidence of enzyme electronic
accuracy or scalability.

### Advanced application benchmark: nitrogenase

[Dataset registry, importer and validation protocol](benchmarks/nitrogenase/README.md) covers Fe–S regression Hamiltonians, original Reiher FeMoco FCIDUMPs, Li's 113-electron/76-orbital model, 3U7Q, E4 geometries and Zhai's reference archive. Third-party datasets are downloaded into an ignored external cache with provenance and format checks; no nitrogenase solver performance is claimed yet.

### Benchmarks and validation

```bash
# Reference/native parity tests (isolated harness, optional OpenMP)
python benchmarks/perc_cpu.py --isolated --tests --openmp --threads 2

# Native water timing and parity
python benchmarks/perc_cpu.py --isolated --system water --openmp --threads 2

# Learned fragment-order resolution
python benchmarks/perc_resolution.py --isolated --openmp --threads 2 --output calibration.json --checkpoint score.pt

# Joint resolution training and extended reference generation
python benchmarks/perc_joint_resolution.py --isolated --openmp --threads 2 --output joint.json --checkpoint joint.pt
```

The joint benchmark defines held-out H2-trimer geometry families, a small
correlated H2 pilot, and extended 4–6-fragment H2, water and Li-ion reference
cases. Extended references default to energy-only; force labels can be
requested separately. Benchmark cost proxies are not wall-clock speedups.
See the [GitHub Actions workflows](https://github.com/ad3rin0la/pattern/actions) for recorded runs and
artifacts where available. The [full repository test workflow](.github/workflows/repository-tests.yml)
executes the complete pytest test directory, including ToPE and PERC, on a CPU runner.
After installing the full test dependencies, run
`python -m pytest` from the repository root.

### PERC documentation

| Guide | Contents |
| --- | --- |
| [Energetic response](docs/perc.md) | Couplings, persistence, complex response and QCCANN |
| [Quantum foundation](docs/perc_foundation.md) | RHF, DMRG, PhysicalCCANN and training |
| [Native integrals](docs/perc_integrals.md) | Gaussian integrals, basis input and units |
| [Quantum extensions](docs/perc_quantum_extensions.md) | LDA, analytic forces, correlated states, embedding and diabatic models |
| [Compressed operators](docs/perc_compression.md) | Cholesky, THC, MPO, TT, Hasse contraction and reuse |
| [Native CPU backend](docs/perc_native_cpu.md) | C++ build, profiling and parity |
| [Adaptive resolution](docs/perc_adaptive_resolution.md) | Smooth charts, conservative forces and spatial adaptation |
| [Learned resolution](docs/perc_learned_resolution.md) | Spectral filtering, fragment labels and learned gates |
| [Joint resolution](docs/perc_joint_resolution.md) | Local energy/force targets, correlation features, uncertainty and extended references |
| [Gauge connection](docs/gauge_connection.md) | Orbital and MPS alignment, transport diagnostics |
| [Cost-aware execution](docs/cost_aware_execution.md) | Recompute/reuse decisions and audit policy |

**Research status.** PERC is an experimental reference framework, not a
validated standalone quantum chemistry, QM/MM or reactive molecular-dynamics
engine. Built-in STO-3G data cover H–Ne; external active-space integrals support
archived transition-metal correlation regressions, not independently generated
transition-metal all-electron SCF references. Open-shell SCF,
general correlated nuclear gradients, complete QM/MM boundary and long-range
treatment, transferable trained potentials, and broad independent accuracy
and scaling benchmarks remain open. Calibration is distribution-dependent;
neither compression quality nor empirical ensemble coverage guarantees
physical accuracy.

Optional external QM/MM reference adapters are available in `perc.qmmm`.

## Tensorized protein simulation

`perc.simulation` provides research primitives for hierarchical
quantum-classical protein simulation:

- `CPFactorization` for low-rank trajectory tensors
- `LosslessTrajectoryCoder` for exact float-bit trajectory encoding
- `QuantizedTrajectoryCoder` for lossless encoding on a coordinate grid
- `HarmonicSystem` for mass-weighted normal-mode propagation
- `AnharmonicEnergy` for conservative quadratic/cubic/quartic forces
- `MatrixProductState` for compact coefficient tensors

These components are numerical tools, not validated molecular-dynamics or
electronic-structure calculations. Physical accuracy requires reference
force, QM/MM, and correlated-electronic benchmarks.

### Multiresolution electronic cochains

`ElectronicComplexEncoder` keeps electronic structure as a cochain on every
complex rank instead of reducing all atoms to one global fingerprint. Scalar
spectra, directional orbital channels, quadrupolar channels, charge multipoles,
spectral multipoles, and coherence are lifted through sparse incidence maps
using geometry-conditioned weights and cell-local coordinate frames.

```python
from perc.quantum import ElectronicComplexConfig, ElectronicComplexEncoder

encoder = ElectronicComplexEncoder(ElectronicComplexConfig(
    spectrum_dim=64,
    hidden_dim=128,
    max_ranks=6,
))

fingerprint = encoder(
    coords=atom_coords,
    scalar_spectrum=atom_pdos,
    charge=mulliken_charge,
    vector_spectrum=directional_pdos,
    quadrupole_spectrum=orbital_quadrupoles,
    incidences=[B_atom_bond, B_bond_motif, B_motif_residue],
    rank_names=["atom", "bond", "motif", "residue"],
)
```

`AdaptiveElectronicReadout` selects both cells and resolution for a query.
`hierarchical_candidate_indices` first selects nearby coarse cells and then
descends through their incidence links, bounding the fine-scale candidate set
without constructing every query-atom pair.
Electronic pooling and local-frame construction use batched segmented ATen
operations, so they execute in native PyTorch kernels on CPU and supported
accelerators without a Python loop over cells. An optional C++ CPU backend
handles the irregular hierarchy traversal:

```bash
TOPE_NATIVE_BACKEND=build python3 -m pytest -o addopts='' -q \
  tests/test_electronic_complex.py
```

The extension is compiled lazily and cached under the system temporary
directory by default. Set `TOPE_NATIVE_BUILD_DIR` to keep the build elsewhere,
or call `perc._core.build_native_backend()` explicitly. Accelerator tensors
continue to use the device-native tensor traversal rather than copying through
the CPU.
`append_soft_rank` accepts the learned residue-to-domain matrix `Q`, allowing
electronic domain fingerprints to condition domain–substrate attention.
`GeometryElectronicFeedback.energy_and_forces` supplies a differentiable
geometry→electronic-state→energy→force interface; it is not a substitute for a
force-trained potential or molecular-dynamics validation.

### Relativistic Clifford holography

`perc.quantum.relativistic_holography` implements the relativistic Pattern
state as a Clifford-valued field on the positive-energy mass shell. Canonical
momenta are mapped exactly to half-rapidity Poincare coordinates, while a fixed
16-element Dirac basis types every holographic mode as scalar, four-vector,
antisymmetric tensor, axial vector, or pseudoscalar.

```python
from perc.quantum import (
    CliffordHologramLayer,
    coupled_boost,
    momentum_to_poincare,
    project_clifford_hologram,
)

u = momentum_to_poincare(momentum, mass=electron_mass, c=speed_of_light)
H = project_clifford_hologram(clifford_field, hyperbolic_modes, volume_weights)
H_next = CliffordHologramLayer()(H, interaction_H, operation="commutator")
boosted = coupled_boost(boost_u, u, spinor=psi, clifford=H)
```

The same gyrovector controls Mobius translation on the mass-shell ball and the
corresponding `Spin(1,3)` transformation of the spinor/Clifford state. The
gamma multiplication table is fixed; only typed response coefficients are
learned. `ElectronicCliffordHologram` connects existing multiresolution
`ElectronicCochain` objects without mislabeling their symmetric quadrupoles as
antisymmetric Clifford tensors. These components are structural inductive
biases and differentiable research primitives, not an X2C implementation or a
validated relativistic electronic-structure calculation.

For interactions between multiple momentum states,
`GyrotrigonometricInteractionKernel` adds rooted gyroangles, gyrocosines,
gyrosines, and exact Möbius gyrations:

```python
from perc.quantum import GyrotrigonometricInteractionKernel

kernel = GyrotrigonometricInteractionKernel(hidden_dim=64)
pair = kernel(u_i, u_j, clifford_i, clifford_j, root=domain_origin)
# pair.features.gyrocosine / gyrosine / gyration
# pair.composite_spinor == S(u_j) @ S(u_i)
```

The implementation distinguishes the half-rapidity factor
`1/sqrt(1-|u|^2)` used by a Dirac spinor boost from the physical Lorentz gamma
`(1+|u|^2)/(1-|u|^2)`. Einstein gamma-composition identities are evaluated
after mapping Poincare coordinates to Einstein velocity coordinates. This
prevents a gamma law for velocities from being incorrectly applied directly to
half-rapidity coordinates. Gyrocosine and gyrosine describe rooted gyroangles;
they do not replace the `cosh` and `sinh` generated by exponentiating a Lorentz
boost. Non-collinear boosts retain both their Thomas/Wigner gyration matrix and
their spatial-bivector Clifford channels.

## ToPE for enzyme modeling

Install the `tope` extra to use `perc.tope`, the Topological Pattern Recognition for Enzymes application.

ToPE combines topological data analysis with SE(3)-equivariant neural networks to predict enzyme properties:

- **EC Classification**: Enzyme Commission number prediction (800+ classes)
- **Substrate Selectivity**: Multi-label substrate/product prediction
- **Kinetic Parameters**: k_cat, K_M, and k_cat/K_M regression
- **Mutation Effects**: DDG and activity change prediction
- **Cooperativity**: Hill coefficient prediction for multi-subunit enzymes

## ToPE architecture

```
Enzyme Structure (PDB)
         |
         v
+-----------------------------+
|   Multi-Parameter TTN       |  <- GPU-native persistent homology
|   (Spatial + Electronic)    |     tensorized representation
+-----------------------------+
         |
         v
+-----------------------------+
|   TCPNet Message Passing    |  <- SE(3)-equivariant GNN
|   (Gradient Checkpointed)   |     memory-aware execution
+-----------------------------+
         |
         v
+-----------------------------+
|   Multi-Task Heads          |  <- EC, kinetics, mutation
|   + p-Laplacian Analysis    |     mechanistic interpretability
+-----------------------------+
```

### Self-supervised latent domains

`CompleteToPEModel` learns a soft residue-to-domain incidence matrix directly
from TCPNet residue embeddings. Training uses normalized structural cut,
sequence continuity, domain-bottleneck reconstruction, contact reconstruction,
permutation-matched perturbation consistency, optional sequence/structure
agreement, and anti-collapse penalties. No CATH, ECOD, Pfam, or EC labels enter
the discovery head.

```python
from perc.tope.models import CompleteToPEConfig, CompleteToPEModel

model = CompleteToPEModel(CompleteToPEConfig(
    use_domain_discovery=True,
    max_latent_domains=8,
    sequence_feat_dim=21,  # default residue identity; replace with richer embeddings
))

outputs = model(batch)
Q = outputs["latent_domains"]["assignments"]
domain_embeddings = outputs["latent_domains"]["domain_embeddings"]
domain_substrate_attention = outputs["domain_substrate_attention"]

# Delta_k(s) = y(enzyme, substrate) - y(enzyme without domain k, substrate)
domain_specificity = model.counterfactual_domain_specificity(batch)
```

Known domain databases are supported only through evaluation utilities such as
`perc.tope.training.evaluate_domains`, which reports boundary overlap, domain-count
error, and perturbation stability.

### Hodge spectral diffusion and coupled torsions

`HodgeHeatDiffusion` generalizes circle heat diffusion to every signed boundary
rank of a molecular chain complex:

```python
from perc.tope.models import HodgeHeatDiffusion

# B1: atoms x bonds, B2: bonds x motifs, with B1 @ B2 == 0
heat = HodgeHeatDiffusion()
spectra = heat.spectra([B1, B2])
atom_path = heat.diffuse(atom_field, spectra[0], times=[0.0, 0.1, 1.0])
```

Each modal coefficient is multiplied by `exp(-t * eigenvalue)`, so large
diffusion times retain global/harmonic organization while small times restore
finer structure. `ElectronicHodgeDiffusion` applies the same operation to
aligned fields in a `MultiresolutionElectronicFingerprint`. Local-frame vector
and tensor fields are rotated into a common global frame before diffusion by
default. Real and complex cochains are supported with real-valued diffusion
times.

`hodge_decomposition` separates any cochain into exact, coexact, and harmonic
parts, making conserved cycle/cocycle content directly inspectable rather than
only implicit in zero Laplacian eigenvalues.

`CoupledTorsionHarmonics` uses topology-selected torsion cells rather than the
complete torsion torus. It includes independent circle modes and pairwise sum
and difference modes such as `cos(theta_i - theta_j)`. `torus_heat_decay`
provides the exact `exp(-t * ||k||^2)` decay for arbitrary integer coupled-mode
wavevectors.

Hodge boundary operators are signed and must satisfy `B_k @ B_{k+1} == 0`.
Pooling incidences and learned residue-to-domain assignments `Q` remain useful
memberships, but are not silently treated as boundaries; a valid oriented cell
complex must be supplied for Hodge diffusion.

## ToPE quick start

### Data Curation

```python
from perc.tope.data import CurationPipeline, CurationConfig

config = CurationConfig(
    output_dir="./data",
    active_site_radius=8.0,
    include_kinetics=True,
)

pipeline = CurationPipeline(config)
dataset = pipeline.run()
```

### Training

```python
from perc.tope.models import ToPEModel, ToPEConfig
from perc.tope.training import ToPETrainer

# Configure model
config = ToPEConfig(
    hidden_dim=256,
    n_layers=6,
    use_persistent_homology=True,
)

# Create model and train
model = ToPEModel(config)
trainer = ToPETrainer(model, train_loader, val_loader)
trainer.fit(n_epochs=100)
```

### Memory-Optimized Training (RTX 3060 12GB)

```python
from perc.tope.models import MemoryOptimizedToPE, MemoryOptimizedTrainer

# Memory-aware training configuration
model = MemoryOptimizedToPE()
trainer = MemoryOptimizedTrainer(model, train_loader)
trainer.fit(n_epochs=100)
```

### Multi-Subunit Enzymes (Cooperativity)

```python
from perc.tope.models import MultiSubunitToPEModel, MultiSubunitToPEConfig

config = MultiSubunitToPEConfig(
    max_subunits=4,
    predict_hill_coefficient=True,
)

model = MultiSubunitToPEModel(config)
predictions = model(enzyme_pcc)
hill_coeff = predictions["hill_coefficient"]
```

### Mechanistic Interpretability

```python
from perc.tope.models import CompletePToPEModel, MechanisticAnalyzer

model = CompletePToPEModel()
analysis = model.get_mechanistic_analysis(enzyme_pcc)

print(analysis.rate_limiting_step)
print(analysis.reaction_channels)
```

### Multi-Parameter Filtration

```python
from perc.tope.topology import MultiParameterTTN, TTNPHConfig

cfg = TTNPHConfig(
    spatial_zones=[8.0, 20.0],      # Distance zones (A)
    voip_thresholds=[10.0, 15.0],   # VOIP ranges (eV)
    k_eigenvalues=16,
)

ttn = MultiParameterTTN(cfg)
features = ttn(coords, batch, sheaf_features)
```

### CLI Tools

```bash
# Curate enzyme dataset
tope-curate --output-dir ./data --max-entries 100

# Train model
tope-train config.yaml --data-dir ./data --output-dir ./checkpoints

# Run predictions
tope-predict enzyme.pdb --checkpoint model.pt --task all

# Ingest TopEC dataset
tope-ingest-topec ./TopEC/data/csv --output-dir ./data
```

## ToPE features

### Bidirectional physics-informed modeling

`BidirectionalPhysicsToPE` implements a probabilistic topology ↔ phenotype model
for mutation and temperature studies. It provides:

- typed residue/cofactor/ligand/water/subunit graphs with MD/QM edge features;
- temperature-conditioned global, interface, active-site and pathway pooling;
- topology and phenotype encoders that infer diagonal-Gaussian latent posteriors;
- uncertain thermal, catalytic, electronic and topology predictions;
- Arrhenius kinetics, thermal inactivation and integrated productivity;
- masked multi-fidelity, physics, KL and cycle-consistency losses.

```python
from perc.tope.models import BidirectionalPhysicsToPE
from perc.tope.training import BidirectionalPhysicsLoss

model = BidirectionalPhysicsToPE(topology_target_dim=16)
forward = model.forward_topology(temperature_dependent_graph)
inverse = model.infer_topology(phenotype_values, phenotype_mask)
losses = BidirectionalPhysicsLoss()(forward, targets, inverse)
```

The inverse decoder predicts distributions over topology descriptors or candidate
edge changes. It must not be interpreted as uniquely reconstructing a structure
from catalytic measurements.

### GPU-Native Persistent Homology (TTN)

Replaces CPU-bound `gudhi` with GPU-accelerated Tensor Tree Networks:

- **Memory**: Tensorized representations target reduced memory usage
- **Execution**: Device-native tensor operations; actual throughput and memory depend on workload and hardware
- **Multi-parameter**: Simultaneous spatial + electronic filtration
- **Differentiable**: End-to-end gradient flow

### Learnable p-Laplacian

Connects topology to reaction mechanism via Eyring theory:

- **p -> 1**: Tunneling regime (quantum effects)
- **p = 2**: Standard diffusion (thermal activation)
- **p -> infinity**: Conformational gating (rate-limiting motion)

### Phase 4-6 Extensions

| Phase | Feature | Description |
|-------|---------|-------------|
| 4 | Attribution | 4D attribution (filtration x zone x residue x pathway) |
| 4 | OOD Validation | Stratified by sequence identity x mutation distance |
| 5 | Multi-Subunit | Quaternary structure with Hill coefficient prediction |
| 6 | p-Laplacian | Mechanistic interpretability via nodal domains |

## Data Sources

1. **M-CSA** (Mechanism and Catalytic Site Atlas): ~1,000 enzymes with catalytic annotations
2. **PDB** (Protein Data Bank): 200,000+ protein structures
3. **BRENDA / SABIO-RK**: ~23k kcat, ~41k Km measurements
4. **AlphaFold Database** (optional): 200M+ predicted structures
5. **TopEC**: Pre-curated enzyme classification dataset

## ToPE citation

```bibtex
@software{tope2025,
  title={ToPE: Topological Pattern Recognition for Enzymes},
  author={Fasipe, Derin},
  year={2025},
  url={https://github.com/ad3rin0la/pattern}
}
```

## License

MIT License

## Contact

- **Issues**: https://github.com/ad3rin0la/pattern/issues
- **Email**: derin@anabaena.co

**Observable-adaptive PERC:** [independent order/rank controls, CP/TT conservative training, spin and nonlinear response audits](docs/perc_observable_adaptive.md).

**Hierarchical electronic residual PERC:** [Cartesian response, FCI spin tensors, active learning, independent calibration and joint resolution](docs/perc_hierarchical_observables.md).

**Self-consistent energetic sheaf:** PERC jointly represents physical interaction support, validated boundaries, learned cell stalks/restrictions, SPD metrics and numerical resolution. Its current quadratic variational response model has independently audited sparse execution and a bounded differentiable training reference; see [adaptive topology methodology](docs/perc_adaptive_topology.md). This is experimental, not a full self-consistent correlated electronic solver.

**Reciprocal electronic–sheaf energy (experimental):** `PERCSolver.solve_coupled_energetic_sheaf` jointly solves a real spin-adapted active-space Hamiltonian and frozen learned sheaf quadratic energy using one-electron coupling operators; both gradients and total energy descent are audited. The independent determinant residual currently limits the reference implementation to 2–6 orbitals. See [methodology](docs/perc_adaptive_topology.md).

**Nonlinear differentiable embedding (experimental):** fixed-spin-sector nonlinear reciprocal energy, learned orbital-covariant coupling templates, and audited first-order implicit derivatives through the joint stationary equations. The molecular transfer benchmark uses controlled environmental parameters; see [methodology](docs/perc_adaptive_topology.md) for the scope and limits.

**Differentiable correlated embedding (experimental):** the nonlinear sheaf solver accepts `IntegralColumns` for fixed-rank real SU(2) tree variational optimization with factorized MPO contractions and matrix-free implicit adjoints. The determinant `SpinSectorEmbedding` remains an independent reference, not a required runtime step. See [methodology](docs/perc_adaptive_topology.md) for scope.
