# PESC has been renamed to PERC

See the [PERC — Persistent Energetic Response Complex usage guide](perc.md).
The previous Python import path remains available for compatibility.

## Optional QM/MM integration

`ElectronicCCANNAdapter(symbols)` evaluates closed-shell RHF with native
PennyLane Gaussian integrals and accepts a learned symmetric AO correction.
Supply coordinates in bohr and optional (position, charge) pairs for fixed
point-charge embedding. The numerical SCF returns energy in hartree, density,
and orbitals. Gradients through the SCF and RKS are unsupported.

Install `pennylane==0.45.1 block2==0.5.4` to run
`python -m pesc_solver_validation`. The block2 adapter accepts a driver exposing
`run(hamiltonian)`. `ReactiveHamiltonian` is a differentiable reference model
with learned one-body and arbitrary-order hyperedge terms. `HigherOrderEmbedding`
maps the same hyperedges back to site responses. These are interfaces and
prototypes, not validated QM/MM forces.
