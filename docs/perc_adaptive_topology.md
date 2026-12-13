# Native self-consistent energetic topology (SCET)

Experimental reference layer, without Topotein. The interaction support is
an immutable face-closed simplicial complex with a separate active operator
mask. Physical scores are normalized by caller-provided units and thresholds.
Connected candidate discovery is bounded and can miss nonlocal interactions;
supply electronic/response edges and explicit seeds. The F2 persistence
routine is an explicit small-system simplicial reduction, not a scalable
multiparameter persistence implementation. Each observable can retain its
own support; the energy and its forces must derive from one scalar chart.

Use `from tope.quantum.perc.adaptive_topology import ...`.
Correlation hierarchy returns the existing GlobalComplex type; the rank
planner uses a dense SVD tail, and topology selection takes independently
audited errors. These are planning primitives, not a rewrite of the
native SU(2) DMRG tree or a proof of wavefunction accuracy. Schur reduction
is exact for the supplied nonsingular eliminated block, with source
correction and lifting. Frame alignment assumes a common whitened metric.

SCET outer iterations require an explicit solve, proposal and independent
audit callback. They report cycles, iteration exhaustion and audited
stability. There is no automatic convergence proof or universal tail bound.
Omitted-cell audits are conditional on valid supplied norm bounds; missing
or unenumerated bounds fail closed. A smooth fixed union of candidate cells
and consistent energy zero enables conservative transition forces. The
reference Verlet driver does not mutate the support during a trajectory;
repartitioning requires an independently validated smooth chart transition.
Do not use an undifferentiated electronic score in a force calculation.

## Reproduce

    PYTHONPATH=benchmarks python -c "from perc_cpu import isolate; isolate(); import pytest; raise SystemExit(pytest.main(['-o','addopts=','-q','tests/test_perc_adaptive_topology.py']))"
    OMP_NUM_THREADS=1 python benchmarks/perc_adaptive_topology.py --system water
    OMP_NUM_THREADS=1 python benchmarks/perc_adaptive_topology.py --system electrolyte
    OMP_NUM_THREADS=1 python benchmarks/perc_adaptive_topology.py --system hydrogen --forces

The optional molecular benchmark uses existing independent PySCF counterpoise
references. It evaluates every subset of three fragments and audits the
omitted coefficients; it is retrospective and cannot establish a speedup.
Energy and force norm bounds use the triangle inequality for that finite
fragment expansion. No tail claim outside this universe. The regression
tests exercise closure, persistence, discovery, observable separation,
operator tail, Schur lifting, cycle detection and conservative dynamics.

## Scientific milestones not established by these primitives

* Prospective candidate discovery and speed/accuracy on larger water and
  electrolyte clusters; independent spin and nonlinear Cartesian response.
* Native correlation-guided tree DMRG rewiring with Fe-S regression and
  comparison against the fixed native solver.
* Carbonic anhydrase: independently reproduce the embedded CAS(6e,6o)
  integrals and ten-frame PES before SCET refinement. No computed enzyme
  barrier, force or spin result is claimed.
* Reactive adaptive QM/MM dynamics with chart transition, charge/spin and
  boundary audits, and full multiscale protein/transporter response.
