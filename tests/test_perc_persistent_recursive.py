import math

import pytest
import torch

from tope.quantum.perc.compression.persistent_recursive import PersistentRecursiveEngine
from tope.quantum.perc.compression.reduced_benchmark_helpers import dense, spin_pair
from tope.quantum.perc.compression.spin_tree import chain, spin_site
from tope.quantum.perc.compression.su2_dmrg import ProductTerm


def variance(m, h, energy):
    square = [ProductTerm(a.coefficient*b.coefficient,
                          tuple(x @ y for x, y in zip(a.operators, b.operators)))
              for a in h for b in h]
    return math.sqrt(abs(m.expectation(square) - energy**2))


def frame(engine, coupling=1., offset=0., residual=variance):
    force = spin_pair(4, 1, 2)
    h = spin_pair(4, 0, 1) + spin_pair(4, 2, 3) + [
        ProductTerm(-coupling*t.coefficient, t.operators) for t in force]
    values, vectors = torch.linalg.eigh(dense(h))
    v = vectors[:, 0]
    return engine.step(h, [[i] for i in range(4)], force_ops=[force],
                       reference=(values[0], [v @ dense(force) @ v + offset]),
                       residual=residual)


def test_persistent_reuse_and_changed_hamiltonian():
    engine = PersistentRecursiveEngine([spin_site()]*4, (0, 0, 0),
                                       tolerances=(1e-8, 1e-8, 1e-6))
    first = frame(engine)
    assert len({t[0] for t in first.trials}) >= 2
    assert frame(engine).stage == 'inherit'
    changed = frame(engine, -1.)
    assert not changed.trials[0][-1] and changed.depth > 0
    assert changed.energy != pytest.approx(first.energy)


def test_persistent_reject_and_rollback():
    engine = PersistentRecursiveEngine([spin_site()]*4, (0, 0, 0),
                                       tolerances=(1e-8, 1e-8, 1e-6), sweeps=1)
    frame(engine)
    cost = engine.total_cost
    with pytest.raises(RuntimeError, match='three audits'):
        frame(engine, offset=1.)
    with pytest.raises(RuntimeError, match='three audits'):
        frame(engine, residual=lambda *_: math.nan)
    assert engine.total_cost == cost
    assert frame(engine).stage == 'inherit'


def test_persistent_reopen_compressed_bond():
    engine = PersistentRecursiveEngine([spin_site()]*6, (0, 0, 0),
                                       tolerances=(1e-7, 1e-7, 1e-6),
                                       weights=(1., 0., 1., .01), sweeps=2)
    force = spin_pair(6, 2, 3)

    def solve(pairs):
        h = sum((spin_pair(6, i, j) for i, j in pairs), [])
        values, vectors = torch.linalg.eigh(dense(h))
        v = vectors[:, 0]
        return engine.step(h, [[i] for i in range(6)], force_ops=[force],
                           reference=(values[0], [v @ dense(force) @ v]),
                           candidate_trees=[chain(range(6))], residual=variance)

    assert solve([(0, 1), (2, 3), (4, 5)]).stage == 'compress'
    result = solve([(i, i+1) for i in range(5)])
    assert any(row[1] == 'reopen' for row in result.trials), result.trials
    assert all(x <= y for x, y in zip(result.errors, engine.limits))
