"""Persistent, audited tree search for the real SU(2) reduced engine."""
from copy import deepcopy
from dataclasses import dataclass
import math

import torch

from .reduced_engine import ReorderedSU2, observable_truncate
from .spin_tree import trees


@dataclass(frozen=True)
class Frame:
    model: object
    energy: float
    forces: tuple
    errors: tuple
    costs: tuple
    stage: str
    depth: int
    trials: tuple


def size(model):
    return sum(x.numel() for node in model.nodes for x in node.blocks.values())


class PersistentRecursiveEngine:
    """One fixed site ordering and symmetry sector per trajectory.

    step takes product terms or an MPO, force operators in reference order,
    independent (energy, flattened forces), and residual(model, H, energy)
    returning the nonnegative electronic residual norm. Operators must include
    all force contributions appropriate to the chosen basis. Transport may
    update the private inherited copy in place for a new orbital gauge.

    Costs estimate candidate parameter work in compose/compress/correct/inherit
    order. Selection is greedy per frame. Search and audit overhead is excluded.
    """

    def __init__(self, sites, target, *, tolerances, cap=2, ranks=(1,),
                 sweeps=3, reopen=1, weights=(1., .1, 1., .1)):
        self.sites, self.target = tuple(sites), tuple(target)
        self.limits, self.weights = tuple(tolerances), tuple(weights)
        self.ranks = tuple(ranks)
        if (len(self.limits) != 3 or len(self.weights) != 4
                or any(not math.isfinite(x) or x < 0 for x in (*self.limits, *self.weights))
                or any(type(x) is not int or x < 1 for x in (cap, sweeps, *self.ranks))
                or type(reopen) is not int or reopen < 0):
            raise ValueError('invalid recursive controls')
        self.cap, self.sweeps, self.reopen = cap, sweeps, reopen
        self._state = None
        self.total_cost = 0.

    def compose(self, tree):
        return ReorderedSU2(self.sites, tree, self.target, self.cap, backend='reduced')

    def inherit(self, transport):
        model = deepcopy(self._state)
        model.history.clear()
        model.converged = False
        if transport is not None:
            transport(model)
        return model

    def compress(self, model, h, obs, tol):
        for rank in self.ranks:
            if any(max(n.sectors.values()) > rank for n in model.nodes[:-1]):
                yield observable_truncate(model, h, rank, observables=obs,
                                          tolerances=tol, energy_tol=self.limits[0])[0]

    def correct(self, model, h):
        model.sweep(h, sweeps=1)

    @torch.no_grad()
    def step(self, h, positions, *, force_ops, reference, residual,
             correlation=None, cells=(), transport=None, candidate_trees=None):
        def freeze(op):
            return op if hasattr(op, 'cores') else tuple(op)

        h = freeze(h)
        obs = {i: freeze(op) for i, op in enumerate(force_ops)}
        e0, f0 = float(reference[0]), tuple(map(float, reference[1]))
        if not obs or len(obs) != len(f0) or not all(map(math.isfinite, (e0, *f0))):
            raise ValueError('invalid energy/force reference')
        tol = dict.fromkeys(obs, self.limits[1])
        charts = tuple(trees(positions, correlation, cells, seeds=0)
                       if candidate_trees is None else candidate_trees)
        trials = []
        best = None

        def audit(m, stage, depth, costs):
            nonlocal best
            energy = float(m.expectation(h))
            forces = tuple(float(m.expectation(op)) for op in obs.values())
            errors = (abs(energy - e0), math.dist(forces, f0),
                      float(residual(m, h, energy)))
            ok = all(math.isfinite(x) and 0 <= x <= limit
                     for x, limit in zip(errors, self.limits))
            score = sum(a*b for a, b in zip(costs, self.weights))
            trials.append((m.tree, stage, depth, errors, score, ok))
            if ok and (best is None or (score, energy) < best[:2]):
                best = score, energy, deepcopy(m), forces, errors, costs, stage, depth
            return ok

        if self._state is not None and self._state.tree in charts:
            m = self.inherit(transport)
            audit(m, 'inherit', 0, (0, 0, 0, size(m)))
            if best is None:
                self._refine(m, h, obs, tol, audit, inherited=True)
        # A passing unchanged frame needs no tree search.
        if best is None or best[6] != 'inherit':
            for tree in charts:
                self._refine(self.compose(tree), h, obs, tol, audit, inherited=False)
        if best is None:
            raise RuntimeError('no recursive candidate passed all three audits')
        score, energy, model, forces, errors, costs, stage, depth = best
        self._state = deepcopy(model)
        self.total_cost += score
        return Frame(model, energy, forces, errors, costs, stage, depth, tuple(trials))

    def _refine(self, m, h, obs, tol, audit, inherited):
        initial = size(m)
        compose, inherit = (0, initial) if inherited else (initial, 0)
        work = 0
        edges = [n.tree for n in m.nodes[:-1] if n.leaf is None]
        for depth in range(1, self.sweeps + self.reopen + 1):
            stage = 'correct'
            if depth > self.sweeps:
                if not edges:
                    break
                # Try each internal bond and keep the strongest Ritz improvement.
                choices = []
                for edge in edges:
                    try:
                        z, _ = m.two_node_step(edge, h, self.cap, observables=obs,
                                               tolerances=tol, energy_tol=self.limits[0])
                    except ValueError as exc:
                        if 'two-node expansion exceeds configured cap' in str(exc):
                            continue
                        raise
                    work += size(z)
                    choices.append((z.expectation(h), edge, z))
                if not choices:
                    break
                _, chosen, m = min(choices, key=lambda item: item[0])
                edges.remove(chosen)
                stage = 'reopen'
            self.correct(m, h)
            work += 2 * size(m)
            passed = audit(m, stage, depth, (compose, 0, work + size(m), inherit))
            for z in self.compress(m, h, obs, tol):
                passed |= audit(z, 'compress', depth,
                                (compose, size(m), work + size(z), inherit))
            if passed:
                break
