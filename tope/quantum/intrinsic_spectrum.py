"""Adaptive reciprocal modes in orthonormal, symmetry-resolved electronic blocks.

Rows of every action are coefficients in the same local electronic frame.
Columns are aligned weighted probes (state, force, response, etc.) across
siblings. Supply geometry, vibronic and temporal differences already lifted
into that frame, including gauge transport for differences between frames.
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np


def _matrix(x, rows=None):
    x = np.asarray(x, dtype=complex)
    if x.ndim != 2 or (rows is not None and len(x) != rows) or not np.isfinite(x).all():
        raise ValueError("Expected a finite matrix in the common frame")
    return x


def reference(hamiltonian):
    """Exact local correlated frame W and energies for a small many-body sector."""
    h = _matrix(hamiltonian)
    if not len(h) or h.shape[1] != len(h) or not np.allclose(h, h.conj().T, rtol=1e-12, atol=1e-13):
        raise ValueError("Expected a nonempty Hermitian sector")
    energies, w = np.linalg.eigh(h)
    return w, energies


@dataclass(frozen=True)
class Modes:
    basis: np.ndarray
    coefficients: np.ndarray
    frequencies: np.ndarray
    error: float

    def project(self, x):
        return self.basis @ (self.basis.conj().T @ x)


def modes(action, differences, epsilon, weights=(1., 1., 1., 1.)):
    """Select by measured action power, allowing isolated high frequencies.

    differences contains four rectangular maps D with a common domain.
    For electronic excitation frequencies use (H - E_ref I) / hbar.
    For operator-valued fields use the commutator in the lifted domain.
    """
    x = _matrix(action)
    weights = np.asarray(weights, dtype=float)
    if (len(differences) != 4 or weights.shape != (4,) or (weights < 0).any()
            or not np.isfinite(weights).all() or not weights.any()
            or not np.isfinite(epsilon) or epsilon < 0):
        raise ValueError("Expected four nonnegative weights and a finite tolerance")
    lap = np.zeros((len(x), len(x)), complex)
    for weight, d in zip(weights / weights.sum(), differences):
        d = _matrix(d)
        if d.shape[1] != len(x):
            raise ValueError("Incompatible difference domain")
        scale = np.linalg.norm(d)
        if scale:
            normalized = d / scale
            lap += weight * (normalized.conj().T @ normalized)
    values, u = np.linalg.eigh(lap)
    # Resolve numerical degeneracies by principal action directions.
    start = 0
    while start < len(values):
        stop = np.searchsorted(values, values[start] + 64*np.finfo(float).eps, side="right")
        if stop - start > 1:
            block = u[:, start:stop]
            y = block.conj().T @ x
            _, rotation = np.linalg.eigh(y @ y.conj().T)
            u[:, start:stop] = block @ rotation
        start = stop
    amplitudes = u.conj().T @ x
    power = np.sum(abs(amplitudes)**2, axis=1)
    order = np.argsort(power)
    drop = np.searchsorted(np.cumsum(power[order]), epsilon**2, side="right")
    keep = order[drop:][::-1]
    b, c = u[:, keep], amplitudes[keep]
    return Modes(b, c, np.sqrt(values[keep].clip(min=0)), float(np.linalg.norm(x - b @ c)))


def sector_modes(h, action, geometry, vibronic, temporal, epsilon, **kwargs):
    """Return W, diagonal H_eff and modes mapped back to the input frame."""
    w, energy = reference(h)
    g, v, t = (_matrix(d) @ w for d in (geometry, vibronic, temporal))
    result = modes(w.conj().T @ _matrix(action, len(w)),
                   (g, np.diag(energy-energy[0]), v, t), epsilon, **kwargs)
    return w, energy, Modes(w @ result.basis, result.coefficients,
                            result.frequencies, result.error)


class ModeTree:
    """Binary direct-sum hierarchy with lazy updates and implicit projectors.

    build(path, children) returns Modes. At leaves use sector_modes. At
    parents use modes on vertically stacked child coefficients with maps
    defined on their retained coordinates. Paths are tuples of 0/1.
    Invalidate every leaf affected by a change, including nonlocal effects.
    """

    def __init__(self, depth, build):
        if not isinstance(depth, int) or depth < 0:
            raise ValueError("Invalid tree depth")
        self.depth, self.build, self.cache = depth, build, {}

    def update(self, changed=()):
        for path in changed:
            if len(path) != self.depth or any(i not in (0, 1) for i in path):
                raise ValueError("Expected a leaf path")
            for size in range(self.depth + 1):
                self.cache.pop(path[:size], None)

        def visit(path):
            if path not in self.cache:
                children = () if len(path) == self.depth else tuple(
                    visit(path + (i,)) for i in (0, 1))
                node = self.build(path, tuple(c[0] for c in children))
                error = np.sqrt(node.error**2 + sum(c[1]**2 for c in children))
                self.cache[path] = node, error
            return self.cache[path]
        return visit(())

    def expand(self, coefficients, path=()):
        """Apply nested synthesis without assembling the global basis."""
        x = self.cache[path][0].basis @ coefficients
        if len(path) == self.depth:
            return x
        split = self.cache[path + (0,)][0].basis.shape[1]
        return np.concatenate((self.expand(x[:split], path + (0,)),
                               self.expand(x[split:], path + (1,))))


@dataclass(frozen=True)
class Sector:
    """Many-body Hamiltonian and external difference maps in one domain.

    Supply action only at leaves. At parents the domain is the ordered
    direct sum of the two retained child frames, left first.
    """
    hamiltonian: np.ndarray
    geometry: np.ndarray
    vibronic: np.ndarray
    temporal: np.ndarray
    action: np.ndarray | None = None


class DenseSectorTree(ModeTree):
    """Dense local solves with explicit caller-managed invalidation.

    supply(path, children) returns a Sector, where children is a tuple of
    Modes. Supply parent operators in the current child bases on each call.
    epsilon is a per-node tolerance. update() reuses all cached results
    unless changed contains paths, including () for a root-only change.
    Report all affected paths, including dependencies outside a subtree.
    """

    def __init__(self, depth, supply, epsilon, weights=(1., 1., 1., 1.)):
        self.references = {}
        weights = tuple(weights)

        def solve(path, children):
            sector = supply(path, children)
            if children:
                if sector.action is not None:
                    raise ValueError("Parent actions derive from child coefficients")
                action = np.vstack([child.coefficients for child in children])
            else:
                if sector.action is None:
                    raise ValueError("Leaf sector requires an action")
                action = sector.action
            if len(action) == 0:
                # No electronic directions survived either child.
                if np.shape(sector.hamiltonian) != (0, 0) or not children:
                    raise ValueError("Expected an empty parent Hamiltonian")
                w, energies = np.empty((0, 0), complex), np.empty(0)
                result = modes(action, (sector.geometry, w, sector.vibronic,
                                        sector.temporal), epsilon, weights)
            else:
                w, energies, result = sector_modes(
                    sector.hamiltonian, action, sector.geometry, sector.vibronic,
                    sector.temporal, epsilon, weights=weights)
            self.references[path] = (w, energies)
            return result

        super().__init__(depth, solve)

    def update(self, changed=()):
        dirty = set()
        for path in changed:
            path = tuple(path)
            if len(path) > self.depth or any(i not in (0, 1) for i in path):
                raise ValueError("Invalid sector path")
            dirty.update(path[:i] for i in range(len(path) + 1))
        for path in dirty:
            self.references.pop(path, None)
            self.cache.pop(path, None)
        return super().update()
