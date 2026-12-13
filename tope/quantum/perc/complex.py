"""Arbitrary-order couplings and their separate simplicial closure."""

from dataclasses import dataclass
from itertools import combinations
from math import exp, inf, isfinite

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class Coupling:
    """A physical subset, coefficient and optional independent excess response."""

    sites: tuple[int, ...]
    energy: float
    excess_response: float = 0.0

    def __post_init__(self):
        if not self.sites or tuple(sorted(set(self.sites))) != self.sites:
            raise ValueError("sites must be a nonempty sorted tuple of distinct IDs")
        if not isfinite(self.energy) or not isfinite(self.excess_response):
            raise ValueError("coupling weights must be finite")


def binary_couplings(energies, sites):
    """Return all Möbius coefficients, including the empty baseline.

    energies[mask] is G with bits set for active sites, relative to the
    reference encoded by all zero bits. Uses O(n 2**n) time and O(2**n) space.
    """
    sites = tuple(sites)
    values = np.array(energies, dtype=float, copy=True)
    if len(set(sites)) != len(sites) or values.shape != (1 << len(sites),):
        raise ValueError("expected distinct site IDs and one energy per bit mask")
    if not np.isfinite(values).all():
        raise ValueError("energies must be finite")
    for index in range(len(sites)):
        blocks = values.reshape(-1, 2, 1 << index)
        blocks[:, 1, :] -= blocks[:, 0, :]
    return {
        tuple(sorted(site for index, site in enumerate(sites) if mask & (1 << index))):
        float(value)
        for mask, value in enumerate(values)
    }


def screened_coulomb(q1, q2, distance, permittivity, kappa=0.0):
    """Pair energy in consistent units with absolute permittivity."""
    if distance <= 0 or permittivity <= 0 or kappa < 0:
        raise ValueError("require positive distance and permittivity, and nonnegative kappa")
    return q1 * q2 * exp(-kappa * distance) / (4 * np.pi * permittivity * distance)


class PERC:
    """Persistent Energetic Response Complex of arbitrary-order couplings."""

    def __init__(self, sites, couplings):
        self.sites = tuple(sorted(set(sites)))
        self.couplings = tuple(couplings)
        known = set(self.sites)
        if any(not known.issuperset(c.sites) for c in self.couplings):
            raise ValueError("coupling contains unknown sites")
        if len({c.sites for c in self.couplings}) != len(self.couplings):
            raise ValueError("expected at most one coupling per subset")

    def adaptive_support(self, min_energy=0.0, min_response=0.0, **options):
        """Return the adaptive interaction complex in contiguous site indices.

        self.sites defines the reversible external-ID to internal-index map.
        Physical active cells remain distinct from required closure faces.
        """
        from .adaptive_complex import AdaptiveComplex
        index={site:i for i,site in enumerate(self.sites)}
        return AdaptiveComplex.build(len(index),
            [tuple(index[i] for i in c.sites) for c in self.active(min_energy,min_response)],**options)

    def active(self, min_energy=0.0, min_response=0.0):
        """Select physical cells by two magnitude thresholds."""
        return tuple(
            c for c in self.couplings
            if abs(c.energy) >= min_energy and abs(c.excess_response) >= min_response
        )

    def closure(self, min_energy=0.0, min_response=0.0, *, max_rank=None):
        """Return deterministic cells by rank. max_rank computes a skeleton."""
        if max_rank is not None and max_rank < 0:
            raise ValueError("max_rank must be nonnegative")
        cells = {0: {(site,) for site in self.sites}}
        for coupling in self.active(min_energy, min_response):
            size = len(coupling.sites)
            if max_rank is not None:
                size = min(size, max_rank + 1)
            for count in range(2, size + 1):
                cells.setdefault(count - 1, set()).update(combinations(coupling.sites, count))
        return {rank: tuple(sorted(group)) for rank, group in sorted(cells.items())}

    def membership(self, min_energy=0.0, min_response=0.0):
        """Return physical cells and a [physical cell, site] sparse incidence map."""
        selected = self.active(min_energy, min_response)
        index = {site: position for position, site in enumerate(self.sites)}
        rows, cols = [], []
        for row, coupling in enumerate(selected):
            for site in coupling.sites:
                rows.append(row)
                cols.append(index[site])
        matrix = sparse.coo_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(len(selected), len(self.sites)),
        )
        return selected, matrix

    def persistence(self, min_response=0.0, *, max_rank):
        """Reduce a scalar superlevel filtration over F2 on a bounded skeleton.

        Return (dimension, birth, death) tuples in descending energy threshold
        units. Isolated vertices enter at +inf. A death of None represents
        survival in the specified skeleton. Zero-length intervals are omitted.
        """
        if max_rank < 0:
            raise ValueError("max_rank must be nonnegative")
        scores = {(site,): inf for site in self.sites}
        for coupling in self.active(min_response=min_response):
            weight = abs(coupling.energy)
            for count in range(2, min(len(coupling.sites), max_rank + 1) + 1):
                for face in combinations(coupling.sites, count):
                    scores[face] = max(scores.get(face, 0.0), weight)
        cells = sorted(scores, key=lambda cell: (-scores[cell], len(cell), cell))
        index = {cell: i for i, cell in enumerate(cells)}
        pivots, births, intervals = {}, set(), []
        for position, cell in enumerate(cells):
            column = {
                index[cell[:j] + cell[j + 1:]] for j in range(len(cell))
            } if len(cell) > 1 else set()
            while column:
                pivot = max(column)
                if pivot not in pivots:
                    break
                column ^= pivots[pivot]
            if column:
                pivots[pivot] = column
                births.remove(pivot)
                birth_cell = cells[pivot]
                if scores[birth_cell] > scores[cell]:
                    intervals.append((len(birth_cell) - 1, scores[birth_cell], scores[cell]))
            else:
                births.add(position)
        intervals.extend((len(cells[i]) - 1, scores[cells[i]], None) for i in sorted(births))
        return tuple(intervals)

    @staticmethod
    def boundary(cells, rank):
        """Sparse integer boundary using increasing site IDs as orientation."""
        if rank < 0:
            raise ValueError("rank must be nonnegative")
        lower = {cell: i for i, cell in enumerate(cells.get(rank - 1, ()))}
        upper = cells.get(rank, ())
        rows, cols, signs = [], [], []
        if rank:
            for col, cell in enumerate(upper):
                for position in range(len(cell)):
                    rows.append(lower[cell[:position] + cell[position + 1:]])
                    cols.append(col)
                    signs.append((-1) ** position)
        return sparse.csr_matrix(
            (signs, (rows, cols)), shape=(len(lower), len(upper)), dtype=np.int64,
        )

    @classmethod
    def hodge(cls, cells, rank, metrics=None):
        """Weighted Hodge matrix in orthonormalized cochain coordinates."""
        metrics = {} if metrics is None else metrics

        def normalized_boundary(k):
            boundary = cls.boundary(cells, k)
            rows, cols = boundary.shape
            low = np.asarray(metrics.get(k - 1, np.ones(rows)), dtype=float)
            high = np.asarray(metrics.get(k, np.ones(cols)), dtype=float)
            if (low.shape != (rows,) or high.shape != (cols,)
                    or not np.isfinite(low).all() or not np.isfinite(high).all()
                    or np.any(low <= 0) or np.any(high <= 0)):
                raise ValueError("expected positive finite diagonal metrics")
            return boundary.multiply(np.sqrt(low)[:, None]).multiply(1 / np.sqrt(high))

        down, up = normalized_boundary(rank), normalized_boundary(rank + 1)
        return (down.T @ down + up @ up.T).tocsr()
