"""Adaptive energetic topology for physical systems."""

from .adaptive_topology import AdaptiveCellPotential, AdaptiveComplex, self_consistent_topology
from .energetic_persistence import embedded_persistence, sheaf_persistence
from .hierarchical_incidence import EnergeticSheafModel
from .topological_renormalization import chain_reduce, sparse_chain_reduce

__all__ = [
    "AdaptiveCellPotential", "AdaptiveComplex", "EnergeticSheafModel",
    "chain_reduce", "embedded_persistence", "self_consistent_topology",
    "sheaf_persistence", "sparse_chain_reduce",
]
