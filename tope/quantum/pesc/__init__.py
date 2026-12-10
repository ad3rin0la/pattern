"""Compatibility namespace for PERC with optional QM/MM integrations."""

from ..perc import *  # noqa: F401,F403
from ..perc import PERC as PESC
from ..perc import __all__ as _perc_all
from .qmmm import (
    Block2Adapter,
    ElectronicCCANNAdapter,
    HigherOrderEmbedding,
    QMResult,
    ReactiveHamiltonian,
)

__all__ = [
    *_perc_all,
    "PESC",
    "Block2Adapter",
    "ElectronicCCANNAdapter",
    "HigherOrderEmbedding",
    "QMResult",
    "ReactiveHamiltonian",
]
