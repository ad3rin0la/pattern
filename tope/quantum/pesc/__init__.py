"""Compatibility namespace for the renamed PERC package."""

from ..perc import *  # noqa: F401,F403
from ..perc import PERC as PESC
from ..perc import __all__ as _perc_all

__all__ = [*_perc_all, "PESC"]
