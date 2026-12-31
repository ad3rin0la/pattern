"""Compatibility imports for releases that shipped PERC inside ToPE.

Use perc for the physical engine and perc.tope for the optional application.
"""
import sys
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.util import find_spec, spec_from_loader

from perc import __version__

# Match whole path components. The two compression and training packages
# have different APIs, so only the old quantum.perc subtree maps to the root.
_SHARED = {"quantum", "geometry", "simulation", "_core", "__version__"}


class _LegacyImport(MetaPathFinder, Loader):
    """Resolve old paths lazily, sharing the canonical module and class objects."""

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith("tope."):
            return None
        parts = fullname.split(".")[1:]
        if parts[:2] == ["quantum", "perc"]:
            parts = parts[2:]
        elif parts[0] not in _SHARED:
            parts.insert(0, "tope")
        canonical = ".".join(["perc", *parts])
        source = find_spec(canonical)
        if source is None:
            return None
        spec = spec_from_loader(fullname, self, is_package=source.submodule_search_locations is not None)
        spec.loader_state = canonical
        return spec

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        # Replace the temporary module so the real module retains its own spec.
        sys.modules[module.__name__] = import_module(module.__spec__.loader_state)


sys.meta_path.insert(0, _LegacyImport())


def __getattr__(name):
    if name in _SHARED:
        return import_module(f"tope.{name}")
    if name.startswith("__") and name != "__all__":
        raise AttributeError(name)
    return getattr(import_module("perc.tope"), name)
