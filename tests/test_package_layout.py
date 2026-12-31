"""Public API, optional feature boundary, and pre-migration imports."""

import subprocess
import sys
from importlib import import_module


def test_core_without_tope_dependencies():
    # Run in a fresh interpreter so other tests cannot preload the optional stack.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
for name in ("torch_geometric", "torch_scatter", "torch_sparse", "Bio",
             "sklearn", "pandas", "pyarrow", "requests"):
    sys.modules[name] = None

import perc
from perc import PERC, PERCMLIP
from perc.quantum import molecular_rhf
from perc.simulation import MatrixProductState
from perc.topology import AdaptiveComplex
assert "tope" not in sys.modules
assert "perc.tope" not in sys.modules
assert molecular_rhf is perc.molecular_rhf
assert AdaptiveComplex is perc.AdaptiveComplex

from tope.quantum.perc import PERC as OldPERC
from tope.quantum.perc.mlip import PERCMLIP as OldMLIP
assert PERC is OldPERC and PERCMLIP is OldMLIP
assert "perc.tope" not in sys.modules
""",
        ],
        check=True,
    )


def test_legacy_paths_share_modules():
    import tope
    from perc.tope import ToPEModel

    assert tope.ToPEModel is ToPEModel
    for old, new in [
        ("tope.models.tope_model", "perc.tope.models.tope_model"),
        ("tope.quantum.gauge_connection", "perc.quantum.gauge_connection"),
        ("tope.quantum.perc.compression.cholesky", "perc.compression.cholesky"),
        ("tope.compression", "perc.tope.compression"),
        ("tope.simulation.tensor_network", "perc.simulation.tensor_network"),
    ]:
        module = import_module(old)
        assert module is import_module(new)
        assert module.__spec__.name == new
