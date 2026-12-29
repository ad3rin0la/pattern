import pytest
import torch
from tope.quantum.perc.training_unified import (
    EV_PER_HARTREE, BOHR_PER_ANGSTROM, normalize_record,
    validate_dataset, supervised_loss,
)

def row(**kw):
    return dict(id="a", family="water", split="train", z=[8,1,1],
                positions=[[0,0,0],[0.96,0,0],[0,0.96,0]],
                context="RHF/STO-3G/absolute", energy=-1.5, **kw)

def test_units_and_masks():
    r = normalize_record(row(units=dict(energy="hartree", forces="hartree/bohr"),
                             forces=[[1,2,3],[float("nan"),0,0],[0,0,0]]))
    torch.testing.assert_close(r.targets["energy"], torch.tensor(-1.5 * EV_PER_HARTREE, dtype=torch.float64))
    assert r.masks["forces"].sum() == 8
    pred = {"energy": r.targets["energy"] + 1, "forces": torch.zeros((3,3),dtype=torch.double)}
    loss, parts = supervised_loss(pred, r)
    assert torch.isfinite(loss) and all(torch.isfinite(v) for v in parts.values())

def test_reject_leakage_duplicates():
    with pytest.raises(ValueError, match="duplicate"):
        validate_dataset([row(),row()])
    with pytest.raises(ValueError, match="leakage"):
        validate_dataset([row(),dict(row(), id="b", split="test")])

def test_reject_unknown_units_and_missing_metadata():
    with pytest.raises(ValueError,match="unit"):
        normalize_record(row(units={"energy":"kelvin"}))
    with pytest.raises(ValueError,match="reference context"):
        normalize_record(dict(row(),context=""))
    with pytest.raises(ValueError,match="infinite"):
        normalize_record(dict(row(), energy=float("inf")))
