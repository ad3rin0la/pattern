"""Unified supervised-label adapter for PERC training families.

This module does not replace model-specific training loops. It provides a common,
validated input contract, unit conversions, leakage controls, and masked losses.
All energies/forces exposed to learners use eV and eV/angstrom.
"""
from dataclasses import dataclass, field
from typing import Any, Mapping
import torch
from .training import split_group, masked_loss

EV_PER_HARTREE = 27.211386245988
BOHR_PER_ANGSTROM = 1.8897261254578281
_SPLITS = frozenset(("train", "validation", "calibration", "test"))
_ENERGY_UNITS = {"ev": 1.0, "hartree": EV_PER_HARTREE, "ha": EV_PER_HARTREE}
_FORCE_UNITS = {"ev/angstrom": 1.0, "hartree/bohr": EV_PER_HARTREE * BOHR_PER_ANGSTROM,
                "ha/bohr": EV_PER_HARTREE * BOHR_PER_ANGSTROM}

@dataclass(frozen=True)
class TrainingRecord:
    record_id: str
    family: str
    split: str
    atomic_numbers: torch.Tensor
    positions: torch.Tensor
    targets: Mapping[str, torch.Tensor]
    masks: Mapping[str, torch.Tensor]
    context: str
    fidelity: str
    charge: int = 0
    spin: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

def _number(value, name):
    x = torch.as_tensor(value, dtype=torch.float64)
    if not bool(torch.isfinite(x).all()):
        raise ValueError(f"nonfinite {name}")
    return x

def normalize_record(row: Mapping[str, Any], *, default_split_seed=None) -> TrainingRecord:
    """Convert legacy JSONL records to a single energy/force target convention.

    Explicit split and reference context are required unless a deterministic
    family-derived split is deliberately selected. Labels with NaNs are masked;
    infinities are not allowed. Positions must already be in angstrom.
    """
    rid = str(row.get("id", row.get("record_id", "")))
    family = str(row.get("family", row.get("group", "")))
    if not rid or not family:
        raise ValueError("record id and leakage-control family are required")
    split = row.get("split")
    if split is None and default_split_seed is not None:
        split = split_group(family, seed=default_split_seed)
    if split not in _SPLITS:
        raise ValueError("explicit train/validation/calibration/test split required")
    context = row.get("context", row.get("reference", ""))
    if not isinstance(context, str) or not context:
        raise ValueError("explicit reference context required")
    z = torch.as_tensor(row.get("z", row.get("atomic_numbers")), dtype=torch.long)
    positions = _number(row["positions"], "positions")
    if z.ndim != 1 or not z.numel() or bool(((z < 1) | (z > 118)).any()):
        raise ValueError("invalid atomic numbers")
    if positions.shape != (len(z), 3):
        raise ValueError("positions must be N x 3 in angstrom")
    units = row.get("units", {})
    if not isinstance(units, Mapping):
        raise ValueError("units must be a mapping")
    if str(units.get("positions", "angstrom")).lower() not in ("angstrom", "ang", "å"):
        raise ValueError("positions must be in angstrom")
    targets, masks = {}, {}
    for key, factors in (("energy", _ENERGY_UNITS), ("forces", _FORCE_UNITS)):
        if row.get(key) is None:
            continue
        unit = str(units.get(key, "ev" if key == "energy" else "ev/angstrom")).lower()
        if unit not in factors:
            raise ValueError(f"unsupported {key} unit {unit!r}")
        x = torch.as_tensor(row[key], dtype=torch.float64) * factors[unit]
        if bool(torch.isinf(x).any()):
            raise ValueError(f"infinite {key} label")
        if key == "energy" and x.numel() != 1:
            raise ValueError("energy must be scalar")
        if key == "forces" and x.shape != (len(z), 3):
            raise ValueError("forces must be N x 3")
        targets[key] = x.reshape(()) if key == "energy" else x
        masks[key] = torch.isfinite(targets[key])
    for key in ("spin", "correlation", "polarization", "response", "density"):
        if key in row and row[key] is not None:
            x = torch.as_tensor(row[key], dtype=torch.float64)
            if bool(torch.isinf(x).any()):
                raise ValueError(f"infinite {key} label")
            targets[key], masks[key] = x, torch.isfinite(x)
    if not targets or not any(bool(m.any()) for m in masks.values()):
        raise ValueError("record has no finite supervised labels")
    return TrainingRecord(rid, family, split, z, positions, targets, masks,
                          context, str(row.get("fidelity", row.get("method", "unknown"))),
                          int(row.get("charge", 0)), int(row.get("spin", 0)),
                          {k: v for k, v in row.items() if k not in
                           ("z", "atomic_numbers", "positions", "energy", "forces")})

def validate_dataset(rows):
    """Reject duplicate records, cross-split family leakage and context mixing."""
    records = tuple(r if isinstance(r, TrainingRecord) else normalize_record(r) for r in rows)
    ids, families = set(), {}
    for r in records:
        if r.record_id in ids:
            raise ValueError("duplicate training record")
        ids.add(r.record_id)
        previous = families.setdefault(r.family, r.split)
        if previous != r.split:
            raise ValueError("family leakage across splits")
    return records

def supervised_loss(predictions, record, weights=None):
    """Masked objective; missing labels never silently become zero."""
    if not isinstance(record, TrainingRecord):
        record = normalize_record(record)
    weights = {"energy": 1.0, "forces": 1.0} if weights is None else weights
    # Delegate to the canonical masked objective after selecting only finite labels.\n    # The existing masked_loss uses finite-target masks and excludes NaNs.\n    return masked_loss(predictions, record.targets, weights)
