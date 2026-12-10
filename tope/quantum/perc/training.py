"""Reference label contracts and grouped splitting for operator learning."""
from dataclasses import dataclass
from typing import Mapping
import hashlib
import torch


@dataclass(frozen=True)
class Provenance:
    dataset: str
    record_id: str
    group: str
    method: str
    basis: str
    fidelity: int
    units: Mapping[str,str]


def split_group(group, *, seed=0):
    """Group by molecule/reaction/trajectory family, not individual frames."""
    if not group: raise ValueError("missing leakage-control group")
    n=int.from_bytes(hashlib.sha256(f"{seed}:{group}".encode()).digest()[:8],"big")/2**64
    return "train" if n<.8 else "validation" if n<.9 else "test"


def masked_loss(predictions, targets, weights):
    """Only supervised heads enter the loss; finite entries define masks."""
    losses={}
    for key,target in targets.items():
        if key not in predictions or key not in weights: continue
        pred=predictions[key]
        if pred.shape!=target.shape: raise ValueError("label shape mismatch")
        mask=torch.isfinite(target)
        if mask.any(): losses[key]=weights[key]*(pred[mask]-target[mask]).abs().square().mean()
    if not losses: raise ValueError("no supervised labels")
    return sum(losses.values()),losses


DATASET_MANIFEST={
    "OMol25":("https://huggingface.co/facebook/OMol25",("energy","forces")),
    "SPICE":("https://github.com/openmm/spice-dataset",("energy","forces")),
    "Transition1x":("https://www.nature.com/articles/s41597-022-01870-w",("energy","forces")),
    "HORM":("https://www.nature.com/articles/s41597-025-06350-5",("hessian",)),
    "QH9":("https://zenodo.org/records/8274793",("hamiltonian",)),
}
