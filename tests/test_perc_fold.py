import torch
import pytest

from tope.quantum.perc.folding import ContactMap, DMRGReference, PERCFold
from tope.quantum.perc.mlip import PERCMLIP


class Free:
    def predict(self, z, r):
        return r.new_zeros(()), torch.zeros_like(r)


z = torch.ones(4, dtype=torch.long)
x = torch.tensor([[0.,0,0],[1,2,0],[3,2,0],[4,0,0]], dtype=torch.double)
contacts = ContactMap.build(x, range(4))
r = x * 1.2


def test_verlet():
    args = z, r, torch.zeros_like(r), r.new_full((4,), 12.), .1, 20
    plain = list(PERCMLIP(Free()).trajectory(*args))
    neutral = list(PERCFold(Free(), contacts).sample(*args))
    assert len(neutral) == 21
    for a, b in zip(plain, neutral):
        torch.testing.assert_close(a[0], b.positions)
    frames = list(PERCFold(Free(), contacts, strength=.1).sample(*args))
    assert frames[-1].contact_fraction > frames[0].contact_fraction
    assert frames[-1].radius_of_gyration < frames[0].radius_of_gyration


def test_switch_and_bias():
    # Substitute a deterministic solver to isolate adapter and switching forces.
    reference = DMRGReference(lambda z, r: dict(positions=r),
                              lambda result, z, r: result,
                              lambda positions: (positions.new_tensor(.2),
                                                 torch.zeros_like(positions)))
    engine = PERCFold(Free(), contacts, strength=.03,
                      reference=reference, score=contacts.score)
    e, f = engine.evaluate(z, r)
    assert e.item() == pytest.approx(.085)
    h = 1e-5
    for delta, force in zip(torch.eye(r.numel()).double().reshape(-1, *r.shape),
                            f.flatten()):
        fd = (engine.evaluate(z, r-h*delta)[0]-engine.evaluate(z, r+h*delta)[0])/(2*h)
        torch.testing.assert_close(force, fd, atol=1e-8, rtol=0)
    rot = r.new_tensor([[0,1,0],[-1,0,0],[0,0,1]])
    er, fr = engine.evaluate(z, r@rot+7)
    torch.testing.assert_close(e, er)
    torch.testing.assert_close(f@rot, fr)


def test_selection():
    with pytest.raises(ValueError):
        ContactMap.build(x, [0, 1, 1, 3])
    with pytest.raises(ValueError):
        ContactMap.build(x, range(4), cutoff=1)
