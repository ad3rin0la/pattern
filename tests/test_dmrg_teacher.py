import json
from pathlib import Path
import unittest
import torch
from tope.quantum.perc.dmrg_teacher import DMRGTeacher
from tope.quantum.perc.hydrogen import HydrogenCCANN
from tope.quantum.perc.mlip import PERCMLIP


class TestTeacher(unittest.TestCase):
    def test_checkpoint(self):
        model = HydrogenCCANN().double()
        path = Path(__file__).resolve().parents[1]/"benchmarks/perc_h2/h2.json"
        state = json.loads(path.read_text())
        model.load_state_dict({k: torch.tensor(v, dtype=torch.double) for k,v in state.items()})
        z = torch.ones(2, dtype=torch.long)
        x = torch.tensor([[0.,0.,0.],[.74,0.,0.]], dtype=torch.double)
        ref, force = DMRGTeacher()(z,x)
        self.assertAlmostEqual(ref.item(), -30.9471, places=3)
        e, f = PERCMLIP(model).evaluate(z,x)
        self.assertLess(abs(e-ref).item(), .01)
        self.assertLess((force-f).abs().max().item(), .2)
