import json
from pathlib import Path
import pytest
import torch
from tope.quantum.perc import calibrate_memory as fit
from tope.quantum.perc.memory_dmrg import MemoryDMRG
from tope.quantum.perc.spin_teacher import SpinTeacher


def test_restart_and_analytic_force():
    m = fit.build()
    teacher = MemoryDMRG(m.memory)
    z = torch.tensor([1,1])
    def geom(d):
        return torch.tensor([[0.,0.,0.],[d,0.,0.]], dtype=torch.double)
    teacher(z, geom(.74))
    teacher(z, geom(1.4))
    e, f = teacher(z, geom(.75))
    assert teacher.last_slot == 0 and teacher.hits == 2
    cold = SpinTeacher(0)
    ref, force = cold(z, geom(.75))
    torch.testing.assert_close(e, ref)
    torch.testing.assert_close(f, force, atol=2e-5, rtol=1e-6)
    a, b = m.correlated(lambda z, x: x.new_tensor(1.)).evaluate(z, geom(.75))
    torch.testing.assert_close(a, e)
    torch.testing.assert_close(b, f)
    with pytest.raises(ValueError):
        teacher(z, geom(0))
    assert teacher.clock == 3


def test_bent_open_shell():
    x = torch.tensor([[0.,0.,0.],[.83,.1,0.],[1.7,.5,.2]], dtype=torch.double)
    z = torch.ones(3, dtype=torch.long)
    t = MemoryDMRG(fit.build().memory, ms=1)
    t(z, x*1.01)
    e, f = t(z, x)
    v = torch.tensor([[.1,0.,.2],[.3,.2,.1],[0.,-.4,.2]], dtype=x.dtype)
    cold = SpinTeacher(1)
    h = 1e-5
    numeric = (cold.energy(z, x-h*v)-cold.energy(z, x+h*v))/(2*h)
    assert e.item() == pytest.approx(cold.energy(z, x), abs=1e-7)
    assert (f*v).sum().item() == pytest.approx(numeric, abs=2e-5)
    assert t.hits == 1


def test_checkpoint():
    m = fit.load_h2()
    data = json.loads(Path(fit.__file__).with_name('h2_memory.json').read_text())
    z = torch.tensor([1,1])
    for d, e, f, a, b in data['holdout']:
        x = torch.tensor([[0.,0.,0.],[d,0.,0.]], dtype=torch.double)
        energy, force = m.predict(z, x)
        assert energy.item() == pytest.approx(a, abs=1e-9)
        assert force[1,0].item() == pytest.approx(b, abs=1e-9)
        assert abs(a-e) < .0001 and abs(b-f) < .015
    with pytest.raises(ValueError):
        m.predict(torch.tensor([1,2]), x)
    with pytest.raises(ValueError):
        m.predict(z, x*2)
