import pytest
torch = pytest.importorskip("torch")
from tope.quantum.perc import TensorFieldConfig, TensorFieldNetwork, PERCSolver, PERCMLIP


def model():
    torch.manual_seed(381)
    return TensorFieldNetwork(TensorFieldConfig(channels=3, width=8, max_neighbors=8, iterations=100)).double()


def test_field_conservative_equivariant_and_training():
    net = model()
    z = torch.tensor([8, 1, 1])
    r = torch.tensor([[0.,0.,0.],[.8,.5,0.],[-.6,.7,.2]], dtype=torch.double)
    e,f,d = net.energy_forces(z,r,create_graph=True)
    assert d["reference_calls"] == 0 and d["field_residual"] < 1e-8
    assert f.shape == r.shape and torch.isfinite(f).all()
    assert f.sum(0).abs().max() < 1e-10
    q,_ = torch.linalg.qr(torch.randn(3,3,dtype=r.dtype))
    ep,fp,_ = net.energy_forces(z,r@q+3)
    torch.testing.assert_close(ep,e,atol=1e-9,rtol=0)
    torch.testing.assert_close(fp,f@q,atol=1e-9,rtol=0)
    perm = torch.tensor([2,0,1])
    ep,fp,_ = net.energy_forces(z[perm],r[perm])
    torch.testing.assert_close(ep,e,atol=1e-9,rtol=0)
    torch.testing.assert_close(fp,f[perm],atol=1e-9,rtol=0)
    dx = torch.zeros_like(r); dx[1,0] = 1e-5
    fd = -(net(z,r+dx)-net(z,r-dx))/(2e-5)
    torch.testing.assert_close(fd,f[1,0],atol=2e-8,rtol=1e-5)
    loss = net.loss((z,r,e.detach()+1,f.detach()+.1))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_dispatch_and_size_consistency(monkeypatch):
    import tope.quantum.perc.integrals as ints
    def forbidden(*args, **kwargs):
        raise AssertionError("reference unexpectedly called")
    monkeypatch.setattr(ints, "molecular_integrals", forbidden)
    net = model()
    z = torch.tensor([1,1])
    r = torch.tensor([[0.,0.,0.],[.8,0.,0.]],dtype=torch.double)
    with pytest.raises(ValueError):
        PERCSolver(net, reference="test")
    solver = PERCSolver(net, reference="synthetic test zero", trained=True)
    a = solver.solve(z,r)
    assert a.method == "tensor_field" and a.diagnostics["reference_calls"] == 0
    b = solver.solve(z.repeat(2),torch.cat((r,r+20)))
    torch.testing.assert_close(b.energy,2*a.energy,atol=1e-9,rtol=0)
    torch.testing.assert_close(b.forces,a.forces.repeat(2,1),atol=1e-9,rtol=0)
    e,f = PERCMLIP(net).evaluate(z,r)
    torch.testing.assert_close(e,a.energy)
    torch.testing.assert_close(f,a.forces)
    with pytest.raises(ValueError):
        solver.solve(z,r,charge=1)


def test_cutoff_continuity_and_budget():
    net = model()
    z = torch.tensor([1,1])
    r = torch.zeros(2,3,dtype=torch.double)
    r[1,0] = net.config.cutoff - 1e-5
    e,f,_ = net.energy_forces(z,r)
    r[1,0] += 2e-5
    ep,fp,_ = net.energy_forces(z,r)
    torch.testing.assert_close(ep,e,atol=1e-10,rtol=0)
    assert f.abs().max()<1e-8 and fp.abs().max()<1e-10
    with pytest.raises(ValueError,match="neighbor budget"):
        net(torch.ones(10,dtype=torch.long),torch.zeros(10,3,dtype=torch.double))
