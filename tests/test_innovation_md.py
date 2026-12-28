import pytest
import torch
from tope.quantum.perc.innovation_md import TemporalGenerator, InnovationProvider, PolarizableBonds
from tope.quantum.perc.portable_response import portable_correct
from tope.quantum.perc.resident_md import ResidentVerlet, RHFProvider
from tope.quantum.perc.execution import Execution


@pytest.mark.parametrize("device", ["cpu","cuda","mps"])
def test_packed(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    torch.manual_seed(2)
    a = torch.diag_embed(torch.arange(1.,6.).repeat(2,1))
    b = torch.randn(2,5,12)
    b[0] = 0
    out = portable_correct(a.to(device),b.to(device),b.to(device)*0,limit=1)
    assert out.ranks.tolist() == [0,1]
    assert out.fallback[1].any() and not out.fallback[0].any()
    torch.testing.assert_close(out.state.cpu(),torch.linalg.solve(a,b),atol=1e-5,rtol=0)
    model = TemporalGenerator(5,3,8,2).to(device)
    provider = InnovationProvider(model,PolarizableBonds([(0,1)],[1.],.2),portable=True,tol=1e-5)
    r = torch.tensor([[0.,0.,0.],[0.,0.,2.]],device=device)
    _,_,old = provider(r,None)
    _,_,new = provider(r,old)
    assert new.memory.links.sum() > 0


def test_trajectory():
    torch.manual_seed(5)
    model = TemporalGenerator(5,3,8,2,slots=4).double()
    build = PolarizableBonds([(0,1),(1,2)],[.5,.3],.2,2)
    provider = InnovationProvider(model,build,portable=True,tol=1e-10)
    md = ResidentVerlet(Execution("cpu"),provider,[1.]*3,.01)
    initial = md.initialize([[0.,0.,0.],[1.,0.,0.],[1.,2.,0.]],[[0.]*3]*3)
    expected = torch.tensor([[.1,0.,0.],[-.1,.036/32,0.],[0.,-.036/32,0.]],dtype=torch.double)
    torch.testing.assert_close(initial.forces,expected)
    for _ in range(10):
        current = md.step()
    assert abs(current.total-initial.total) < 1e-7
    mem = current.electronic.memory
    assert mem.links.sum() > 0 and not mem.links.diagonal(dim1=1,dim2=2).any()
    assert initial.electronic.memory.links.sum() == 0
    e,f,_ = provider(current.positions,None)
    torch.testing.assert_close(f,current.forces)
    torch.testing.assert_close(e,current.potential)
    provider.options['tol'] = -1.
    with pytest.raises(ValueError):
        md.step()
    assert md.state is current


def test_rhf_plus_external_response():
    run = Execution("cpu")
    model = TemporalGenerator(5,3,8,2).double()
    provider = InnovationProvider(model,PolarizableBonds([(0,1)],[.1],.1),
                                  RHFProvider([1,1],run),tol=1e-10)
    md = ResidentVerlet(run,provider,[1836.,1836.],.1)
    start = md.initialize([[0.,0.,0.],[0.,0.,1.4]],[[0.]*3]*2)
    end = md.step()
    assert end.electronic.base.residual <= 1e-10
    assert abs(end.total-start.total) < 1e-7


def test_training_and_exact_replay():
    from tope.quantum.perc.innovation_md import sequence_loss
    model = TemporalGenerator(5,3,8,2).double()
    build = PolarizableBonds([(0,1)],[1.],.5)
    r = torch.tensor([[0.,0.,0.],[1.,0.,0.]],dtype=torch.double)
    inputs = build(r)
    sequence_loss(model,[(inputs,inputs[1]*.5)]*4).backward()
    assert model.interface.weight.grad.norm() > 0
    provider = InnovationProvider(model,build,tol=1e-10)
    _,_,first = provider(r,None)
    _,_,second = provider(r,first)
    assert second.response.ranks.item() == 0


def test_hubbard_block():
    from tope.quantum.perc.block_discovery import discover
    from tope.quantum.perc.state_continuation import hubbard_chain
    base,bias,_ = hubbard_chain()
    h = torch.tensor(base)
    seed = torch.linalg.eigh(h)[1][:,:1]
    batch = h + torch.tensor([0.,.6,.6,.6])[:,None,None]*torch.tensor(bias)
    first = discover(batch,seed)
    assert sum(map(len,first.batches)) == 1
    replay = discover(batch,first.basis)
    assert not replay.batches
    torch.testing.assert_close(replay.energies,torch.linalg.eigvalsh(batch)[:,0])


def test_block_independent_and_crossing():
    from tope.quantum.perc.block_discovery import discover
    h = torch.eye(3,dtype=torch.double).repeat(3,1,1)
    h[0,0,1] = h[0,1,0] = .2
    h[1,0,2] = h[1,2,0] = .3
    h[2,1,1] = -1
    out = discover(h,torch.eye(3,dtype=h.dtype)[:,:1],ceiling=.99)
    assert len(out.batches[0]) == 2
    torch.testing.assert_close(out.energies,torch.linalg.eigvalsh(h)[:,0])
