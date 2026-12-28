import torch
import pytest
from tope.quantum.perc.joint_history import JointHistoryProvider
from tope.quantum.perc.state_continuation import hubbard_chain


@pytest.mark.parametrize('p',[2,16,64])
def test_histories(p):
    h, b, _ = hubbard_chain()
    h, b = torch.tensor(h), torch.tensor(b)
    e, v = torch.linalg.eigh(h)
    x = torch.tensor([0., .01], dtype=h.dtype).repeat(2,p//2)
    def build(r):
        return h+r[...,None,None]*b, e[1]-6*r.abs()
    provider = JointHistoryProvider(build,'half',v[:,:1])
    energy, force, first = provider(x)
    assert first.full_solves == 1
    _, _, replay = provider(x.flip(1),first)
    assert replay.full_solves == 0
    y = x.clone().requires_grad_()
    ref = torch.linalg.eigvalsh(build(y)[0])[...,0].sum()/p
    torch.testing.assert_close(energy,ref)
    torch.testing.assert_close(force,-torch.autograd.grad(ref,y)[0])
    assert first.energy_bound < 1e-12


def test_crossing():
    q = torch.eye(3,dtype=torch.double)[:,:1]
    x = torch.tensor([2.,-1.,3.],dtype=q.dtype)
    for lower in (0., None):
        provider = JointHistoryProvider(lambda r: (r.diag()[None,None],lower),'a',q)
        energy, force, out = provider(x)
        assert out.full_solves == 1 and energy == -1 and force[1] == -1
        provider.frame = 'b'
        with pytest.raises(ValueError):
            provider(x,out)


def test_distinct_paths_share_one_innovation():
    q = torch.eye(4,dtype=torch.double)
    def build(r):
        coupling = torch.outer(q[0],q[1]) + torch.outer(q[1],q[0])
        return torch.diag(q.new_tensor([0,1,2,3])) + r[...,None,None]*coupling, 1.
    provider = JointHistoryProvider(build,'aligned',q[:,:1])
    old = None
    for step in range(2):
        x = torch.linspace(.01,.9,128,dtype=q.dtype).reshape(2,64)+step
        energy, force, old = provider(x,old)
        assert old.full_solves == 1-step
        root = (1+4*x.square()).sqrt()
        torch.testing.assert_close(energy,(1-root).sum()/128)
        torch.testing.assert_close(force,2*x/root/64)


def test_temple_bound_for_approximate_state():
    q = torch.eye(2,dtype=torch.double)
    x = q.new_tensor(.001)
    def build(r):
        return (q[1].diag()+r*q.flip(0))[None,None], 1.
    energy, _, out = JointHistoryProvider(build,'a',q[:,:1],tol=.01)(x)
    assert out.full_solves == 0
    assert 0 < energy-torch.linalg.eigvalsh(build(x)[0]).min() <= out.energy_bound
