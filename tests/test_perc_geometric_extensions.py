import torch
from tope.quantum.perc.geometric import SCFMemory, orbital_paired_ci
from tope.quantum.perc.electronic import rhf
from tope.quantum.perc.open_shell import uhf
from tope.quantum.perc import ManyBodyInteraction
import pytest


def system():
    h = torch.tensor([[-.4,-1.],[-1.,.4]], dtype=torch.double)
    v = ManyBodyInteraction(2, [(t,t,1.) for t in [(0,1),(2,3)]])
    return h,v,torch.eye(2,dtype=h.dtype)


def test_reject_coulomb():
    h,_,s = system()
    dense = h.new_zeros((2,)*4)
    for solver, options in [(rhf,{}),(uhf,{"spin":0}),(orbital_paired_ci,{})]:
        with pytest.raises(TypeError, match="ManyBodyInteraction"):
            solver(h,dense,s,2,**options)


def test_controller_green():
    h,v,s = system()
    model = SCFMemory().double()
    before = model.memory.M.clone()
    result = rhf(h, v, s, 2, controller=model,
                 incidence=h.new_tensor([[.3,-.3]]))
    assert not torch.equal(before, model.memory.M)
    torch.testing.assert_close(result.energy, rhf(h,v,s,2).energy)
    model(h.new_ones(3)).backward()
    assert model.head.weight.grad.isfinite().all()


def test_open():
    h,v,s = system()
    for count in (1,3):
        result = uhf(h,v,s,count,spin=1)
        torch.testing.assert_close(result.energy, uhf(h,v,s,count,spin=1,update="density").energy)
        torch.testing.assert_close(result.density @ result.density, result.density)


def test_paired():
    h,v,s = system()
    energy,c,states,coeff,grad = orbital_paired_ci(h,v,s,2)
    exact = torch.linalg.eigvalsh(torch.kron(h,s)+torch.kron(s,h)+
                                 torch.diag(h.new_tensor([1,0,0,1])))[0]
    torch.testing.assert_close(energy, exact, atol=1e-9, rtol=0)
    assert energy < rhf(h,v,s,2).energy


def test_green_action():
    from tope.quantum.perc.geometric import green_step
    h,v,s = system()
    q = s[:,:1]
    t = h.new_tensor([[.8],[.6]])
    free = green_step(q,t,s,s,h.new_zeros(1,2),.25)
    screened = green_step(q,t,s,s,h.new_tensor([[1.,-1.]]),.25)
    assert screened[1].abs() < free[1].abs()
    torch.testing.assert_close(screened.T@screened,s[:1,:1])
