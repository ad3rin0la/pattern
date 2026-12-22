import torch
import pytest
from tope.quantum.perc import ManyBodyInteraction, orbital_paired_ci
from tope.quantum.perc.electronic import rhf
from tope.quantum.perc.open_shell import uhf
from tope.quantum.perc import integrals


def test_three_body():
    s = torch.eye(2,dtype=torch.double)
    h = torch.diag(s.new_tensor([-2.,-1.]))
    t = [0,1,2]
    g = torch.tensor(.12,dtype=torch.double,requires_grad=True)
    op = ManyBodyInteraction(2, [(t,t,g)])
    result = uhf(h,op,s,3,spin=1)
    assert result.energy.item() == pytest.approx(-4.88)
    assert torch.autograd.grad(result.energy,g)[0].item() == pytest.approx(1.)
    assert rhf(h,op,s,4).energy.item() == pytest.approx(-5.88)
    assert orbital_paired_ci(h,op,s,4)[0].item() == pytest.approx(-5.88)


def test_pair_transfer():
    s = torch.eye(2,dtype=torch.double)
    h = torch.diag(s.new_tensor([-1.,1.]))
    op = ManyBodyInteraction(2,[([0,1],[2,3],.4)])
    e = orbital_paired_ci(h,op,s,2)[0]
    assert e.item() == pytest.approx(-(4+.04)**.5)


def test_molecular_bypass(monkeypatch):
    def fail(*args):
        raise AssertionError("unexpected Coulomb build")
    monkeypatch.setattr(integrals,'_repulsion',fail)
    op = ManyBodyInteraction(2,[([0,1],[0,1],.1),([2,3],[2,3],.1)])
    result = integrals.molecular_rhf([1,1],[[0,0,0],[0,0,1.4]],eri_format=op)
    assert result.residual < 1e-9


def test_field():
    t = [0,1,2]
    op = ManyBodyInteraction(2,[(t,t,.3),(t,[0,3,2],.2)])
    p = torch.tensor([[1.,.2],[.2,.8]],dtype=torch.double)
    s = torch.eye(2,dtype=p.dtype)
    direction = p.flip(0).flip(1)
    fd = (op.energy(p+1e-5*direction,s)-op.energy(p-1e-5*direction,s))/2e-5
    torch.testing.assert_close(fd,(op.field(p,s)*direction).sum())


def test_no_implicit_coulomb(monkeypatch):
    from tope.quantum.perc.open_shell import molecular_uhf
    monkeypatch.setattr(integrals, "molecular_integrals", lambda *a, **k: pytest.fail("integrals requested"))
    for solver, options in [(integrals.molecular_rhf,{}),(molecular_uhf,{"spin":0})]:
        with pytest.raises(TypeError, match="ManyBodyInteraction"):
            solver([2], [[0.,0.,0.]], **options)


def test_manybody_embedding_and_warm_start():
    from tope.quantum.perc.embedding import polarizable_rhf
    from tope.quantum.perc.compression.predictive import warm_start_rhf
    z = [1,1]
    r = torch.tensor([[0.,0.,0.],[0.,0.,1.4]],dtype=torch.double)
    op = ManyBodyInteraction(2,[(t,t,.1) for t in [(0,1),(2,3)]])
    ints = integrals.molecular_integrals(z,r,eri_format=op)
    hf = integrals.molecular_rhf(z,r,interaction=op)
    warm,_,used = warm_start_rhf(hf,ints,r,ints,r)
    assert used
    torch.testing.assert_close(warm.energy,hf.energy)
    out = polarizable_rhf(z,r,[[4.,0.,.7]],[.1],interaction=op)
    assert torch.isfinite(out[0])
