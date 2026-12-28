import pytest
import torch
from tope.quantum.perc import PERCSolver
from tope.quantum.perc.quantum_attention import (
    QuantumAttention, allocate, connected_fragments, renew, spectral_target
)


def network():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return QuantumAttention([[1.]]*4, [(1,2),(2,1)], ((0,1),(2,3))).double()


def calibrate(model,r):
    p=model(r).detach()
    gap=1.-torch.logsumexp(10*p,-1)/10
    assert gap.item()>0
    x=p.expand(10,-1,-1)
    model.calibrate(x,x+gap)


def test_native_attention_force():
    z=[1]*4;solver=PERCSolver()
    R=torch.tensor([[0.,0.,0.],[0.,0.,.74],[0.,0.,3.],[0.,0.,3.74]],dtype=torch.double)
    def residual(qm,r):
        mm=[i for i in range(4) if i not in qm]
        f=torch.zeros_like(r)
        if not mm:return r.new_zeros(()),f
        a=solver.solve_fixed([1]*len(mm),r[mm],method="rhf")
        f[mm]=a.forces
        return a.energy,f
    def ref(r):
        a=solver.solve_fixed(z,r,method="rhf")
        return a.energy,a.forces
    model=network()
    policy=solver.adaptive_qmmm(z,attention=model,core=[0,1],fragments=[[2,3]],fragment_charges=[0,0],
      atomic_mm_charges=[0.]*4,mm_residual=residual,anchor=0,inner=2.,outer=5.,
      reference=ref,energy_tol=1.,force_tol=1.)
    with pytest.raises(ValueError, match="uncalibrated"):
        policy.evaluate(R)
    calibrate(model,R)
    a=policy.evaluate(R)
    assert a.audit.accepted
    assert a.transition_forces.norm() > 0
    assert len(a.active)==2 and abs(float(a.weights.sum())-1)<1e-12
    h=1e-4;d=torch.zeros_like(R);d[2,2]=h
    fd=-(policy.evaluate(R+d).energy-policy.evaluate(R-d).energy)/(2*h)
    torch.testing.assert_close(a.forces[2,2],fd,atol=1e-5,rtol=1e-4)


def test_graph_and_training():
    bonds=[(0,1,2),(1,2,1),(2,3,1)]
    assert connected_fragments(4,bonds,[(1,2)])[0]==((0,1),(2,3))
    assert connected_fragments(5,bonds,cooperative=[(3,4)])[0]==((0,1,2,3,4),)
    with pytest.raises(ValueError):
        connected_fragments(4,bonds,[(0,1)])
    model=network()
    r=torch.randn(4,3,dtype=torch.double)
    torch.testing.assert_close(model(r),model(-r+2))
    model(r).sum().backward()
    assert model.message[0].weight.grad.norm()>0
    x=torch.zeros(10,1,3)
    model.calibrate(x,x+torch.arange(10)[:,None,None],alpha=.2)
    assert model.margin==8


@pytest.mark.parametrize("device", ["cpu"]+(["cuda"] if torch.cuda.is_available() else []))
def test_renewal(device):
    I=torch.eye(2,device=device)
    assert spectral_target(I[:,:1],I)==1
    errors=I.new_zeros(2,5,3)
    errors[1,:4]=2
    costs=errors.new_ones(errors.shape)
    level=allocate(errors,costs)
    assert level.tolist()==[0,4]
    assert (allocate(errors+2,costs)==-1).all()
    args=(level,100*I,I,I,I,I,lambda x,k:(x-I[0]).norm(dim=-1),1e-6)
    with pytest.raises(RuntimeError):
        renew(*args,{"geometric_dmrg":lambda idx,x:x})
    x,mask=renew(*args,{"geometric_dmrg":lambda idx,x:I[:1]})
    assert mask.tolist()==[False,True]
    torch.testing.assert_close(x,I[:1].expand_as(I))


def test_independent_audit_rejects():
    from types import SimpleNamespace
    class Fixed:
        def solve_fixed(self,z,r,**kw):
            return SimpleNamespace(energy=r.new_zeros(()),forces=torch.zeros_like(r))
    model=network()
    r=torch.zeros(4,3,dtype=torch.double)
    model.margin.fill_(2.)
    from tope.quantum.perc.qmmm import adaptive_qmmm
    policy=adaptive_qmmm(Fixed(),[1]*4,core=[0,1],fragments=[[2,3]],
        fragment_charges=[0,0],atomic_mm_charges=[0.]*4,attention=model,
        anchor=0,inner=1.,outer=2.,energy_tol=.1,force_tol=.1,
        reference=lambda x:(1.,torch.zeros_like(x)),
        mm_residual=lambda qm,x:(0.,torch.zeros_like(x)))
    with pytest.raises(RuntimeError,match="audit failed"):
        policy.evaluate(r)


def test_cross_rank_attention(monkeypatch):
    from tope.models import cc_attention
    monkeypatch.setattr(cc_attention, "HAS_TORCH_SCATTER", False)
    model=QuantumAttention([[1.]]*4, [(1,2),(2,1)], ((0,1),(2,3)), ccann=True)
    r=torch.randn(4,3,requires_grad=True)
    model(r).sum().backward()
    assert r.grad.norm()>0 and model.cross.W_s.weight.grad.norm()>0


def test_joint_constraints():
    from tope.quantum.perc.quantum_attention import discrepancy_targets, select_joint_plan
    eye=torch.eye(2)
    errors=discrepancy_targets(torch.tensor([0.,1.]),torch.zeros(2,3,3),
        0.,torch.zeros(3,3),eye[:,:1],torch.stack([eye,eye*.25]),[1.,1.,.5])
    levels=torch.tensor([[0,0],[2,4]])
    assert select_joint_plan(levels,errors,torch.ones_like(errors)).tolist()==[2,4]
    with pytest.raises(ValueError):
        select_joint_plan(levels,errors+2,torch.ones_like(errors))
