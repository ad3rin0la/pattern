"""Joint-resolution interfaces and physical reference smoke tests."""
import math
import os
import pytest
import torch
from tope.quantum.perc.compression import (
    JointRecord,JointResolutionCCANN,supervised_loss,joint_loss,calibrate_ensemble,
    ensemble_prediction,candidate_weights,joint_prediction,local_jet_prediction,JointPolicy,
    ResolutionRecord,Resolution,torch_energy_forces,fragment_expansion,native_correlated,
    precision_audit,compressed_rank_reference,native_fragment_energy,
)
from tope.quantum.perc.compression.joint_resolution import targets
from tope.quantum.perc.native.gaussian import build
D=torch.float64


def sample(group="train"):
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],dtype=D)
    z=torch.ones(3,dtype=torch.long);cells=((0,1),(0,2),(1,2),(0,1,2))
    e=.5*x.square().sum();f=-x
    E=torch.stack([e*.8,e*.9,e]);F=torch.stack([f*.8,f*.9,f])
    local_e=torch.stack([e*.4,e*.3,e*.2,e*.1])
    local_f=torch.stack([f*.4,f*.3,f*.2,f*.1])
    r=ResolutionRecord(z,x,cells,E,F,group,"analytic fixture",torch.tensor([1.,2.,3.],dtype=D))
    return JointRecord(r,torch.tensor([[2,4,1,32],[3,8,0,64],[3,16,0,64]],dtype=D),
                       local_e,local_f,torch.tensor([.2,.1],dtype=D))


def test_separate_heads_local_cost_and_ensemble():
    torch.manual_seed(5)
    m=JointResolutionCCANN(width=8).double()
    s=sample();opt=torch.optim.Adam(m.parameters(),lr=.01)
    first=float(supervised_loss(m,s,.1,1.).detach())
    for _ in range(20):
        opt.zero_grad();l=supervised_loss(m,s,.1,1.)+.1*joint_loss(m,s,.1,1.);l.backward();opt.step()
    assert float(supervised_loss(m,s,.1,1.).detach())<first
    m.eval()
    a,mu,std=ensemble_prediction([m,m],s)
    assert a.shape==(2,2) and torch.isfinite(std).all()
    margin=calibrate_ensemble([m], [sample("cal")],.1,1.,training_groups=("train",))
    assert torch.isfinite(margin)
    assert torch.isinf(calibrate_ensemble([m],[sample("cal")],.1,1.,alpha=.1))
    with pytest.raises(ValueError,match="disjoint"):
        calibrate_ensemble([m],[s],.1,1.,training_groups=("train",))
    scores=torch.tensor([[0.,3.],[0.,0.]],dtype=D)
    torch.testing.assert_close(candidate_weights(scores),torch.tensor([0.,1.,0.],dtype=D))
    torch.testing.assert_close(candidate_weights(scores,float("inf")),torch.tensor([0.,0.,1.],dtype=D))
    e,f,w=local_jet_prediction(m,s,[0,1,2])
    assert torch.isfinite(e) and torch.isfinite(f).all() and w.shape==(4,)


def test_joint_policy_force_and_jet_consistency():
    torch.manual_seed(3)
    m=JointResolutionCCANN(width=8).double().eval();s=sample()
    r=s.record
    charts=[Resolution(str(i),2+i,4*(i+1),0,torch_energy_forces(lambda x,a=a:a*.5*x.square().sum())) for i,a in enumerate((.8,.9,1.))]
    # Wider gates deliberately exercise transition forces rather than endpoints.
    model=JointPolicy([m],r.z,r.cells,s.descriptors,charts,0.,low=0.,high=5.)
    a=model.evaluate(r.positions)
    e,f,w=joint_prediction([m],s,0.,low=0.,high=5.)
    torch.testing.assert_close(a.energy,e);torch.testing.assert_close(a.forces,f)
    d=torch.zeros_like(r.positions);d[1,0]=1e-5
    fd=-(model.evaluate(r.positions+d).energy-model.evaluate(r.positions-d).energy)/2e-5
    torch.testing.assert_close(a.forces[1,0],fd,atol=1e-7,rtol=1e-6)


def test_charged_fragment_labels():
    r=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],dtype=D)
    charges=[]
    def solve(z,x,charge):
        charges.append(charge)
        return x.new_tensor(float(charge**2)),torch.zeros_like(x)
    out=fragment_expansion([3,9,2],r,[(0,),(1,),(2,)],solve,fragment_charges=[1,-1,0])
    assert charges==[1,-1,0,0,1,-1,0]
    assert out.coefficients[(0,1)].item()==-2.


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    return build(output=tmp_path_factory.mktemp("joint-native")/"gaussian.so",openmp=os.environ.get("PERC_TEST_OPENMP")=="1")


def test_native_correlated_and_precision(native):
    r=torch.tensor([[0.,0.,0.],[0.,0.,1.4]],dtype=D)
    c=native_correlated([1,1],r,backend="cpp",native_library=native,max_spatial=2)
    assert c.energy.item()==pytest.approx(-1.1372759,abs=3e-5)
    assert c.correlation_energy<0 and c.occupation_nonidempotency>0
    torch.testing.assert_close(c.natural_occupations.sum(),r.new_tensor(2.))
    a=precision_audit([1,1],r,native_library=native)
    assert a["energy_error"]<1e-4 and a["force_error"]<1e-3
    e,f,p=compressed_rank_reference([1,1],r,1,native_library=native)
    assert len(p)==1 and torch.isfinite(e) and torch.isfinite(f).all()


def test_native_high_order_energy_contract(native):
    # Four neutral closed-shell He fragments, one AO each. Exercise 15 subsets.
    x=torch.tensor([[0.,0.,0.],[4.,0.,0.],[0.,4.,0.],[0.,0.,4.]],dtype=D)
    E,c=native_fragment_energy([2]*4,x,[(i,) for i in range(4)],backend="cpp",native_library=native)
    assert E.shape==(4,) and (0,1,2,3) in c
    assert torch.isfinite(E).all()
