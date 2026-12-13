import pytest
import torch
from tope.quantum.perc import PERCSolver,AdaptiveComplex,Representation,LogRidge,incidence_apply,grouped_bilinear
from tope.quantum.perc.topology_learning import representation_features

def test_learned_policy_audits():
    c=AdaptiveComplex.build(2)
    reps=[Representation(c,1,1,0,"float32","rhf"),Representation(c,1,2,0,"float64","dmrg")]
    rows=[(i,representation_features(r,[1.]),{"energy":.2/(i+1),"cost":i+1.}) for i,r in enumerate(reps)]
    model=LogRidge.fit(rows)
    selected,_,records=PERCSolver().optimize_representation(reps,lambda r:(None,r.rank,{"energy":.2/r.rank}),{"energy":.11},learned_model=model,context=[1.])
    assert selected==reps[1] and len(records)==2
    with pytest.raises(ValueError):model.calibrate(rows)
    assert model.predict(torch.full_like(model.mean,1e9))["energy"]==float("inf")

@pytest.mark.parametrize("device",["cpu","cuda","mps"])
def test_device_contractions(device):
    if device=="cuda" and not torch.cuda.is_available():pytest.skip("CUDA unavailable")
    if device=="mps" and not torch.backends.mps.is_available():pytest.skip("MPS unavailable")
    x=torch.tensor([1.,2.,3.],device=device,requires_grad=True);i=torch.tensor([0,0,1],device=device);j=torch.tensor([0,2,1],device=device);w=torch.tensor([1.,-1.,2.],device=device)
    y=incidence_apply(i,j,w,x,2,block=1);torch.testing.assert_close(y.cpu(),torch.tensor([-2.,4.]))
    y.sum().backward();torch.testing.assert_close(x.grad.cpu(),torch.tensor([1.,2.,-1.]))
    L=torch.arange(12,device=device,dtype=torch.float32).reshape(3,2,2);R=torch.ones_like(L)
    B=grouped_bilinear(L,R,w,i,2)
    torch.testing.assert_close(B[0].cpu(),((L[0]@R[0])-(L[1]@R[1])).cpu())

def test_local_transport_dense_audit():
    from tope.quantum.perc.compression.su2_dmrg import SU2TreeDMRG
    from tope.quantum.perc.compression.spin_tree import orbital_site
    from tope.quantum.perc.compression.state_transport import dense_tree_state
    model=SU2TreeDMRG([orbital_site()]*4,((0,1),(2,3)),(4,0,0),cap=2)
    old=dense_tree_state(model)
    m,r=PERCSolver().transport_state(model,((3,1),(0,2)),local=True,max_multiplicity=128)
    new=dense_tree_state(m)
    assert not r["dense"] and abs(float(torch.dot(old,new)))>1-1e-9

def test_link_force_pullback():
    # H-H link region + two MM charges; test native force chain rule.
    solver=PERCSolver();z=[1,1,1]
    R=torch.tensor([[0.,0.,0.],[0.,0.,1.48],[0.,0.,4.]],dtype=torch.double)
    res=solver.boundary_resolution(z,qm_sites=[0],bonds=[(0,1,.5,[2])],mm_charges=[0.,.1,-.1],qm_charge=0,
             mm_residual=lambda r:(r.new_zeros(()),torch.zeros_like(r)))
    e,f=res.energy_forces(R);d=torch.zeros_like(R);d[1,2]=1e-4
    fd=-(res.energy_forces(R+d)[0]-res.energy_forces(R-d)[0])/(2e-4)
    torch.testing.assert_close(f[1,2],fd,atol=2e-5,rtol=1e-4)
