import torch
import pytest
from tope.quantum.perc.electronic_cochains import electronic_cochains,cell_cochains
from tope.quantum.perc.multimodal_encoder import candidate_cells
from tope.quantum.perc.modality_fusion import TensorModalFusion
from tope.quantum.perc.multifidelity_potential import MultimodalPERC
from tope.quantum.perc.pareto_training import projected_step,train_multimodal,validate_rows

def test_electronic_gauge():
    torch.manual_seed(2)
    A=torch.randn(4,4,dtype=torch.float64);P=A@A.T
    a=[0,0,1,1]
    Q=torch.block_diag(*[torch.linalg.qr(torch.randn(2,2,dtype=P.dtype))[0] for _ in range(2)])
    b=electronic_cochains(P,a,2)["electronic"]
    c=electronic_cochains(Q.T@P@Q,a,2)["electronic"]
    assert torch.allclose(b,c,atol=1e-9)
    assert cell_cochains({"electronic":b},[(0,1)])["electronic"].shape==(1,8)

def test_compact_tt_gradient():
    torch.manual_seed(3)
    m=TensorModalFusion(6,4).double()
    with torch.no_grad():
        m.rank_controller.head[-1].weight.zero_()
        m.rank_controller.head[-1].bias.copy_(torch.tensor([.1,-2.,.5]*4,dtype=torch.float64))
    x=torch.randn(5,5,6,dtype=torch.float64,requires_grad=True)
    a,g=m(x);b,h=m(x,compact=True)
    assert (g[:,:4]!=0).sum(-1).max()==2
    assert g.shape==(5,10,4)
    assert torch.allclose(a,b,atol=1e-12)
    assert torch.allclose(torch.autograd.grad(a.sum(),x,retain_graph=True)[0],torch.autograd.grad(b.sum(),x)[0],atol=1e-10)

def test_conservative_invariant_fidelity():
    torch.manual_seed(7)
    m=MultimodalPERC(width=8,rank=3,order=3).eval()
    z=torch.tensor([8,1,1]);R=torch.tensor([[0.,0.,0.],[.8,0,.6],[-.8,0,.6]])
    E,F,d=m.energy_forces(z,R)
    shift=torch.tensor([1.,2.,3.])
    Q=torch.tensor([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
    p=torch.tensor([2,0,1])
    e,f,_=m.energy_forces(z[p],(R@Q+shift)[p])
    assert torch.allclose(E,e,atol=2e-5)
    assert torch.allclose(F[p]@Q,f,atol=2e-5)
    dr=torch.zeros_like(R);dr[1,0]=.001
    fd=-(m(z,R+dr)-m(z,R-dr))/.002
    assert torch.allclose(fd,F[1,0],atol=.002)
    assert torch.allclose(F.sum(0),torch.zeros(3),atol=1e-6)
    lo=m(z,R,fidelity=0);hi,info=m(z,R,fidelity=1,diagnostics=True)
    assert torch.allclose(hi-lo,info["corrections"][-1],atol=2e-6)
    assert torch.allclose(m(z,R,compact=True),E,atol=2e-6)

def test_external_modalities_contract():
    m=MultimodalPERC(width=6,rank=2)
    z=torch.tensor([1,1]);R=torch.tensor([[0.,0.,0.],[0.,0.,.8]])
    def good(x):
        v=(x-x.mean(0)).square().sum(-1,keepdim=True)
        return {"electronic":v.expand(-1,4)}
    e,f,_=m.energy_forces(z,R,provider=good)
    assert torch.isfinite(e) and torch.isfinite(f).all()
    with pytest.raises(ValueError):
        m.energy_forces(z,R,provider=lambda x:{"electronic":torch.ones(2,4)})

def test_projected_step():
    m=torch.nn.Linear(1,1,bias=False)
    o=torch.optim.SGD(m.parameters(),lr=.1)
    x=m.weight.sum();before=x.detach().clone()
    dot=projected_step(o,m,x,-x)
    assert dot<0 and torch.allclose(m.weight.sum(),before)

def test_masked_training_and_leakage():
    torch.manual_seed(1)
    rows=[]
    for i,s in enumerate(("train","validation","test")):
        for j,lev in enumerate(("lo","hi")):
            rows.append(dict(id=f"{i}-{j}",group=str(i),split=s,z=[1,1],positions=[[0.,0.,0.],[0.,0.,.8+i*.1]],fidelity=lev,
                             energy=None if s=="train" and j==0 else -.5,forces=None if s=="train" and j==1 else [[0.,0.,0.],[0.,0.,0.]],
                             reference="synthetic test only",modalities={"electronic":[[1.,0.,0.,0.]]*2}))
    m=MultimodalPERC(width=6,rank=2,fidelities=("lo","hi"))
    r=train_multimodal(m,rows,epochs=1,target_fidelity="hi")
    assert r["test"]["energy_mae_per_atom"]>=0
    rows[2]["group"]="0"
    with pytest.raises(ValueError):validate_rows(rows)

def test_physical_policy_matches_candidate_jet():
    from tope.quantum.perc.multimodal_resolution import MultimodalCandidateScores,modal_candidate_jet,modal_physical_policy,calibrated_modal_margin
    from tope.quantum.perc.compression.smooth_resolution import Resolution,torch_energy_forces
    torch.manual_seed(3)
    z=torch.tensor([1,1]);R=torch.tensor([[0.,0.,0.],[0.,0.,.8]])
    cells=((0,1),);D=torch.tensor([[2,4,0,64,0,2],[3,8,1,64,1,4]])
    m=MultimodalCandidateScores(6).eval()
    a=lambda x:(x[0]-x[1]).square().sum()
    b=lambda x:1.1*a(x)+.01
    charts=[Resolution("low",2,4,0,torch_energy_forces(a)),Resolution("high",3,8,1,torch_energy_forces(b))]
    jets=[c.energy_forces(R) for c in charts]
    kw=dict(z=z,R=R,cells=cells,descriptors=D,energies=torch.stack([j[0] for j in jets]),forces=torch.stack([j[1] for j in jets]),costs=torch.tensor([1.,2.]),et=.1,ft=.3)
    x=modal_candidate_jet(m,**kw)
    y=modal_physical_policy(m,z,cells,D,charts).evaluate(R)
    assert torch.allclose(x["weights"],y.weights)
    assert torch.allclose(x["energy"],y.energy)
    assert torch.allclose(x["forces"],y.forces,atol=1e-6)
    margin=calibrated_modal_margin(m,[dict(group="heldout",**kw)])
    assert margin==float("inf")
    y=modal_physical_policy(m,z,cells,D,charts,margin=margin).evaluate(R)
    assert y.active==("high",)
