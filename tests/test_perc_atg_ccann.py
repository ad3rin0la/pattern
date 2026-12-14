from fractions import Fraction
import math
import torch
from tope.quantum.perc.adaptive_complex import AdaptiveComplex
from tope.quantum.perc.atg_ccann import (
    exact_operator_basis,compiled_linear_messages,MessagePlan,ATGCCANN,
    ATGPhysicalCCANN,stationary_sheaf,sheaf_action,transport_frames,
    spectral_push_forward,planar_index_cost,native_tensor_parameters)

D=torch.double

def fixture():
    torch.manual_seed(4)
    r=torch.tensor([[0.,0.,0.],[1.2,.1,0.],[.4,1.,.2]],dtype=D)
    m=torch.tensor([1.,16.,1.],dtype=D)
    h=torch.randn(3,4,dtype=D)
    plan=MessagePlan.build(AdaptiveComplex.build(3,[(0,1,2)]))
    model=ATGCCANN(4,2,4,r_on=.8,r_off=3.)
    return model,h,r,m,plan

def test_exact_arithmetic_basis():
    cols=[{"a":1,"b":2},{"b":1},{"a":2,"b":5},{},{"a":Fraction(1,2)}]
    piv,C=exact_operator_basis(cols)
    assert piv==(0,1)
    assert C[0]==(1,0,2,0,Fraction(1,2))
    assert C[1]==(0,1,1,0,-1)
    A=torch.tensor([[2.,1.],[0.,1.]],dtype=D);B=torch.eye(2,dtype=D)
    ops=[A,B,2*A+B,A*0,A/2-B]
    x=torch.randn(5,2,3,dtype=D,requires_grad=True)
    y=compiled_linear_messages(cols,x,ops)
    ref=sum(a@b for a,b in zip(ops,x))
    assert torch.allclose(y,ref,atol=1e-12)
    assert torch.allclose(torch.autograd.grad(y.square().sum(),x,retain_graph=True)[0],
                          torch.autograd.grad(ref.square().sum(),x)[0])
    assert abs(planar_index_cost([[0,0],[1,0],[.5,math.sqrt(3)/2]],4)-3)<1e-12

def test_hasse_plan_and_invariance():
    model,h,r,m,plan=fixture()
    assert len(plan.cells)==7 and len(plan.active)==4
    assert len(plan.source)==6 and sum(plan.path_multiplicity)==9
    a=model(h,r,m,plan,adaptive=False)
    assert a["residual"]<1e-9
    Q=torch.linalg.qr(torch.randn(3,3,dtype=D)).Q
    p=[2,0,1]
    b=model(h[p],(r@Q+4)[p],m[p],plan,adaptive=False)
    assert torch.allclose(a["energy"],b["energy"],atol=1e-9)
    assert torch.allclose(a["site_states"][p],b["site_states"],atol=1e-9)
    # Closed auxiliary faces have no direct physical sources.
    assert a["source"][[i for i in range(7) if i not in plan.active]].norm()==0
    U=a["frames"];x=a["states"][0:1]
    v=transport_frames(U,torch.tensor([0]),torch.tensor([3]),x)
    v=transport_frames(U,torch.tensor([3]),torch.tensor([6]),v)
    w=transport_frames(U,torch.tensor([0]),torch.tensor([6]),x)
    assert torch.allclose(v,w,atol=1e-10)

def test_implicit_sheaf_derivatives():
    m=torch.tensor([[[2.]],[[3.]]],dtype=D,requires_grad=True)
    b=torch.tensor([[[1.]],[[2.]]],dtype=D,requires_grad=True)
    w=torch.tensor([[[.7]]],dtype=D,requires_grad=True)
    f=torch.tensor([0]);g=torch.tensor([1])
    def calc(m,b,w):return stationary_sheaf(m,b,w,f,g,tol=1e-12)[0]
    def dense(m,b,w):
        v=m.new_tensor([1.,-1.])
        K=torch.diag(m.flatten())+w.squeeze()*v[:,None]*v[None,:]
        return -.5*b.flatten()@torch.linalg.solve(K,b.flatten())
    assert torch.autograd.gradcheck(calc,(m,b,w),atol=1e-6)
    assert torch.autograd.gradgradcheck(calc,(m,b,w),atol=1e-6)
    assert torch.allclose(calc(m,b,w),dense(m,b,w))

def test_force_and_force_training():
    model,h,r,m,plan=fixture()
    a,F=model.energy_forces(h,r,m,plan,create_graph=True,adaptive=False)
    assert F.sum(0).norm()<1e-9 and torch.isfinite(F).all()
    eps=1e-5;dr=torch.zeros_like(r);dr[1,0]=eps
    fd=-(model(h,r+dr,m,plan,adaptive=False)["energy"]-
         model(h,r-dr,m,plan,adaptive=False)["energy"])/(2*eps)
    assert torch.allclose(F[1,0],fd,atol=1e-6,rtol=1e-5)
    loss=F.square().sum()
    loss.backward()
    assert model.project.weight.grad is not None and torch.isfinite(model.project.weight.grad).all()

def test_caps_native_bridge_and_separation():
    model,h,r,m,plan=fixture()
    caps=torch.zeros(len(plan.cells),dtype=torch.long)
    out=model(h,r,m,plan,angular_caps=caps,adaptive=False)
    assert out["latent"][:,1:].norm()==0
    a=out["metric"];shape=(*a.shape,2,2)
    W=torch.eye(2,dtype=D).expand(shape)
    p=native_tensor_parameters(out,plan,W,torch.ones_like(a),torch.zeros_like(a))
    _,_,_,f,g=plan.indices(r.device)
    x=torch.randn_like(a)
    ref=sheaf_action(x,a,out["edge_weights"],f,g)
    assert torch.allclose((p["K"]@x.flatten()).reshape_as(a),ref,atol=1e-10)
    assert torch.allclose(p["K"]@out["latent"].flatten(),p["b"],atol=1e-8)
    sep=r.clone();sep[2]+=10
    far=model(h,sep,m,plan,adaptive=False)
    single=MessagePlan.build(AdaptiveComplex.build(3))
    ref=model(h,sep,m,single,adaptive=False)
    assert torch.allclose(far["energy"],ref["energy"],atol=1e-10)
    assert torch.allclose(far["site_states"],ref["site_states"],atol=1e-10)

def test_spectral_push_forward_and_physical():
    v=torch.ones((2,2,1,1),dtype=D)
    maps=torch.arange(4,dtype=D).reshape(1,2,2,1,1)
    out=spectral_push_forward(v,torch.tensor([0]),torch.tensor([1]),maps,2,[0,2],[0])
    assert torch.equal(out[1,:,0,0],torch.tensor([0.,3.],dtype=D))
    _,_,r,m,plan=fixture()
    model=ATGPhysicalCCANN(4,2,2)
    a,F=model.energy_forces(torch.tensor([1,8,1]),r,m,plan,adaptive=False)
    assert torch.isfinite(a["energy"]) and torch.isfinite(F).all()
