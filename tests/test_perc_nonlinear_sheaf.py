"""Nonlinear stationarity and implicit gradient controls."""
import numpy as np
import pytest
import torch
from scipy.optimize import minimize_scalar
from tope.quantum.perc import (AdaptiveComplex,Representation,SpinSectorEmbedding,nonlinear_embedding,
    nonlinear_sheaf_active_space,EnergeticSheafModel,TransferableSheafCoupling,fit_nonlinear_embedding)
from tope.quantum.perc.compression.direct_integrals import IntegralColumns

D=torch.double
def inputs():
    H=torch.tensor([[-.2,-.6],[-.6,.2]],dtype=D)
    K=torch.tensor([[1.3]],dtype=D)
    b=torch.tensor([.15],dtype=D,requires_grad=True)
    W=torch.tensor([[[.3,.04],[.04,-.3]]],dtype=D,requires_grad=True)
    q=torch.tensor([.7],dtype=D,requires_grad=True)
    beta=torch.tensor([.4],dtype=D,requires_grad=True)
    return H,K,b,W,q,beta

def test_nonlinear_energy_and_implicit_derivatives():
    H,K,b,W,q,beta=inputs()
    a=nonlinear_embedding(H,K,b,W,q,beta)
    assert a.differentiable and a.electronic_residual<1e-8 and a.stalk_residual<1e-8
    assert a.stability_minimum>0 and a.gap>0
    def fun(x):
        e=np.linalg.eigvalsh(H.numpy()+(x+.5*float(beta.detach())*x*x)*W.detach().numpy()[0])[0]
        return e+.5*float(K[0,0])*x*x-float(b.detach()[0])*x+.25*float(q.detach()[0])*x**4
    ref=minimize_scalar(fun,bounds=(-2,2),method="bounded",options={"xatol":1e-12})
    assert a.energy.item()==pytest.approx(ref.fun,abs=1e-9)
    ge=torch.autograd.grad(a.energy,(b,q,beta),retain_graph=True)
    torch.testing.assert_close(ge[0],-a.stalk_state,atol=1e-8,rtol=0)
    torch.testing.assert_close(ge[1],.25*a.stalk_state.pow(4),atol=1e-8,rtol=0)
    gx=torch.autograd.grad(a.stalk_state.sum(),(b,W),retain_graph=True)
    eps=1e-4;delta=torch.zeros_like(W);delta[0,0,0]=eps
    def run(bb,ww):return nonlinear_embedding(H,K,bb,ww,q.detach(),beta.detach(),differentiate=False).stalk_state
    fd=(run(b.detach()+eps,W.detach())-run(b.detach()-eps,W.detach()))/(2*eps)
    torch.testing.assert_close(gx[0],fd,atol=2e-5,rtol=1e-4)
    fd=(run(b.detach(),W.detach()+delta)-run(b.detach(),W.detach()-delta))/(2*eps)
    torch.testing.assert_close(gx[1][0,0,0],fd[0],atol=2e-5,rtol=1e-4)

def test_multistart_and_unstable_rejection():
    H=torch.tensor([[0.,-.5],[-.5,0.]],dtype=D);K=torch.tensor([[1.]],dtype=D)
    W=torch.diag(torch.tensor([1.,-1.],dtype=D))[None]
    q=torch.tensor([.2],dtype=D);b=torch.zeros(1,dtype=D)
    with pytest.raises(RuntimeError):nonlinear_embedding(H,K,b,W,q,b)
    a=nonlinear_embedding(H,K,b,W,q,b,starts=([.7],[-.7]))
    assert abs(float(a.stalk_state[0]))>.1 and a.stability_minimum>0
    with pytest.raises(ValueError):nonlinear_embedding(H,K,b,W,-q,b)

def test_shared_orbital_covariance_and_joint_gradients():
    torch.manual_seed(11)
    m=TransferableSheafCoupling(2,1,width=8)
    f={(0,):torch.tensor([[.2,.4]],dtype=D)}
    A={(0,):torch.diag(torch.tensor([1.,-1.],dtype=D))[None,None]}
    W,q,be=m(f,A)
    U=torch.tensor([[.6,-.8],[.8,.6]],dtype=D)
    V,_,_=m(f,{(0,):U.T@A[(0,)]@U})
    torch.testing.assert_close(V[(0,)],U.T@W[(0,)]@U)
    h=torch.tensor([[-.2,-.5],[-.5,.2]],dtype=D);g=torch.zeros((2,)*4,dtype=D);g[0,0,0,0]=g[1,1,1,1]=.7
    sec=SpinSectorEmbedding(IntegralColumns.dense(h,g),(2,0,0))
    c=AdaptiveComplex.build(1);r=Representation(c,1,1,0,"float64","dmrg")
    sf=EnergeticSheafModel(2,1,width=8,metric_floor=1.)
    maps,G,w=sf(r,{(0,):f[(0,)][0]},{(0,):1},latent_rank=1)
    out=nonlinear_sheaf_active_space(sec,r,{(0,):1},maps,G,w,{(0,):torch.tensor([.2],dtype=D)},W,q,be)
    (out["energy"]+out["stalks"][(0,)].square().sum()).backward()
    assert m.net[-1].weight.grad.norm()>0 and sf.metric.weight.grad.norm()>0
    assert abs(float(out["wavefunction"].norm())-1)<1e-10
    # Same network accepts a different orbital count.
    A3={(0,):torch.eye(3,dtype=D)[None,None]}
    assert m(f,A3)[0][(0,)].shape==(1,3,3)

def test_training_with_implicit_state_labels():
    torch.manual_seed(2)
    model=TransferableSheafCoupling(1,1,width=4,coupling_scale=.2)
    H=torch.tensor([[-.2,-.6],[-.6,.2]],dtype=D);K=torch.tensor([[1.5]],dtype=D);b=torch.tensor([.2],dtype=D)
    A={(0,):torch.diag(torch.tensor([1.,-1.],dtype=D))[None,None]}
    f={(0,):torch.tensor([[.4]],dtype=D)}
    truth=nonlinear_embedding(H,K,b,.1*A[(0,)][:,0],torch.tensor([.6],dtype=D),torch.tensor([.2],dtype=D))
    def evaluate(m,row):
        W,q,be=m(f,A);out=nonlinear_embedding(H,K,b,W[(0,)],q[(0,)],be[(0,)])
        return dict(result=out,energy=out.energy,stalk=out.stalk_state,W=W)
    rows=[dict(group="train",labels=dict(energy=truth.energy,stalk=truth.stalk_state,W={(0,):.1*A[(0,)][:,0]}))]
    fit=fit_nonlinear_embedding(model,rows,evaluate,steps=25,lr=.02)
    assert fit["loss"][-1]<fit["loss"][0]
    with pytest.raises(ValueError):fit_nonlinear_embedding(model,rows,evaluate,heldout_groups=["train"])


def test_learned_wrapper_coordinate_derivative():
    from tope.quantum.perc import PERCSolver
    torch.manual_seed(12)
    h=torch.tensor([[-.1,-.6],[-.6,.1]],dtype=D);g=torch.zeros((2,)*4,dtype=D);g[0,0,0,0]=g[1,1,1,1]=.5
    sec=SpinSectorEmbedding(IntegralColumns.dense(h,g),(2,0,0))
    c=AdaptiveComplex.build(1);r=Representation(c,1,1,0,"float64","dmrg");dims={(0,):1}
    sf=EnergeticSheafModel(1,1,width=4,metric_floor=1.);cm=TransferableSheafCoupling(1,1,width=4)
    P=torch.diag(torch.tensor([1.,-1.],dtype=D))
    def run(t):
        return PERCSolver().solve_learned_nonlinear_energetic_sheaf(sec,r,dims,sf,cm,{(0,):t.reshape(1)},
            {(0,):t.reshape(1,1)},{(0,):(t*P)[None,None]}, {(0,):torch.tensor([.2],dtype=D)},latent_rank=1,delta_h=.1*t*P)
    t=torch.tensor(.4,dtype=D,requires_grad=True);a=run(t)
    grad=torch.autograd.grad(a["energy"],t)[0];eps=1e-4
    with torch.no_grad():fd=(run(t+eps)["energy"]-run(t-eps)["energy"])/(2*eps)
    torch.testing.assert_close(grad,fd,atol=1e-6,rtol=1e-5)
