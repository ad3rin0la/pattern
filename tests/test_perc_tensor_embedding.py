"""Reduced tree stationary derivatives versus determinant reference."""
import numpy as np
import pytest
import torch
from tope.quantum.perc import SpinSectorEmbedding,nonlinear_embedding,nonlinear_tensor_embedding,PERCSolver,AdaptiveComplex,Representation,EnergeticSheafModel,TransferableSheafCoupling
from tope.quantum.perc.compression.direct_integrals import IntegralColumns,one_body_channels
from tope.quantum.perc.compression.variational_response import tensor_tree_overlap

D=torch.double
def system():
    h=torch.tensor([[-.1,-.6],[-.6,.1]],dtype=D)
    g=torch.zeros((2,)*4,dtype=D);g[0,0,0,0]=g[1,1,1,1]=.7
    return IntegralColumns.dense(h,g,.3)
def controls():
    return (torch.tensor([[1.4]],dtype=D),torch.tensor([.2],dtype=D,requires_grad=True),
            torch.tensor([[[.1,.02],[.02,-.1]]],dtype=D,requires_grad=True),
            torch.tensor([.6],dtype=D,requires_grad=True),torch.tensor([.2],dtype=D))
def test_correlated_implicit_response():
    s=system();K,b,W,q,beta=controls();sec=SpinSectorEmbedding(s,(2,0,0))
    ref=nonlinear_embedding(sec.H0,K,b,sec.project_one_body(W),q,beta)
    a=nonlinear_tensor_embedding(s,K,b,W,q,beta,target=(2,0,0),cap=2,tol=1e-7)
    assert a.differentiable and a.electronic_residual<1e-7 and a.stalk_residual<1e-7
    assert a.stability_minimum>0 and not a.diagnostics["determinant_reconstruction"]
    torch.testing.assert_close(a.energy,ref.energy,atol=1e-8,rtol=0)
    torch.testing.assert_close(a.stalk_state,ref.stalk_state,atol=1e-7,rtol=0)
    x=torch.autograd.grad(a.stalk_state.sum(),(b,W,q),retain_graph=True)
    y=torch.autograd.grad(ref.stalk_state.sum(),(b,W,q))
    # Both APIs require symmetric one-body matrices. The determinant
    # reference reads the lower triangle; compare derivatives only along
    # physical symmetric perturbations, not unconstrained entries.
    torch.testing.assert_close(x[0],y[0],atol=2e-6,rtol=1e-5)
    torch.testing.assert_close((x[1]+x[1].mT)/2,(y[1]+y[1].mT)/2,atol=2e-6,rtol=1e-5)
    torch.testing.assert_close(x[2],y[2],atol=2e-6,rtol=1e-5)
    energy_grad=torch.autograd.grad(a.energy,b)[0]
    torch.testing.assert_close(energy_grad,-a.stalk_state.detach(),atol=1e-7,rtol=0)
    assert abs(tensor_tree_overlap(a.model,a.model)-1)<1e-12

def test_zero_hopping_derivative_and_unified_api():
    s=system();K,b,W,q,beta=controls();W=W.detach()
    dh=torch.zeros((2,2),dtype=D,requires_grad=True)
    a=nonlinear_tensor_embedding(s,K,b.detach(),W,q.detach(),beta,target=(2,0,0),delta_h=dh,tol=1e-7)
    g=torch.autograd.grad(a.energy,dh)[0]
    assert abs(float(g[0,1]))>.1
    eps=1e-4;P=torch.tensor([[0.,1.],[1.,0.]],dtype=D)
    with torch.no_grad():
        plus=nonlinear_tensor_embedding(s,K,b.detach(),W,q.detach(),beta,target=(2,0,0),delta_h=eps*P,warm_model=a.model,stability=False,tol=1e-7)
        minus=nonlinear_tensor_embedding(s,K,b.detach(),W,q.detach(),beta,target=(2,0,0),delta_h=-eps*P,warm_model=a.model,stability=False,tol=1e-7)
    assert float((plus.energy-minus.energy)/(2*eps))==pytest.approx(float((g*P).sum()),abs=1e-5)
    c=AdaptiveComplex.build(1);r=Representation(c,1,2,0,"float64","dmrg")
    out=PERCSolver().solve_nonlinear_energetic_sheaf(s,r,{(0,):1},{},{(0,):K},{(0,):torch.tensor(1.,dtype=D)},
        {(0,):b.detach()},{(0,):W},{(0,):q.detach()},{(0,):beta},target=(2,0,0),stability=False,tol=1e-7)
    assert "tensors" in out and "wavefunction" not in out


def test_stationarity_from_multiple_initial_states():
    s=system();K,b,W,q,beta=controls()
    with torch.no_grad():
        a=nonlinear_tensor_embedding(s,K,b,W,q,beta,target=(2,0,0),cap=2,seed=17,initial=[-.4],tol=1e-7,stability=True)
        ref=SpinSectorEmbedding(s,(2,0,0))
        v=nonlinear_embedding(ref.H0,K,b,ref.project_one_body(W),q,beta)
    assert a.electronic_residual<=1e-7 and a.stalk_residual<=1e-7
    torch.testing.assert_close(a.energy,v.energy,atol=1e-8,rtol=0)


def test_one_body_channel_autograd_not_detached():
    # Independent one-electron occupation-basis matrix contraction.
    A=torch.tensor([[.2,0.],[0.,-.3]],dtype=D,requires_grad=True)
    mpo=one_body_channels(A,fixed_channels=True)
    a,b=mpo.cores
    M=torch.einsum("xypq,yzrs->xzprqs",a,b).reshape(16,16)
    assert M.requires_grad
    # Off-diagonal hopping must have a derivative even at zero coefficient.
    g=torch.autograd.grad(M[4,1],A,retain_graph=True)[0]
    # 4 and 1 have the same spin on different spatial orbitals.
    assert abs(float(g[0,1]))+abs(float(g[1,0]))==pytest.approx(1.)
    g=torch.autograd.grad(M[12,12],A)[0]
    assert float(g[0,0])==pytest.approx(2.)
