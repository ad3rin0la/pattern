"""Independent numerical references for the shared vibronic response."""
import torch
import numpy as np
import pytest
from scipy.linalg import eigh, expm
from tope.quantum.perc.vibration_response import VibrationResponse, HBAR, KINETIC
from tope.quantum.perc.electron_nuclear import harmonic_vibration_basis

@pytest.fixture(autouse=True)
def double_precision():
    old=torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(old)

def test_orbital_hessian_and_isotope():
    gap,g,k=2.,.7,1.8
    v=VibrationResponse([[k]],[.5],[gap],[[g]])
    def energy(q):return .5*k*q*q+np.linalg.eigvalsh([[0,g*q],[g*q,gap]])[0]
    h=1e-4; fd=(energy(h)+energy(-h)-2*energy(0))/h**2
    actual=float(v.action(torch.ones(1))[0]); assert abs(fd-actual)<1e-7
    d=VibrationResponse([[k]],[1.],[gap],[[g]])
    ratio=float(v.modes()[0]/d.modes()[0]); assert abs(ratio-np.sqrt(2))<1e-12

def test_collective_modes_and_compression():
    n=64; B=torch.eye(n)[1:]-torch.eye(n)[:-1]; x=torch.linspace(0,1,n)
    G=torch.stack([.2*torch.sin(2*torch.pi*x),.1*torch.cos(2*torch.pi*x),.001*torch.sin(4*torch.pi*x)]) @ (B.T@B)
    K=3*B.T@B; m=torch.linspace(1,2,n); gaps=torch.tensor([1.,2.,3.])
    v=VibrationResponse(K,m,gaps,G)
    ref=K.numpy()-2*G.numpy().T@np.diag(1/gaps.numpy())@G.numpy()
    q=torch.cos(7*x); error=np.linalg.norm(v.action(q).numpy()-ref@q.numpy()); assert error<1e-12
    lam=eigh(2*KINETIC*ref,np.diag(m.numpy()),eigvals_only=True); actual=v.modes()[0].numpy()
    assert np.max(abs(actual-np.sqrt(lam[lam>1e-10])))<1e-12
    F,bound=v.compressed_static(1e-8); exact=v.dynamical(); approx=2*KINETIC*v.invroot[:,None]*K*v.invroot[None,:]-F.T@F
    err=float(torch.linalg.matrix_norm(exact-approx,ord=2)); assert err<=bound+1e-14 and F.shape[0]==2
    assert torch.linalg.norm(v.action(torch.ones(n)))<1e-12

def test_dynamic_elimination_and_energy():
    v=VibrationResponse([[2.,.2],[.2,1.5]],[1.,2.],[.8,1.3],[[.3,.1],[.2,-.15]])
    D0=2*KINETIC*v.invroot[:,None]*v.frozen*v.invroot[None,:]
    C=(2*KINETIC)**.5*v.weights*v.invroot[None,:]*v.gaps[:,None]
    A=torch.cat((torch.cat((D0,C.T),1),torch.cat((C,torch.diag(v.gaps.square())),1)),0).numpy()
    q=torch.tensor([.4,-.2]); z=.15+.01j; omega=z.real/HBAR
    expected=(A[:2,:2]-A[:2,2:]@np.linalg.solve(A[2:,2:]-z*z*np.eye(2),A[2:,:2]))@q.numpy()
    actual=2*KINETIC*v.invroot*v.action(v.invroot*q,omega,z.imag)
    assert np.linalg.norm(actual.numpy()-expected)<1e-12
    w,U=eigh(A); assert min(w)>0
    y0=np.array([.2,-.1,.04,0.]); p0=np.array([0.,.02,0.,.03]); E0=.5*(p0@p0+y0@A@y0)
    t=37.; wt=np.sqrt(w); y=U@(np.cos(wt*t)*(U.T@y0)+np.sin(wt*t)/wt*(U.T@p0)); p=U@(-wt*np.sin(wt*t)*(U.T@y0)+np.cos(wt*t)*(U.T@p0))
    ref=expm(t*np.block([[np.zeros((4,4)),np.eye(4)],[-A,np.zeros((4,4))]]))@np.r_[y0,p0]
    assert np.linalg.norm(np.r_[y,p]-ref)<1e-12
    assert abs(.5*(p@p+y@A@y)-E0)<1e-12

def test_shared_modal_and_site_interfaces():
    v=VibrationResponse([[2.,.2],[.2,1.5]],[1.,2.],[.8,1.3],[[.3,.1],[.2,-.15]])
    quantum, modes=v.modes(frozen=True)
    assert torch.allclose(modes.T@torch.diag(v.masses)@modes,torch.eye(2),atol=1e-12)
    assert torch.allclose(modes.T@v.frozen@modes,torch.diag(quantum.square()/(2*KINETIC)),atol=1e-12)
    assert torch.allclose(v.modal_couplings(modes),v.couplings@modes)
    q=torch.tensor([.1,.2]); features=v.site_force_features(q,[(0,1),(1,0)],2,2)
    assert torch.allclose(features[torch.tensor([0,1]),torch.tensor([1,0])],-v.action(q))
    assert (v.modes()[0]<=quantum+1e-12).all()

def test_native_en_basis():
    v=VibrationResponse([[2.,.2],[.2,1.5]],[1.,2.],[.8,1.3],[[.3,.1],[.2,-.15]])
    for explicit in (True,False):
        ops,modes,g=harmonic_vibration_basis(v,(3,4),explicit_electrons=explicit)
        quanta,_=v.modes(frozen=explicit)
        assert [h.shape for h,q in ops]==[(3,3),(4,4)]
        for (h,q),w in zip(ops,quanta):
            assert torch.allclose(torch.diff(h.diag()),w.expand(h.shape[0]-1))
            assert torch.allclose(q,q.T)
        assert torch.allclose(g,v.couplings@modes)
