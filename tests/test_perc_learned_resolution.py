"""Spectral gauge invariance, reference labels and learned resolution gradients."""
import torch
import pytest
from tope.quantum.perc.compression.spectral import smooth_spectral_filter
from tope.quantum.perc.compression.manybody_reference import fragment_expansion
from tope.quantum.perc.compression.learned_resolution import (
    ResolutionCCANN,ResolutionRecord,score_loss,empirical_margin,adaptive_prediction,
    learned_transitions,adaptive_loss,normalized_errors
)
from tope.quantum.perc.compression.smooth_resolution import Resolution,SmoothResolution,torch_energy_forces
DT=torch.float64


def test_spectral_repeated_singular_values_and_gauge():
    a=torch.eye(3,dtype=DT,requires_grad=True)
    q=torch.tensor([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]],dtype=DT)
    u=smooth_spectral_filter(a,.5)
    torch.testing.assert_close(smooth_spectral_filter(a@q,.5),u@q)
    grad=torch.autograd.grad(u.square().sum(),a)[0]
    assert torch.isfinite(grad).all()
    d=torch.tensor([[.1,.3,0.],[.1,-.4,0.],[0.,0.,.2]],dtype=DT)
    f=lambda x:smooth_spectral_filter(x,.5).square().sum()
    fd=(f(a+1e-5*d)-f(a-1e-5*d))/2e-5
    torch.testing.assert_close((grad*d).sum(),fd,atol=1e-8,rtol=1e-7)
    assert torch.autograd.grad(smooth_spectral_filter(a*0,.5).sum(),a)[0].abs().max()==0


def test_fragment_mobius_forces():
    r=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,2.,0.]],dtype=DT)
    def solve(z,x):
        def energy(y):
            e=y.square().sum()
            for i in range(len(y)):
                for j in range(i):
                    e=e+.1*(y[i]-y[j]).square().sum()
            if len(y)==3:
                e=e+.3*torch.prod(torch.stack([(y[i]-y[j]).square().sum() for i,j in ((0,1),(0,2),(1,2))]))
            return e
        return torch_energy_forces(energy)(x)
    out=fragment_expansion([1]*3,r,[(0,),(1,),(2,)],solve)
    assert out.coefficients[(0,1,2)].item()==pytest.approx(6.)
    assert out.force_coefficients[(0,1,2)].norm()>0
    e,f=solve([1]*3,r)
    torch.testing.assert_close(out.energies[-1],e)
    torch.testing.assert_close(out.forces[-1],f)


def records():
    z=torch.ones(3,dtype=torch.long);cells=((0,1),(0,2),(1,2),(0,1,2))
    out=[]
    for i,x in enumerate((.8,1.,1.2,1.4,1.6)):
        r=torch.tensor([[0.,0.,0.],[x,0.,0.],[0.,1.,0.]],dtype=DT)
        e=.5*r.square().sum();f=-r
        out.append(ResolutionRecord(z,r,cells,torch.stack([e+.05,e]),
                   torch.stack([f*.9,f]),str(i),"analytic test fixture",torch.tensor([1.,2.],dtype=DT)))
    return out


def test_train_calibrate_and_force_jets():
    torch.manual_seed(4)
    data=records();m=ResolutionCCANN(1,width=8).double()
    opt=torch.optim.Adam(m.parameters(),lr=.01)
    initial=float(score_loss(m,data[0],.1,1.).detach())
    for _ in range(20):
        opt.zero_grad();loss=sum(score_loss(m,r,.1,1.) for r in data[:3]);loss.backward();opt.step()
    assert float(score_loss(m,data[0],.1,1.).detach())<initial
    margin=empirical_margin(m,data[3:4],energy_tol=.1,force_tol=1.,training_groups=("0","1","2"))
    with pytest.raises(ValueError,match="disjoint"):
        empirical_margin(m,data[:1],energy_tol=.1,force_tol=1.,training_groups=("0",))
    r=data[-1]
    with torch.no_grad():
        a=m(r.z,r.positions,r.cells)
        b=m(r.z,r.positions+3.,r.cells)
    torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-8)
    e,f,w=adaptive_prediction(m,r,margin)
    # Compare the local label-jet calculation against actual candidate callbacks.
    def low(x):return .5*.9*x.square().sum()+(.5*.1*r.positions.square().sum()+.05)
    def high(x):return .5*x.square().sum()
    smooth=SmoothResolution([Resolution("lo",2,1,0,torch_energy_forces(low)),
                             Resolution("hi",3,2,0,torch_energy_forces(high))],
                             learned_transitions(m,r.z,r.cells,margin))
    a=smooth.evaluate(r.positions)
    torch.testing.assert_close(a.energy,e);torch.testing.assert_close(a.forces,f)
    opt.zero_grad();l=adaptive_loss(m,r,margin,.1,1.);l.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
