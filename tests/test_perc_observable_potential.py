import torch
import pytest
from tope.quantum.perc.observable_potential import ObservablePERC,CHANNELS
from tope.quantum.perc.observable_training import residuals,evaluate,DEFAULT_TOL

def system():
    torch.manual_seed(2)
    R=torch.tensor([[0.,0,0],[1.,.2,0],[3.,0,.1],[4.,.1,.3]],dtype=torch.double)
    return torch.tensor([1,1,1,1]),R,[[i] for i in range(4)]

def test_independent_caps_and_conservative_field():
    z,R,g=system();m=ObservablePERC(width=6,contexts=("a",)).double()
    R.requires_grad_();t=torch.tensor(.2,dtype=R.dtype,requires_grad=True)
    e,f,d=m.energy_forces(z,R,g,context="a",field=t,create_graph=True)
    a,_,q=m.energy_forces(z,R,g,context="a",field=t,caps={"spin":(2,1)})
    torch.testing.assert_close(e,a)
    assert q["gates"]["spin"][0][1:].count_nonzero()==0
    torch.testing.assert_close(d["gates"]["energy"][1],q["gates"]["energy"][1])
    dr=torch.zeros_like(R);dr[1,0]=1e-5
    fd=-(m(z,R+dr,g,context="a",field=t)-m(z,R-dr,g,context="a",field=t))/2e-5
    torch.testing.assert_close(f[1,0],fd,atol=1e-7,rtol=1e-6)
    deriv=torch.autograd.grad(e,t,create_graph=True)[0]
    torch.testing.assert_close(deriv,sum(j*t**(j-1)*d["response"][j-1] for j in range(1,5)))
    torch.testing.assert_close(m(z,R,g,context="a",direction=[-1,0,0],field=-t),e)
    torch.testing.assert_close(f.sum(0),torch.zeros(3,dtype=R.dtype),atol=1e-8,rtol=0)

def test_masked_targets_and_periodic():
    z,R,g=system();m=ObservablePERC(width=6,contexts=("a",)).double()
    r=dict(z=z.tolist(),positions=R.tolist(),groups=g,context="a",energy=0.,forces=None,spin_coefficients=[dict(sites=[0,1],value=.1)],response=[None,.02,None,None])
    out,_=residuals(m,r,training=True)
    assert set(out)=={"energy","spin2","response2"}
    sum(v.square().mean() for v in out.values()).backward()
    A=[9.,10.,11.];e=m(z,R,g,context="a",cell=A,absolute=True)
    X=R.clone();X[0,0]+=9
    torch.testing.assert_close(m(z,X,g,context="a",cell=A,absolute=True),e)
    with pytest.raises(ValueError):m(z,R,g,context="a",cell=A,field=.1)


def test_symmetric_tt_order_and_bond_caps():
    import itertools,math
    from tope.quantum.perc.observable_tt import symmetric_tt_cell
    torch.manual_seed(7)
    cs=[torch.randn(2,3,1,4,dtype=torch.double),torch.randn(2,3,4,4,dtype=torch.double),torch.randn(2,3,4,1,dtype=torch.double)]
    gate=torch.tensor([1.,.4,0.,0.],dtype=torch.double)
    exact=sum(((cs[0][:,i]*gate)@cs[1][:,j]*gate@cs[2][:,k]).flatten() for i,j,k in itertools.permutations(range(3)))/math.factorial(3)
    torch.testing.assert_close(symmetric_tt_cell(cs,gate),exact)
    z,R,g=system()
    m=ObservablePERC(width=6,contexts=("a",),representations={"spin":"tt","response2":"tt"}).double()
    e,f,d=m.energy_forces(z,R,g,context="a",field=.1,create_graph=True,caps={"spin":(3,2),"response2":(2,3)})
    assert torch.isfinite(f).all()
    assert d["gates"]["spin"][1][:,2:].count_nonzero()==0
    dr=torch.zeros_like(R);dr[1,0]=1e-5
    caps={"spin":(3,2),"response2":(2,3)}
    fd=-(m(z,R+dr,g,context="a",field=.1,caps=caps)-m(z,R-dr,g,context="a",field=.1,caps=caps))/2e-5
    torch.testing.assert_close(f[1,0],fd,atol=1e-7,rtol=1e-6)


def test_calibration_fails_closed():
    from tope.quantum.perc.observable_calibration import calibrate_observables,choose_observable_chart
    names=("energy","spin2")
    rows=[dict(group=str(i),actual={"energy":.3,"spin2":.5},predicted={"energy":.2,"spin2":.4}) for i in range(25)]
    c=calibrate_observables(rows,names)
    assert c.accepted({"energy":.2,"spin2":.4})[0]
    assert not c.accepted({"energy":.2})[0]
    short=calibrate_observables(rows[:2],names)
    assert not short.accepted({"energy":.1,"spin2":.1})[0]
    ref=lambda R:R.sum()
    out=choose_observable_chart([("low",1.,ref)],{"low":short},{"low":{"energy":.1,"spin2":.1}},reference=ref)
    assert out["backend"]=="reference"
