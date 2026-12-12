import itertools,math
import numpy as np
import torch
from tope.quantum.perc.cartesian_response import field_energy,fit_field_tensors,symmetrize
from tope.quantum.perc.spin_tensor_reference import SpinMoments
from tope.quantum.perc.hierarchical_observables import HierarchicalObservablePERC
from tope.quantum.perc.hierarchical_training import active_learning_round
from tope.quantum.perc.observable_potential import CHANNELS
from tope.quantum.perc.global_complex import GlobalComplex
from tope.quantum.perc.electronic_baseline import RHFBaseline

def test_full_spin_reference():
    n=2;s=np.zeros(16,dtype=complex)
    s[1|8]=s[2|4]=1/np.sqrt(2)
    T=SpinMoments(s,n).tensor((0,1))
    np.testing.assert_allclose(T,-np.eye(3)/4,atol=1e-12)

def test_cartesian_fit_and_derivatives():
    torch.manual_seed(2)
    T=[symmetrize(torch.randn((3,)*j,dtype=torch.double)) for j in range(1,5)]
    p=torch.rand(100,3,dtype=torch.double)*2-1
    y=torch.stack([2+field_energy(T,x) for x in p])
    fitted,d=fit_field_tensors(p,y)
    for x,z in zip(T,fitted):torch.testing.assert_close(x,z,atol=1e-10,rtol=1e-10)
    f=torch.zeros(3,dtype=torch.double,requires_grad=True)
    e=field_energy(T,f)
    grad=lambda a:torch.stack([torch.autograd.grad(v,f,retain_graph=True,create_graph=True)[0] for v in a.flatten()]).reshape(a.shape+(3,))
    for j,t in enumerate(T,1):
        e=grad(e)
        torch.testing.assert_close(e,t*math.factorial(j))

def setup_model(n=4):
    torch.manual_seed(2)
    m=HierarchicalObservablePERC(6,{k:(4,2) for k in CHANNELS},("x",)).double()
    R=torch.randn(n,3,dtype=torch.double);z=torch.ones(n,dtype=torch.long)
    g=[[i] for i in range(n)]
    c=GlobalComplex.from_groups([list(range(i,min(i+2,n))) for i in range(0,n,2)],n)
    return m,z,R,g,c

def test_hierarchical_energy_query_rotation_and_force():
    m,z,R,g,c=setup_model()
    qs=[s for k in range(2,5) for s in itertools.combinations(range(len(R)),k)]
    f=R.new_tensor([.2,-.4,.1]);kw=dict(context="x",hierarchy=c,spin_queries=qs,coefficient_queries=qs)
    E,F,d=m.energy_forces(z,R,g,**kw,field_vector=f,create_graph=True)
    e0=m(z,R,g,**kw)
    torch.testing.assert_close(sum(d["coefficients"].values()),e0)
    torch.testing.assert_close(d["spin_tensors"][(0,1)][2,2],d["spin"][(0,1)])
    torch.testing.assert_close(d["spin_tensors"][(0,1,2,3)][2,2,2,2],d["spin"][(0,1,2,3)])
    Q=torch.linalg.qr(torch.randn(3,3,dtype=R.dtype)).Q
    e,fr,_=m.energy_forces(z,R@Q,g,**kw,field_vector=f@Q)
    torch.testing.assert_close(e,E,atol=1e-9,rtol=1e-9)
    torch.testing.assert_close(fr,F@Q,atol=1e-8,rtol=1e-8)
    dr=torch.zeros_like(R);dr[1,0]=1e-5
    fd=-(m(z,R+dr,g,**kw,field_vector=f)-m(z,R-dr,g,**kw,field_vector=f))/2e-5
    torch.testing.assert_close(F[1,0],fd,atol=1e-7,rtol=1e-6)
    # Independent caps and fidelity change the same scalar, not its force rule.
    e_low=m(z,R,g,**kw,fidelity="low")
    assert torch.isfinite(e_low)
    E2,_,d2=m.energy_forces(z,R,g,**kw,caps={"spin":(2,1)})
    assert d2["gates"][("high","spin")][(c.root.sites,4)][0]==0
    torch.testing.assert_close(d2["gates"][("high","energy")][(c.root.sites,2)][1],d["gates"][("high","energy")][(c.root.sites,2)][1])

def test_reference_baseline_force():
    R=torch.tensor([[0.,0.,0.],[0.,0.,.8]],dtype=torch.double,requires_grad=True)
    f=R.new_zeros(3);b=RHFBaseline([1,1])
    E=b(R,f);g=torch.autograd.grad(E,R)[0]
    d=torch.zeros_like(R);d[1,2]=1e-4
    fd=(b(R+d,f)-b(R-d,f))/(2e-4)
    torch.testing.assert_close(g[1,2],fd,atol=1e-5,rtol=1e-5)
