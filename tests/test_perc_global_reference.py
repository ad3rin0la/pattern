import math
import itertools
import torch
from tope.quantum.perc.periodic_manybody import periodic_image_energy,torus_spread
from tope.quantum.perc.general_manybody_tensor import fit_tensor,refine_tensor,sparse_exact_contract
from tope.quantum.perc.global_complex import GlobalComplex
from tope.quantum.perc.global_manybody import global_channels,dense_global_channels
from tope.quantum.perc.multifidelity_potential import MultimodalPERC
from tope.quantum.perc.fragment_learning import FragmentManyBody

def test_repeated_periodic_images():
    R=torch.zeros(1,3,dtype=torch.double,requires_grad=True)
    cell=torch.tensor([2.,20.,20.],dtype=R.dtype)
    # One 3-site consecutive collinear triplet per primitive cell.
    e,d=periodic_image_energy(R,cell,3,lambda ids,x:x.sum()*0+1.,r_on=4.1,r_off=4.5)
    assert d["anchored_terms"]==3
    torch.testing.assert_close(e,R.new_tensor(1.))
    torch.testing.assert_close(torch.autograd.grad(e,R)[0],torch.zeros_like(R))

def test_periodic_wrapping_and_gradients():
    R=torch.tensor([[.3,1.,1.],[11.6,1.,1.],[6.,5.,3.],[8.,7.,1.]],dtype=torch.double)
    cell=R.new_tensor([12.,14.,16.]);z=torch.tensor([1,8,1,6])
    c=GlobalComplex.from_groups([(0,1),(2,3)],4)
    torch.manual_seed(4)
    m=MultimodalPERC(width=6,rank=2,order=2,global_order=4,global_rank=2,fidelities=("a",)).double()
    with torch.no_grad():m.global_fusion[0].readout.fill_(.5)
    e,f,_=m.energy_forces(z,R,global_complex=c,cell=cell)
    x=R.clone();x[1]+=cell;x+=R.new_tensor([.7,.2,1.])
    a,b,_=m.energy_forces(z,x,global_complex=c,cell=cell)
    torch.testing.assert_close(e,a,atol=1e-9,rtol=1e-9)
    torch.testing.assert_close(f,b,atol=1e-8,rtol=1e-8)
    d=torch.zeros_like(R);d[0,0]=1e-5
    fd=-(m(z,R+d,cell=cell,global_complex=c)-m(z,R-d,cell=cell,global_complex=c))/2e-5
    torch.testing.assert_close(f[0,0],fd,atol=1e-6,rtol=1e-6)
    v=torch.randn(4,2,dtype=R.dtype)
    q=global_channels(R,v,c,4,local_order=2,cell=cell)
    p=dense_global_channels(R,v,c,4,local_order=2,cell=cell)
    for key in q:torch.testing.assert_close(q[key],p[key],atol=1e-10,rtol=1e-10)

def test_tensor_rank_and_exact_residual():
    torch.manual_seed(3)
    n=5;k=3
    entries={s:torch.randn((),dtype=torch.double) for s in itertools.combinations(range(n),k)}
    w=torch.linspace(-1,1,n,dtype=torch.double)
    exact=sparse_exact_contract(entries,w)
    f=fit_tensor(n,k,entries,rank=1,residual_budget=0)
    assert abs(float(f.contract(w)-exact))<=f.error_bound(w)+1e-10
    g=fit_tensor(n,k,entries,rank=1,residual_budget=len(entries))
    torch.testing.assert_close(g.contract(w),exact,atol=1e-10,rtol=1e-10)
    for s,v in entries.items():torch.testing.assert_close(g.entry(s),v,atol=1e-10,rtol=1e-10)

def test_fragment_coefficient_forces():
    z=torch.tensor([1,1,2]);R=torch.tensor([[0.,0.,0.],[.7,0.,0.],[4.,0.,0.]],dtype=torch.double)
    groups=[[0],[1],[2]]
    model=FragmentManyBody(width=8,max_order=3).double()
    e,f,c=model.energy_forces(z,R,groups,"mp2")
    assert len(c)==4
    d=torch.zeros_like(R);d[1,0]=1e-5
    fd=-(model(z,R+d,groups,"mp2")-model(z,R-d,groups,"mp2"))/2e-5
    torch.testing.assert_close(f[1,0],fd,atol=1e-7,rtol=1e-7)
    torch.testing.assert_close(f.sum(0),torch.zeros(3,dtype=R.dtype),atol=1e-9,rtol=0)


def test_general_tensor_chart_conservative_override():
    from tope.quantum.perc.general_manybody_tensor import GeneralTensorEnergy
    R=torch.tensor([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]],dtype=torch.double,requires_grad=True)
    def provider(x):
        v=1+(x-x.mean(0)).square().sum(-1)
        return tuple(v.reshape(1,-1,1) for _ in range(3))
    def exact(x):return (x[0]-x[2]).square().sum()
    chart=GeneralTensorEnergy(provider,overrides={(0,1,2):exact})
    e=chart(R)
    torch.testing.assert_close(e,exact(R))
    a=torch.autograd.grad(e,R,retain_graph=True)[0]
    b=torch.autograd.grad(exact(R),R)[0]
    torch.testing.assert_close(a,b)
