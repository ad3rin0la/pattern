import torch
from tope.quantum.perc import rhf, ProductTerm, two_site_dmrg, fermion_string, PhysicalCCANN, PhysicalCell, pair_candidates
from tope.quantum.perc.training import masked_loss, split_group


def test_native_rhf_noninteracting():
    h=torch.diag(torch.tensor([-1.,.5],dtype=torch.double))
    r=rhf(h,torch.zeros((2,)*4,dtype=h.dtype),torch.eye(2,dtype=h.dtype),2)
    torch.testing.assert_close(r.energy,h.new_tensor(-2.))
    torch.testing.assert_close(r.density.trace(),h.new_tensor(2.))


def test_mps_two_site_bell_state():
    x=torch.tensor([[0.,1.],[1.,0.]],dtype=torch.double)
    z=torch.diag(torch.tensor([1.,-1.],dtype=torch.double))
    e,_,_=two_site_dmrg([ProductTerm(-1.,(x,x)),ProductTerm(-1.,(z,z))],[0,0])
    torch.testing.assert_close(e,x.new_tensor(-2.))


def test_jordan_wigner_anticommutation():
    def dense(factors):
        a,b=fermion_string(2,factors)
        return torch.kron(a,b)
    a=dense([(0,False)]); b=dense([(1,True)])
    torch.testing.assert_close(a@b+b@a,torch.zeros_like(a))


def test_ccann_force_and_invariance():
    torch.manual_seed(4)
    m=PhysicalCCANN(width=8).double()
    z=torch.tensor([1,8,1])
    r=torch.tensor([[0.,0.,0.],[0.,0.,1.],[1.,0.,0.]],dtype=torch.double)
    cells=pair_candidates(3)+(PhysicalCell((0,1,2),1),)
    e,f=m.energy_forces(z,r,cells)
    torch.testing.assert_close(e,m(z,r+4,cells))
    torch.testing.assert_close(f.sum(0),torch.zeros(3,dtype=r.dtype),atol=1e-9,rtol=0)
    d=torch.zeros_like(r);d[0,0]=1e-5
    torch.testing.assert_close(f[0,0],-(m(z,r+d,cells)-m(z,r-d,cells))/(2e-5),atol=1e-7,rtol=1e-5)


def test_masked_labels():
    p=torch.tensor([1.,3.],requires_grad=True)
    loss,_=masked_loss({"a":p},{"a":torch.tensor([2.,float("nan")])},{"a":1.})
    loss.backward()
    torch.testing.assert_close(p.grad,torch.tensor([-2.,0.]))
    assert split_group("reaction-A")==split_group("reaction-A")
