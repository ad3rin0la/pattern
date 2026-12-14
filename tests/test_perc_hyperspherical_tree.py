import math
import torch
from tope.quantum.perc.hyperspherical import balanced,harmonic_dimension
from tope.quantum.perc.hyperspherical_tree import (
    AngularTree,AngularOperator,ProductAngularTerm,random_tree,multistate_ritz)
from tope.quantum.perc.hyperspherical_recoupling import (
    association,planar_rotation,reassociate_root)
from tope.quantum.perc.hyperspherical_dynamics import (
    block_action,lowest_states,stationary_chart_energy,cusp_weak_form,
    project_complement,CovariantRadial)

D=torch.double

def test_product_angular_operator_off_diagonal_and_ritz():
    t=(0,1)
    a=AngularTree(t,{0:{0:torch.ones(1,dtype=D)},1:{0:torch.ones(1,dtype=D)},t:{(0,0,0):torch.ones(1,1,1,dtype=D)}})
    b=AngularTree(t,{0:{1:torch.ones(1,dtype=D)},1:{0:torch.ones(1,dtype=D)},t:{(1,0,1):torch.ones(1,1,1,dtype=D)}})
    op=AngularOperator([ProductAngularTerm({0:lambda x:x,t:lambda u:u.sqrt()})],kinetic_scale=2.,quadrature=32)
    assert torch.allclose(op.overlap(a,a),torch.tensor(1.,dtype=D))
    assert torch.allclose(op.overlap(a,b),torch.tensor(0.,dtype=D))
    assert torch.allclose(op.matrix_element(a,b),torch.tensor(1/math.sqrt(2),dtype=D),atol=1e-10)
    e,C,S,H=multistate_ritz([a,b],op)
    assert torch.allclose(H,torch.tensor([[0,1/math.sqrt(2)],[1/math.sqrt(2),2]],dtype=D),atol=1e-10)
    assert (H@C-S@C*e).norm()<1e-10

def test_analytic_reassociation_and_tree_transport():
    for n in range(5):
        F=association(2,3,1,1,2,0,n)
        assert (F.mT@F-torch.eye(n+1,dtype=D)).norm()<1e-8
    for k in range(1,6):
        A=planar_rotation(k,torch.tensor(.23,dtype=D))
        B=planar_rotation(k,torch.tensor(-.13,dtype=D))
        C=planar_rotation(k,torch.tensor(.10,dtype=D))
        assert torch.allclose(A@B,C,atol=1e-10)
    tree=((0,1),2)
    state=random_tree(tree,4,rank=2,root_degrees=(2,4),seed=3)
    moved,discard=reassociate_root(state)
    x=torch.randn(64,3,dtype=D,generator=torch.Generator().manual_seed(3))
    x=x/x.norm(dim=-1,keepdim=True)
    assert discard.item()==0
    assert torch.allclose(state.evaluate(x),moved.evaluate(x),atol=1e-8,rtol=1e-8)
    op=AngularOperator(kinetic_scale=.4)
    assert torch.allclose(op.energy(state),op.energy(moved),atol=1e-8)

def test_local_blocks_do_not_enumerate_harmonics():
    tree=balanced(range(24))
    s=random_tree(tree,4,rank=1,root_degrees=(4,),seed=7)
    count=sum(p.numel() for p in s.parameters())
    assert count<harmonic_dimension(24,4)
    op=AngularOperator(kinetic_scale=.7)
    e=op.energy(s)
    assert torch.allclose(e,torch.tensor(.7*4*26,dtype=D),atol=1e-9)
    g=torch.autograd.grad(e,s.parameters(),allow_unused=True)
    assert all(v is None or torch.isfinite(v).all() for v in g)

def test_matrix_free_hybrid_and_moving_metric():
    A=torch.diag(torch.tensor([0.,2.,4.],dtype=D))
    B=torch.tensor([[.2],[.1],[.3]],dtype=D)
    Q=torch.tensor([[3.]],dtype=D)
    action=block_action(lambda x:A@x,lambda x:Q@x,lambda x:B@x,lambda x:B.mT@x,3,1)
    e,V,r=lowest_states(action,4,2)
    ref=torch.cat((torch.cat((A,B),1),torch.cat((B.mT,Q),1)),0)
    assert torch.allclose(e,torch.linalg.eigvalsh(ref)[:2],atol=1e-9)
    x=torch.tensor(.3,dtype=D,requires_grad=True)
    # generalized 1x1 eigenproblem E=(2+x)/(1+x)
    v=torch.ones((1,1),dtype=D)/(1+x.detach()).sqrt()
    E=stationary_chart_energy(lambda y:(2+x)*y,v,[1.],metric_action=lambda y:(1+x)*y)
    assert torch.allclose(torch.autograd.grad(E,x)[0],-1/(1+x).square())

def test_cusp_weak_form_and_complement():
    # 1D analytic weak form on quadrature points, J=-x^2/2.
    x=torch.linspace(-4,4,801,dtype=D)
    base=torch.stack((torch.ones_like(x),x),1)
    grad=torch.stack((torch.zeros_like(x),torch.ones_like(x)),1)[...,None]
    H,S=cusp_weak_form(base,grad,-x.square()/2,-x[:,None],x.square()/2,torch.full_like(x,.01))
    assert torch.allclose(H,H.mT)
    assert torch.allclose(torch.diag(H)/torch.diag(S),torch.tensor([.5,1.5],dtype=D),atol=2e-5)
    T=project_complement(S,1)
    assert torch.allclose(T.mT@S@T,torch.eye(2,dtype=D),atol=1e-9)

def test_covariant_radial_action_and_propagation():
    from tope.quantum.perc.hyperspherical_channels import radial_hamiltonian
    grid=torch.linspace(.1,1.,10,dtype=D)
    U=torch.zeros((len(grid),2,2),dtype=D)
    U[:,0,1]=U[:,1,0]=.1
    h=CovariantRadial(grid,2,lambda x:torch.einsum("rij,rj->ri",U.to(x),x))
    x=torch.randn((10,2),dtype=D,generator=torch.Generator().manual_seed(9))
    H=radial_hamiltonian(grid,U)
    assert torch.allclose(h.action(x).flatten(),H@x.flatten(),atol=1e-10)
    y,audit=h.step(x,.005)
    assert audit["norm_error"]<1e-10
    assert torch.allclose(y.flatten(),torch.linalg.solve(torch.eye(20,dtype=y.dtype)+.0025j*H,
        (torch.eye(20,dtype=y.dtype)-.0025j*H)@x.flatten().to(y)),atol=1e-9)
    # Local gauge covariance: Phi_i'=Phi_i G_i; links G_i^T G_{i+1}.
    theta=grid
    G=torch.stack((torch.stack((theta.cos(),-theta.sin()),-1),torch.stack((theta.sin(),theta.cos()),-1)),-2)
    links=G[:-1].mT@G[1:]
    Ug=G.mT@U@G
    hg=CovariantRadial(grid,2,lambda z:torch.einsum("rij,rj->ri",Ug.to(z),z),links=links)
    xg=torch.einsum("rij,rj->ri",G.mT,x)
    assert torch.allclose(hg.action(xg),torch.einsum("rij,rj->ri",G.mT,h.action(x)),atol=1e-10)


def test_shared_angular_operator_and_local_sweep():
    from tope.quantum.perc.hyperspherical_tree import SharedAngularOperator,local_ritz_sweep,nodes
    t=((0,1),2)
    s=random_tree(t,2,rank=1,seed=13)
    f=lambda u:u
    terms=[ProductAngularTerm({t:f},.3),ProductAngularTerm({t:f,0:lambda x:x},.2)]
    a=AngularOperator(terms,kinetic_scale=1.)
    b=SharedAngularOperator(t,terms,kinetic_scale=1.)
    assert b.channel_count<(len(terms)+1)*len(tuple(nodes(t)))
    assert torch.allclose(a.energy(s),b.energy(s),atol=1e-10)
    # Pure K=0 ground state is exactly accessible in this small tree.
    op=SharedAngularOperator(t,kinetic_scale=1.)
    out,report=local_ritz_sweep(s,op,sweeps=2)
    assert report["history"][-1]<1e-9
    assert report["local_residual"]<1e-7


def test_aligned_coulomb_beta_moment():
    from scipy.special import betaln
    from tope.quantum.perc.hyperspherical_tree import coulomb_subtree_term,SharedAngularOperator
    A=balanced(range(3));B=balanced(range(3,6));t=(A,B)
    s=random_tree(t,0,rank=1,seed=9)
    radius=torch.tensor(2.,dtype=D,requires_grad=True)
    term=coulomb_subtree_term(t,A,radius,total_mass=4.,reduced_mass=1.,charge_product=-1.)
    E=SharedAngularOperator(t,[term]).energy(s)
    ref=-.25*math.exp(betaln(1.,1.5)-betaln(1.5,1.5))
    assert abs(float(E)-ref)<1e-10
    assert abs(float(torch.autograd.grad(E,radius)[0])+ref/2)<1e-10


def test_general_plane_rotation():
    from tope.quantum.perc.hyperspherical_recoupling import rotate_plane
    t=balanced(range(5))
    s=random_tree(t,3,rank=2,seed=16)
    x=torch.randn(30,5,dtype=D,generator=torch.Generator().manual_seed(16))
    x=x/x.norm(dim=-1,keepdim=True)
    for i,j in [(0,4),(3,1)]:
        angle=torch.tensor(.31,dtype=D)
        v=rotate_plane(s,i,j,angle)
        y=x.clone()
        y[:,i]=angle.cos()*x[:,i]-angle.sin()*x[:,j]
        y[:,j]=angle.sin()*x[:,i]+angle.cos()*x[:,j]
        assert v.tree==t
        assert torch.allclose(v.evaluate(x),s.evaluate(y),atol=1e-8,rtol=1e-8)
        assert torch.allclose(AngularOperator().overlap(v,v),AngularOperator().overlap(s,s),atol=1e-8)
