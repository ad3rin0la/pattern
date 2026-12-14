import torch
from tope.quantum.perc.hyperspherical import balanced,harmonic_labels,evaluate,recouple
from tope.quantum.perc.hyperspherical_tensor import AngularTree,AngularMPO,analytic_recoupling,degree_block
from tope.quantum.perc.hyperspherical_dynamics import (
    block_action,lowest_states,stationary_chart_energy,cusp_weak_form,CovariantRadial,
    hybrid_quadrature_ritz)

D=torch.double

def test_recursive_tree_amplitudes_overlap():
    t=(0,1)
    one=torch.ones(1,dtype=D)
    b={0:{0:one,1:one},1:{0:one,1:one},
       t:{(0,0,1):one.reshape(1,1,1),(1,1,0):2*one.reshape(1,1,1)}}
    net=AngularTree(t,b)
    x=torch.tensor([[.6,.8],[1.,0.]],dtype=D)
    y=evaluate(x,t,((0,0,1),(1,1,0)))
    assert torch.allclose(net.amplitudes(x)[2].squeeze(-1),y[:,0]+2*y[:,1])
    assert torch.allclose(net.overlap(net)[2],torch.tensor([[5.]],dtype=D))

def test_analytic_recoupling_and_derivative():
    t=balanced(range(3));u=((0,1),2)
    labels=tuple(harmonic_labels(t,2));other=tuple(harmonic_labels(u,2))
    theta=torch.tensor(.3,dtype=D,requires_grad=True)
    c,s=theta.cos(),theta.sin();z=theta*0;o=z+1
    Q=torch.stack((c,-s,z,s,c,z,z,z,o)).reshape(3,3)
    A=analytic_recoupling(t,u,labels,other,Q)
    B=recouple(t,u,2,Q.detach()).matrix
    assert torch.allclose(A,B,atol=1e-9)
    assert torch.allclose(A.T@A,torch.eye(len(labels),dtype=D),atol=1e-9)
    g=torch.autograd.grad(A[0,0],theta)[0]
    assert torch.isfinite(g)

def test_product_mpo():
    a=torch.tensor([1.,2.],dtype=D).reshape(1,2,1)
    b=torch.tensor([3.,4.],dtype=D).reshape(1,2,1)
    X=torch.tensor([[0.,1.],[1.,0.]],dtype=D)
    I=torch.eye(2,dtype=D)
    op=AngularMPO(((1.,(X,I)),(.2,(I,X))))
    v=torch.kron(a.flatten(),b.flatten())
    H=torch.kron(X,I)+.2*torch.kron(I,X)
    assert torch.allclose(op.expectation([a,b],[a,b]),v@H@v)
    y=op.apply([a,b])
    assert torch.allclose(torch.einsum("aib,bjc->ij",*y).flatten(),H@v)
    assert torch.equal(degree_block(X,[0,1],[0,1],[-1,1]),X)

def test_block_ritz_and_metric_force():
    H=torch.tensor([[0.,.2,0.],[.2,1.,.1],[0.,.1,2.]],dtype=D)
    action=block_action(lambda x:H[:2,:2]@x,lambda x:H[2:,2:]@x,
                        lambda x:H[:2,2:]@x,lambda x:H[2:,:2]@x,2,1)
    e,V,r=lowest_states(action,3,2)
    assert torch.allclose(e,torch.linalg.eigvalsh(H)[:2],atol=1e-9)
    x=torch.tensor(2.,dtype=D,requires_grad=True)
    v=torch.ones((1,1),dtype=D)/2**.5
    E=stationary_chart_energy(lambda v:3*x*v,v,[1.],metric_action=lambda v:x*v)
    assert torch.allclose(E,torch.tensor(3.,dtype=D))
    assert abs(torch.autograd.grad(E,x)[0])<1e-10

def test_cusp_hybrid_and_radial():
    base=torch.eye(3,dtype=D);grad=torch.zeros((3,3,1),dtype=D)
    J=torch.zeros(3,dtype=D);g=torch.zeros((3,1),dtype=D)
    w=torch.ones(3,dtype=D);v=torch.arange(3,dtype=D).requires_grad_()
    H,S=cusp_weak_form(base,grad,J,g,v,w)
    assert torch.allclose(H,torch.diag(v)) and torch.allclose(S,base)
    result=hybrid_quadrature_ritz(base[:,:1],grad[:,:1],base[:,1:],grad[:,1:],J,g,v,w)
    assert abs(result["energy"].item())<1e-10
    assert torch.allclose(torch.autograd.grad(result["energy"],v)[0],torch.tensor([1.,0.,0.],dtype=D))
    grid=torch.linspace(.1,2.,20,dtype=D)
    radial=CovariantRadial(grid,1,lambda x:0*x)
    y=torch.sin(torch.pi*torch.arange(1,21,dtype=D)/21)[:,None]
    y=y/y.norm()
    out,report=radial.step(y,.01)
    assert report["norm_error"]<1e-10
    assert abs(float(out.norm())-1)<1e-10


def test_tt_round_and_residual():
    from tope.quantum.perc.hyperspherical_tensor import tt_round,tt_overlap,tt_residual
    a=torch.arange(1.,5.,dtype=D).reshape(1,2,2)
    b=torch.arange(2.,6.,dtype=D).reshape(2,2,1)
    v=torch.einsum("aib,bjc->ij",a,b).flatten()
    c,err=tt_round([a,b],1)
    w=torch.einsum("aib,bjc->ij",*c).flatten()
    assert torch.allclose((v-w).norm(),err,atol=1e-10)
    X=torch.tensor([[0.,1.],[1.,0.]],dtype=D)
    I=torch.eye(2,dtype=D)
    op=AngularMPO(((1.,(X,I)),(.2,(I,X))))
    H=torch.kron(X,I)+.2*torch.kron(I,X)
    e,r=tt_residual(op,[a,b])
    ref=v@H@v/(v@v)
    assert torch.allclose(e,ref)
    assert torch.allclose(r,(H@v-ref*v).norm()/v.norm(),atol=1e-10)
    assert torch.allclose(tt_overlap([a,b],[a,b]),v@v)
