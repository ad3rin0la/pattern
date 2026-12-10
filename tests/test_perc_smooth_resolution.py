"""Adaptive resolution parity, conservative dynamics and native rank transition."""
import math
import os
import pytest
import torch
from tope.quantum.perc.compression import (
    smooth_gate,Transition,Resolution,SmoothResolution,torch_energy_forces,
    weights_and_gradients,BlendedERI,ERIFactors,THCFactors,blend_mpo,blend_tt,
    align_factor_block,MPO,TensorTrain,MassHierarchy,lifted_spatial_resolution,
    harmonic_free_energy_correction,verlet_step,switching_work,canonical_step,
    AdaptiveCholeskyRHF,
)
from tope.quantum.perc import molecular_integrals,molecular_rhf
from tope.quantum.perc.native.gaussian import build
from tope.quantum.perc.compression.cholesky import differentiate_cholesky
DT=torch.float64


def model(scale,offset=0.):
    return torch_energy_forces(lambda r:scale*.5*r.square().sum()+offset)


def controller():
    return SmoothResolution([
        Resolution("low",2,1,1,model(1.)),
        Resolution("high",4,4,0,model(2.,.3)),
    ],[Transition(lambda r:r.square().sum(),.25,1.25)])


def test_transition_force_and_endpoints():
    m=controller()
    for x in (.1,.5,.8,1.1,1.5):
        r=torch.tensor([[x]],dtype=DT)
        a=m.evaluate(r)
        d=1e-5
        fd=-(m.evaluate(r+d).energy-m.evaluate(r-d).energy)/(2*d)
        assert a.forces.item()==pytest.approx(fd.item(),abs=2e-8)
        torch.testing.assert_close(a.weights.sum(),r.new_ones(()))
    assert m.evaluate(torch.tensor([[.1]],dtype=DT)).active==("low",)
    assert m.evaluate(torch.tensor([[1.5]],dtype=DT)).active==("high",)
    r=torch.tensor([[.8]],dtype=DT)
    a=m.evaluate(r)
    assert a.transition_forces.abs().max()>0
    m.reference=model(1.);m.energy_tol=0.;m.force_tol=0.
    with pytest.raises(RuntimeError,match="audit failed"):m.evaluate(r,audit=True)


def test_verlet_crosses_transition_and_work():
    m=controller();r=torch.tensor([[.2]],dtype=DT);p=torch.tensor([[1.5]],dtype=DT)
    E=m.energy_forces(r)[0]+.5*p.square().sum()
    peak=0.;visited=False
    for _ in range(1000):
        r,p,e=verlet_step(m,r,p,[1.],.001)
        peak=max(peak,float(abs(e-E)))
        visited=visited or len(m.evaluate(r).active)==2
    assert visited and peak<2e-5
    other=SmoothResolution([Resolution("new",2,1,0,model(2.))],[])
    torch.testing.assert_close(switching_work(m,other,r),other.energy_forces(r)[0]-m.energy_forces(r)[0])


def test_gauge_invariant_eri_and_tensor_sums():
    L=torch.tensor([[1.,.2],[.1,.4],[.6,.2]],dtype=DT)
    Q=torch.tensor([[0.,1.],[-1.,0.]],dtype=DT)
    aligned,s=align_factor_block(L,L@Q)
    torch.testing.assert_close(aligned,L)
    a=ERIFactors(2,L);b=ERIFactors(2,L@Q)
    p=torch.tensor([[1.,.1],[.1,.8]],dtype=DT)
    w=torch.tensor([.4,.6],dtype=DT,requires_grad=True)
    for x,y in zip(BlendedERI([a,b],w).jk(p),a.jk(p)):torch.testing.assert_close(x,y)
    thc=THCFactors(torch.eye(2,dtype=DT),torch.eye(2,dtype=DT),0.)
    for x,y,z in zip(BlendedERI([a,thc],w).jk(p),a.jk(p),thc.jk(p)):
        torch.testing.assert_close(x,w[0]*y+w[1]*z)
    v=torch.tensor([1.,2.],dtype=DT)
    t=TensorTrain.product([v,v]);u=TensorTrain.product([v,-v])
    value=blend_tt([t,u],w).entry((0,1))
    torch.testing.assert_close(value,2*(w[0]-w[1]))
    X=torch.diag(v);H=MPO.product([X,X]);K=MPO.product([X,-X])
    psi=[torch.tensor([1.,0.],dtype=DT).reshape(1,2,1)]*2
    result=blend_mpo([H,K],w).expectation(psi)
    torch.testing.assert_close(result,w[0]-w[1])
    torch.testing.assert_close(torch.autograd.grad(result,w)[0],torch.tensor([1.,-1.],dtype=DT))


def test_lifted_spatial_and_entropy():
    h=MassHierarchy.from_partitions([1.,1.],[[(0,1)]])
    a=lifted_spatial_resolution(h,1,lambda q:.5*q.square().sum(),
                                residual_energy=lambda y,q:.5*y.square().sum())
    r=torch.tensor([[.2],[-.4]],dtype=DT)
    e,f=a.energy_forces(r)
    torch.testing.assert_close(e,.5*r.square().sum());torch.testing.assert_close(f,-r)
    k=torch.diag(torch.tensor([2.,3.],dtype=DT))
    assert harmonic_free_energy_correction(k,2.).item()==pytest.approx(-math.log(6)/4)


def test_delayed_acceptance_target():
    target=SmoothResolution([Resolution("target",1,1,0,model(1.))],[])
    cheap=SmoothResolution([Resolution("cheap",1,1,0,model(.5))],[])
    r=torch.zeros((1,1),dtype=DT);gen=torch.Generator().manual_seed(321)
    samples=[]
    for i in range(4500):
        r,ok=canonical_step(target,r,1.,1.,generator=gen,proposal_model=cheap)
        if i>=500:samples.append(r.item())
    s=torch.tensor(samples,dtype=DT)
    assert abs(s.mean())<.15 and .78<s.var()<1.25


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    return build(output=tmp_path_factory.mktemp("adaptive-native")/"gaussian.so",
                 openmp=os.environ.get("PERC_TEST_OPENMP")=="1")


def test_native_rank_transition_force(native):
    z=[1,1];r=torch.tensor([[0.,0.,0.],[0.,0.,1.4]],dtype=DT)
    full=molecular_integrals(z,r,backend="cpp",native_library=native,
                             eri_format="cholesky",cholesky_tolerance=1e-10)
    piv=full.eri.pivots
    assert len(piv)>1
    m=AdaptiveCholeskyRHF(z,[piv[:1],piv],[Transition(lambda r:(r[0]-r[1]).square().sum(),1.5,2.5)],native_library=native)
    a=m.evaluate(r)
    assert len(a.active)==2
    d=torch.zeros_like(r);d[1,2]=1e-4
    fd=-(m.evaluate(r+d).energy-m.evaluate(r-d).energy)/2e-4
    torch.testing.assert_close(a.forces[1,2],fd,atol=1e-5,rtol=1e-4)
    torch.testing.assert_close(a.forces.sum(0),torch.zeros(3,dtype=DT),atol=1e-8,rtol=0.)
    assert a.transition_forces.abs().max()>0


def test_cholesky_directional_derivative():
    from tope.quantum.perc.compression import pivoted_cholesky
    A=torch.tensor([[2.,.3,.1],[.3,1.2,.2],[.1,.2,.8]],dtype=DT)
    B=torch.tensor([[.1,.2,0.],[.2,.1,.1],[0.,.1,-.1]],dtype=DT)
    def fit(g):return pivoted_cholesky(2,diagonal=lambda:g.diag(),column=lambda p:g[:,p],fixed_pivots=(0,1),require_converged=False)
    L=fit(A);dL=differentiate_cholesky(L,lambda p:B[:,p])
    torch.testing.assert_close(dL,(fit(A+1e-5*B).packed-fit(A-1e-5*B).packed)/2e-5,atol=1e-9,rtol=1e-8)


def test_lazy_operator_chart_rank_transition():
    from tope.quantum.perc.compression import OperatorResolution,SmoothOperatorFamily
    v=torch.tensor([1.,2.],dtype=DT);x=torch.tensor([2.,1.],dtype=DT)
    t=TensorTrain.product([v,v]);u=t.add(TensorTrain.product([x,x]))
    seen=[]
    def factory(name,obj):
        def f(r):seen.append(name);return obj
        return f
    family=SmoothOperatorFamily([OperatorResolution("r1",factory("r1",t),1),
                    OperatorResolution("r2",factory("r2",u),2)],
                    [Transition(lambda r:r.square().sum(),.25,1.)],"tt")
    for coord,names in ((.1,["r1"]),(.8,["r1","r2"]),(1.2,["r2"])):
        seen.clear()
        r=torch.tensor([coord],dtype=DT,requires_grad=True)
        op,meta=family.evaluate(r)
        assert seen==names and tuple(names)==meta["active"]
        value=op.entry((0,0))
        derivative=torch.autograd.grad(value,r,allow_unused=True)[0]
        fd=(family(r+1e-5).entry((0,0))-family(r-1e-5).entry((0,0)))/2e-5
        torch.testing.assert_close(derivative,fd.expand_as(r),atol=1e-7,rtol=1e-6)
    assert family(torch.tensor([.1],dtype=DT)).cores[0].shape[-1]==1
    assert family(torch.tensor([1.2],dtype=DT)).cores[0].shape[-1]==2


def test_ccann_body_order_promotion():
    from tope.quantum.perc import PhysicalCCANN,PhysicalCell
    from tope.quantum.perc.compression import ccann_resolution
    torch.manual_seed(2)
    net=PhysicalCCANN(width=4).double()
    z=torch.tensor([1,1,1])
    cells=[PhysicalCell((0,1)),PhysicalCell((1,2)),PhysicalCell((0,2))]
    a=ccann_resolution(net,z,cells,name="pairs",rank=1)
    b=ccann_resolution(net,z,cells+[PhysicalCell((0,1,2))],name="triples",rank=2)
    m=SmoothResolution([a,b],[Transition(lambda r:(r[0]-r[1]).square().sum(),.5,2.)])
    r=torch.tensor([[0.,0.,0.],[1.,0.,0.],[.4,.8,0.]],dtype=DT)
    out=m.evaluate(r)
    d=torch.zeros_like(r);d[1,0]=1e-5
    fd=-(m.evaluate(r+d).energy-m.evaluate(r-d).energy)/2e-5
    torch.testing.assert_close(out.forces[1,0],fd,atol=2e-7,rtol=1e-5)
    torch.testing.assert_close(out.forces.sum(0),torch.zeros(3,dtype=DT),atol=1e-8,rtol=0.)
