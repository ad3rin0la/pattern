"""Regression tests for bidirectional PERC-EN/ATG-CCANN coupling."""
import math
import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from functools import reduce
from tope.quantum.perc.adaptive_complex import AdaptiveComplex
from tope.quantum.perc.atg_ccann import ATGPhysicalCCANN, MessagePlan
from tope.quantum.perc.electron_nuclear import ProductTerm, TensorTrain, Controls, Observable, Hamiltonian, HBAR
from tope.quantum.perc.electron_nuclear_mpo import MPOHamiltonian, ReuseAdaptiveEN
from tope.quantum.perc.electron_nuclear_ccann import ModalChannel, FieldChannel, CCANNFeedback, VariationalENField, CoupledCCANNEN

D=torch.float64

def fixture(levels=3):
    ds=(2,levels,levels);eye=tuple(torch.eye(d,dtype=D) for d in ds)
    def term(c,**ops):
        a=list(eye)
        for i,o in ops.items():a[int(i[1:])]=o
        return ProductTerm(c,tuple(a))
    Z=torch.diag(torch.tensor([1.,-1.],dtype=D));X=torch.tensor([[0.,1.],[1.,0.]],dtype=D)
    q=torch.diag(torch.arange(1,levels,dtype=D).sqrt(),diagonal=1);q=q+q.T
    n=torch.diag(torch.arange(levels,dtype=D))
    terms=(term(.21,s0=Z),term(.17,s1=n),term(.23,s2=n),term(.12,s0=X,s1=q),term(.09,s0=Z,s2=q),term(.025,s1=q,s2=q))
    H=Hamiltonian(terms,1)
    x=TensorTrain.product([torch.eye(d,dtype=torch.complex128)[0] for d in ds])
    obs=(Observable('z',(term(1.,s0=Z),),.01,2.),Observable('q',(term(1.,s1=q),),.02,2*float(torch.linalg.matrix_norm(q,ord=2))))
    channels=(FieldChannel((0,0,0),(term(.045,s0=X),)),FieldChannel((2,0,0),(term(.035,s0=Z,s2=q),)))
    report=dict(metric=torch.tensor([2.,2.5,3.],dtype=D).reshape(3,1,1),source=torch.tensor([.3,.2,-.1],dtype=D).reshape(3,1,1),edge_weights=torch.tensor([.4,.6],dtype=D).reshape(2,1,1),cell_weights=torch.ones(3,dtype=D),gates=torch.ones((3,1,1),dtype=D),extra_energy=torch.tensor(.01,dtype=D))
    plan=MessagePlan.build(AdaptiveComplex.build(2,[(0,1)]))
    return H,x,obs,channels,report,plan

def dense(x):
    a=x.cores[0][0]
    for c in x.cores[1:]:a=torch.tensordot(a,c,dims=([-1],[0]))
    return a[...,0].detach().numpy().ravel()

def mat(terms):
    return sum(complex(t.coefficient)*reduce(np.kron,[o.detach().numpy() for o in t.operators]) for t in terms)

def compare(H,x,obs,channels,report,plan,T):
    field=VariationalENField(H,report,plan,channels)
    m=report['metric'].detach().numpy().ravel()
    K=np.diag(m); _,_,_,f,g=plan.indices(torch.device('cpu'))
    for i,j,w in zip(f,g,report['edge_weights'].detach().numpy().reshape(-1)):
        d=np.zeros(len(m));d[int(i)]=1;d[int(j)]=-1;K+=w*np.outer(d,d)
    b=report['source'].detach().numpy().ravel()
    gate=(report['cell_weights'][:,None,None]*report['gates']).detach().numpy()
    ops=[np.zeros((18,18),complex) for _ in m]
    for c in channels:
        ops[np.ravel_multi_index(c.index,report['metric'].shape)]=gate[c.index]*mat(c.terms)
    h0=mat(H.terms)
    def get(z):
        qq=np.array([np.vdot(z,A@z).real for A in ops]);v=np.linalg.solve(K,b-qq)
        return h0+sum(a*o for a,o in zip(v,ops)),v,qq
    a=field.evaluate(x);refh,refv,qq=get(dense(x))
    assert np.max(abs(a['field'].flatten().numpy()-refv))<1e-10
    assert np.linalg.norm(mat(a['terms'])-refh)<1e-10
    e_ref=np.vdot(dense(x),h0@dense(x)).real-.5*(b-qq)@refv+float(report['extra_energy'].detach())
    assert abs(a['energy']-e_ref)<1e-10
    c=Controls(state_tolerance=.001,energy_tolerance=.001,schmidt_tolerance=.001,order=6,max_rank=8)
    solver=CoupledCCANNEN(field,obs,c)
    y,hist=solver.run(x,T,.25)
    sol=solve_ivp(lambda t,z:-1j/HBAR*(get(z)[0]@z),(0.,T),dense(x),rtol=1e-12,atol=1e-14)
    assert sol.success
    error=float(np.linalg.norm(dense(y)-sol.y[:,-1]))
    assert error<=hist[-1]['bound']+1e-10
    assert hist[-1]['bound']<=solver.budget
    assert max(r['energy_error'] for r in hist)<=c.energy_tolerance
    return hist,refv

def test_nonlinear_field_certificate():
    H,x,obs,channels,report,plan=fixture()
    hist,v=compare(H,x,obs,channels,report,plan,2.)
    assert np.linalg.norm(np.array(hist[-1]['field'])-v)>1e-5

def test_native_atg_modal_and_field():
    H,x,obs,channels,_,plan=fixture()
    torch.manual_seed(4)
    z=torch.tensor([1,8]);p=torch.tensor([[0.,0.,0.],[1.,0.,0.]],dtype=D);m=torch.tensor([1.,16.],dtype=D)
    model=ATGPhysicalCCANN(4,1,0,modal_width=1,r_on=.5,r_off=3.)
    fb=CCANNFeedback(H,model,z,p,m,plan,[ModalChannel(0,0,obs[0].terms)],[(0,),(1,)])
    report,modal=fb.report(x)
    assert modal[0,0]==1 and modal[1,0]==0
    assert report['residual']<1e-9 and torch.isfinite(report['site_states']).all()
    assert set(fb(x,(1,1),(1.,2.),(0,1),.01)).issubset({0,1})
    compare(H,x,obs,channels,report,plan,.5)

def test_rank_adviser_cannot_accept_failed_step():
    # Rank-one input starts with two spare ranks. With three levels both
    # bonds already saturate their exact limits, so no adviser is eligible.
    H,x,obs,_,_,_=fixture(levels=4)
    calls=[]
    def adviser(x,caps,scores,eligible,allocation):
        calls.append(tuple(eligible));return (999,)  # invalid suggestion -> baseline
    class Trigger(ReuseAdaptiveEN):
        def __init__(self,*a):super().__init__(*a);self.n=0
        def _trial(self,x,dt,caps,alloc):
            self.n+=1
            if self.n==1:return None,math.inf,[1.,1.],{}
            return super()._trial(x,dt,caps,alloc)
    s=Trigger(MPOHamiltonian(H.terms,1),obs,Controls(state_tolerance=.001,schmidt_tolerance=.001,order=6,max_rank=8))
    y,h=s.run(x,.25,.25,rank_refiner=adviser)
    assert calls and sum(r['attempts'] for r in h)>1
    err=float(np.linalg.norm(dense(y)-expm(-1j*.25/HBAR*mat(H.terms))@dense(x)))
    assert err<=h[-1]['bound']+1e-10

def test_zero_field_gate():
    H,x,obs,channels,report,plan=fixture()
    report['gates'].zero_()
    f=VariationalENField(H,report,plan,channels)
    assert f.lipschitz==0
    assert np.allclose(mat(f.evaluate(x)['terms']),mat(H.terms))

def test_shared_vibration_feedback():
    from tope.quantum.perc.vibration_response import VibrationResponse
    H,x,obs,_,_,plan=fixture()
    torch.manual_seed(4)
    z=torch.tensor([1,8]); p=torch.tensor([[0.,0.,0.],[1.,0.,0.]],dtype=D)
    m=torch.tensor([1.,16.],dtype=D)
    model=ATGPhysicalCCANN(4,1,0,modal_width=1,r_on=.5,r_off=3.)
    response=VibrationResponse([[2.,.1],[.1,2.]],[1.,16.],[1.],[[.2,.1]])
    fb=CCANNFeedback(H,model,z,p,m,plan,[],[(0,),(1,)],
        vibration_response=response,vibration_coordinates=[obs[0].terms,obs[1].terms],
        vibration_sites=[(0,0),(1,0)])
    report,modal=fb.report(x)
    expected=response.site_force_features(torch.tensor([1.,0.],dtype=D),[(0,0),(1,0)],2,1)
    assert torch.allclose(modal,expected)
    assert torch.isfinite(report['site_states']).all()
