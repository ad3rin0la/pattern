import pytest
import torch
from tope.quantum.perc.compression.observable_resources import Observable, product_observable, optimize_observable_resources, optimize_independent_observables

D=torch.float64
I=torch.eye(2,dtype=D); X=torch.tensor([[0.,1.],[1.,0.]],dtype=D); Z=torch.diag(torch.tensor([1.,-1.],dtype=D))

def ghz(n):
    a=torch.zeros(1,2,2,dtype=D);a[0,0,0]=a[0,1,1]=2**-.5
    b=torch.zeros(2,2,2,dtype=D);b[0,0,0]=b[1,1,1]=1
    c=torch.zeros(2,2,1,dtype=D);c[0,0,0]=c[1,1,0]=1
    return (a,)+(b,)*(n-2)+(c,)

def test_independent():
    n=12; a=ghz(n); x=torch.arange(n,dtype=D)[:,None]
    obs=[product_observable('ZZ',[Z,Z]+[I]*(n-2),1e-9),product_observable('X_all',[X]*n,1e-9)]
    k=dict(rank_caps=(1,2),max_candidates=200,beam_width=8,cells=[tuple(range(n))],correlation_weights=torch.ones(n,n)-torch.eye(n))
    plans=optimize_independent_observables(a,x,obs,**k);joint=optimize_observable_resources(a,x,obs,**k)
    assert max(plans['ZZ'].selected.ranks)==1
    assert min(plans['X_all'].selected.ranks)==2
    assert min(joint.selected.ranks)==2
    assert all(e<1e-9 for p in plans.values() for e in p.selected.errors.values())

def test_wavefunction_constraint():
    a=ghz(4);x=torch.arange(4)[:,None];o=product_observable('ZZ',[Z,Z,I,I],1e-9)
    p=optimize_observable_resources(a,x,[o],rank_caps=(1,2),tensor_tol=.01)
    assert p.selected.ranks==(2,2,2) and p.exhaustive
    with pytest.raises(ValueError,match='no feasible'):optimize_observable_resources(a,x,[o],rank_caps=(1,),tensor_tol=.01)

def test_complex_expectation():
    a=list(ghz(3));a[0]=a[0].to(torch.complex128);a[0][0,1,1]*=1j;a[1:]=[v.to(torch.complex128) for v in a[1:]]
    Y=torch.tensor([[0,-1j],[1j,0]],dtype=torch.complex128)
    o=product_observable('YXX',[Y,X,X],1e-10);p=optimize_observable_resources(a,[[0],[1],[2]],[o],rank_caps=(1,2))
    assert p.selected.ranks==(2,2) and p.selected.errors['YXX']<1e-10

def test_nonproduct_mpo():
    a=ghz(2);w0=torch.stack([Z,X])[None];w1=torch.stack([Z,X])[:,None]
    o=Observable('ZZ+XX',(w0,w1),1e-10)
    p=optimize_observable_resources(a,[[0],[1]],[o],rank_caps=(1,2))
    assert p.selected.ranks==(2,) and p.selected.errors[o.name]<1e-10
