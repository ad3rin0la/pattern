import math
import numpy as np
import pytest
import torch
from tope.quantum.perc.adaptive_topology import *

def test_discovery_closure_and_persistence():
    cells=connected_candidates(4,[(0,1),(1,2)],max_order=3,seeds=[(0,3)])
    assert (0,1,2) in cells and (0,3) in cells
    c=AdaptiveComplex.build(4,[(0,1,2)])
    assert (0,2) in c.closure and (0,2) not in c.active
    assert (c.boundary(1)@c.boundary(2)).nnz==0
    with pytest.raises(ValueError):connected_candidates(4,[(0,1)],max_candidates=4)
    scores={(0,1):2.,(1,2):2.,(0,2):2.,(0,1,2):1.}
    bars=persistence(scores)
    assert any(d==1 and b==2 and e==1 for d,b,e,_ in bars)
    assert sum(d==0 and e==-math.inf for d,b,e,_ in bars)==1

def test_observable_support_and_unknown_tail():
    q=physical_scores({(0,1):{"e":.1,"f":4.}},{"e":1.,"f":2.})
    assert q[(0,1)]==2
    c=observable_complexes(3,{"energy":{(0,1):2},"spin":{(1,2):3}},{"energy":1,"spin":1})
    assert (0,1) not in c["spin"].active
    assert (0,1) in union_complex(c).active
    a=audit_omission([(0,1),(1,2)],[(0,1)],{(1,2):{"e":.05}},{"e":.1})
    assert not a.passed and math.isinf(a.bounds["e"])
    assert audit_omission([(0,1),(1,2)],[(0,1)],{(1,2):{"e":.05}},{"e":.1},tail_bounds={"e":.01}).passed

def test_hierarchy_rank_and_schur():
    a=np.array([[0,9,1,1],[9,0,1,1],[1,1,0,8],[1,1,8,0]],float)
    tree=correlation_hierarchy(a)
    assert {tuple(c.sites) for c in tree.root.children}=={(0,1),(2,3)}
    assert schmidt_rank(np.diag([4.,.1]),.11)==(1,.1,True)
    assert not schmidt_rank(np.diag([4.,.1]),.01,cap=1)[2]
    with pytest.raises(RuntimeError):choose_tensor_topology([tree],lambda t:(1,{"e":2}),{"e":1})
    A=np.array([[5,1,2],[1,4,1],[2,1,6]],complex);b=np.array([1.,2.,3.])
    S,r,lift=schur_reduce(A,b,[2,0])
    assert np.allclose(lift(np.linalg.solve(S,r)),np.linalg.solve(A,b))

def test_self_consistency_and_cycle():
    c=AdaptiveComplex.build(2)
    d=c.refine(add=[(0,1)])
    result=self_consistent_topology(c,lambda x:len(x.active),lambda x,s:d,lambda x,s:(0.,True))
    assert result.converged and result.complex==d
    result=self_consistent_topology(c,lambda x:0,lambda x,s:d if x==c else c,lambda x,s:(0.,True))
    assert not result.converged and result.reason=="topology cycle"
    assert not self_consistent_topology(c,lambda x:0,lambda x,s:x,lambda x,s:(0.,False),max_iterations=2).converged

def test_transition_force_and_dynamics():
    R=torch.tensor([[.5]],dtype=torch.double)
    pot=AdaptiveCellPotential(lambda x:.5*x.square().sum(),{(0,):lambda x:x.sum()**2},{(0,):lambda x:x.sum()})
    e,f=energy_force(pot,R)
    h=1e-5
    assert torch.allclose(f,-(pot(R+h)-pot(R-h))/(2*h),atol=1e-8)
    path=verlet(pot,R,torch.zeros_like(R),torch.ones(1,dtype=R.dtype),.001,200)
    assert max(abs(x[2]-path[0][2]) for x in path)<1e-5
    ref=torch.eye(2,dtype=R.dtype)
    aligned,s=align_frame(ref,ref.flip(1))
    assert torch.allclose(aligned,ref)
