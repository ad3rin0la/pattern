import torch
import pytest
from tope.quantum.perc.compression.geometric import compress_geometric, mean_width

def test_width():
    assert mean_width([[0.,0.],[3.,4.]])==5
    assert abs(mean_width([[0.,0.],[1.,0.],[.5,3**.5/2]],samples=50000)-1.5)<.025

def test_nonlocal_pairs():
    a=torch.eye(2,dtype=torch.float64)/2**.5
    t=torch.einsum('ac,bd->abcd',a,a)
    x=torch.tensor([[0.,0.],[1.,0.],[2.,0.],[3.,0.]])
    r=compress_geometric(t,x,cells=((0,2),(1,3)),rank_caps=(1,2,4),exhaustive=True,weights=(.1,2,2,1),tensor_tol=1e-9,correlation_tol=1e-9,probes={'spin_proxy':(t,1e-9)})
    assert r.relative_error<1e-9 and r.pair_rdm_error<1e-9
    assert max(r.ranks)==2 and 1 in r.ranks
    assert torch.allclose(r.reconstruct(),t)
    assert r.observable_errors['spin_proxy']<1e-9
    assert r.as_tensor_train().parameters==sum(c.numel() for c in r.cores)

def test_infeasible():
    with pytest.raises(ValueError,match='no feasible'):
        compress_geometric(torch.eye(2),[[0.],[1.]],rank_caps=(1,),tensor_tol=1e-9)

def test_complex():
    t=torch.tensor([[1.,0.],[0.,1j]],dtype=torch.complex128)
    r=compress_geometric(t,[[0.],[1.]],rank_caps=(2,),tensor_tol=1e-9,correlation_tol=1e-9)
    assert torch.allclose(r.reconstruct(),t)

def test_rigid_motion():
    t=torch.arange(16,dtype=torch.float64).reshape(2,2,2,2)+1
    x=torch.tensor([[0.,0.],[0.,1.],[2.,0.],[1.,1.]],dtype=torch.float64)
    a=compress_geometric(t,x,rank_caps=(1,2,4),exhaustive=True)
    b=compress_geometric(t,x@torch.tensor([[0.,1.],[-1.,0.]],dtype=x.dtype)+3,rank_caps=(1,2,4),exhaustive=True)
    assert abs(a.objective-b.objective)<1e-10

def test_original_order_comparison():
    a=torch.eye(2,dtype=torch.float64)/2**.5
    t=torch.einsum('ad,be,cf->abcdef',a,a,a)
    x=torch.arange(6,dtype=torch.float64).reshape(-1,1)
    kw=dict(cells=((0,3),(1,4),(2,5)),rank_caps=(1,2,4,8),weights=(.1,2,2,1),tensor_tol=1e-9,correlation_tol=1e-9)
    b=compress_geometric(t,x,candidate_orders=[range(6)],**kw)
    r=compress_geometric(t,x,**kw)
    assert r.costs['storage']<b.costs['storage'] and r.objective<b.objective
    assert r.pair_rdm_error<1e-9 and r.relative_error<1e-9
