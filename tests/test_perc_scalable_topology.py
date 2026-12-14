"""Tests of the new sparse, persistence and learning interfaces."""
import numpy as np
import pytest
import torch
from scipy import sparse as sp
from scipy.sparse.linalg import LinearOperator
from tope.quantum.perc import (AdaptiveComplex,ChainComplex,HodgeOperator,OperatorMetric,MatrixFreeHodge,
    sparse_chain_reduce,embedded_persistence,sheaf_persistence,ConsistentRestrictionMaps,CellularSheaf,
    device_cancel_pivot,Representation,fit_joint_topology_policy,PERCSolver)

def triangle():
    return AdaptiveComplex.build(3,[(0,1),(0,2),(1,2),(0,1,2)]).chain_complex()

def test_sparse_metric_and_projections():
    c=triangle();G=sp.csr_matrix([[3.,.2,.1],[.2,2.,.4],[.1,.4,1.]])
    g=OperatorMetric(G)
    x=np.array([.1,.7,-.3]);np.testing.assert_allclose(g.solve(x),np.linalg.solve(G.toarray(),x),atol=1e-10)
    m=MatrixFreeHodge(c,1,{1:G});ref=HodgeOperator(c,1,{1:G})
    for k,v in m.decompose(x).items():np.testing.assert_allclose(v,ref.decompose(x)[k],atol=1e-9)
    a=ref.metrics[1]
    np.testing.assert_allclose(m.apply(x),a.whiten(ref.apply(a.whiten(x)),inverse=True),atol=1e-9)
    op=LinearOperator(G.shape,matvec=lambda x:G@x,dtype=float)
    with pytest.raises(ValueError):OperatorMetric(op)
    np.testing.assert_allclose(OperatorMetric(op,lower_bound=.4).solve(x),g.solve(x))
    with pytest.raises(ValueError):OperatorMetric(sp.csr_matrix([[1.,2.],[2.,1.]]))
    cycle=AdaptiveComplex.build(3,[(0,1),(0,2),(1,2)]).chain_complex()
    h=MatrixFreeHodge(cycle,1)
    parts=h.decompose(np.array([1.,-1.,1.]))
    np.testing.assert_allclose(parts["harmonic"],[1.,-1.,1.],atol=1e-9)

def test_large_sparse_path():
    n=1200;B=sp.diags([-np.ones(n-1),np.ones(n-1)],[0,-1],shape=(n,n-1),format="csr")
    c=ChainComplex([n,n-1],{1:B})
    G=sp.diags([-.1*np.ones(n-2),2*np.ones(n-1),-.1*np.ones(n-2)],[-1,0,1],format="csr")
    h=MatrixFreeHodge(c,1,{1:G},rtol=1e-8,maxiter=5000)
    # Range source avoids near-null low-frequency projection difficulties.
    x=np.ones(n-1);v=h.decompose(h.apply(x))
    np.testing.assert_allclose(v["exact"],h.apply(x),atol=2e-6)
    assert np.linalg.norm(v["harmonic"])<1e-5

def test_embedded_and_sheaf_persistence():
    c=triangle();scores={v:3. for v in c.labels[0]}
    scores.update({v:2. for v in c.labels[1]});scores.update({v:1. for v in c.labels[2]})
    a=embedded_persistence(scores);b=embedded_persistence(scores,kind="supremum")
    assert a["intervals"]==b["intervals"]
    assert (1,2.,1.,1) in a["intervals"]
    dims={v:1 for g in c.labels for v in g};maps={(v[:i]+v[i+1:],v):np.ones((1,1)) for g in c.labels[1:] for v in g for i in range(len(v))}
    sh=CellularSheaf(c,dims,maps)
    assert sheaf_persistence(sh,scores)["intervals"]==a["intervals"]
    scores[(0,1,2)]=4.
    assert embedded_persistence(scores)["intervals"]==embedded_persistence(scores,kind="supremum")["intervals"]
    with pytest.raises(ValueError):sheaf_persistence(sh,scores)

def test_sparse_filtered_contraction():
    c=triangle();births=[np.zeros(3),np.zeros(3),np.ones(1)]
    coarse,P,I,H,report=sparse_chain_reduce(c,births=births,max_pairs=10,device="cpu")
    assert coarse.betti()==c.betti() and len(report["moves"])==2
    assert coarse.dims==(1,1,1)
    assert all(sp.issparse(A) for A in P+I+H)
    allsame=sparse_chain_reduce(c,max_pairs=10)[0]
    assert allsame.dims==(1,0,0)

@pytest.mark.parametrize("device",["cpu","cuda","mps"])
def test_device_pivot(device):
    if device=="cuda" and not torch.cuda.is_available():pytest.skip("CUDA unavailable")
    if device=="mps" and not torch.backends.mps.is_available():pytest.skip("MPS unavailable")
    A=np.array([[2.,1.,3.],[4.,5.,0.],[0.,2.,1.]])
    r,c=np.nonzero(A);dtype=torch.float32 if device=="mps" else torch.float64
    x,y,v,shape=device_cancel_pivot(torch.tensor(r,device=device),torch.tensor(c,device=device),torch.tensor(A[r,c],dtype=dtype,device=device),A.shape,0,0)
    B=sp.csr_matrix((v.cpu().numpy(),(x.cpu().numpy(),y.cpu().numpy())),shape=shape).toarray()
    np.testing.assert_allclose(B,A[1:,1:]-np.outer(A[1:,0],A[0,1:])/A[0,0],atol=1e-6)

def test_consistent_learning():
    torch.manual_seed(4);c=triangle();dims={v:2 for g in c.labels for v in g}
    target=ConsistentRestrictionMaps(c,dims,1);model=ConsistentRestrictionMaps(c,dims,1)
    maps={k:v.detach() for k,v in target().items()}
    hist=model.fit(maps,steps=100)
    assert hist[-1]<hist[0]
    assert model.sheaf().max_defect<1e-10

def test_joint_learned_audit_and_response():
    a=AdaptiveComplex.build(3,[(0,1),(0,2),(1,2)])
    b=AdaptiveComplex.build(3,[(0,1,2)])
    reps=[Representation(a,2,1,0,"float64","rhf"),Representation(b,3,1,0,"float64","rhf")]
    policy=fit_joint_topology_policy([(i,r,[1.],{"energy":0.},{"betti":float(i)},float(i+1)) for i,r in enumerate(reps)])
    r,_,_=PERCSolver().optimize_representation(reps,lambda r:(None,1.,{"energy":0.}),{"energy":0.,"betti":0.},learned_model=policy,context=[1.],topology_audit=lambda r,s:{"betti":abs(r.complex.chain_complex().betti()[1]-1)})
    assert r==reps[0]
    K=np.array([[3.,.2,.1],[.2,2.,.4],[.1,.4,1.]])
    res=PERCSolver().solve_matrix_free_hodge_response(K,np.ones(3),chain=a.chain_complex(),rank=1,metrics={1:sp.csr_matrix(K)},omega=.1,damping=np.ones(3)*.2)
    np.testing.assert_allclose(res["action"],np.linalg.solve(K+(-.01+.02j)*np.eye(3),np.ones(3)),atol=1e-8)
