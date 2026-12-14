"""Independent numerical controls for typed energetic and chain operators."""
import numpy as np
import pytest
import torch
from scipy import sparse
from tope.quantum.perc import (PERC,Coupling,AdaptiveComplex,ChainComplex,CellMetric,HodgeOperator,
    generalized_incidence,incidence_gram,chain_defect,CellularSheaf,chain_reduce,chain_map_defect,
    DeviceHodge,PERCSolver,Representation,select_representation)

def triangle(fill=True):
    cells={0:((0,),(1,),(2,)),1:((0,1),(0,2),(1,2))}
    if fill:cells[2]=((0,1,2),)
    return ChainComplex.simplicial(cells)

def test_generalized_incidence_is_not_boundary():
    c=triangle();a=generalized_incidence(*c.labels[:2]);b=generalized_incidence(*c.labels[1:])
    np.testing.assert_array_equal((a@b).toarray(),np.full((3,1),2.))
    assert chain_defect(a,b)["absolute"]>0
    with pytest.raises(ValueError):ChainComplex(c.dims,{1:a,2:b})
    assert c.validate()[1]["nonzeros"]==0 and c.betti()==(1,0,0)
    L=incidence_gram([(a,np.ones(3))],3).toarray()
    assert np.linalg.eigvalsh(L).min()>-1e-12
    ac=AdaptiveComplex.build(3,[(0,1,2)])
    assert ac.incidence(1,2).shape==(0,1)
    assert ac.incidence(1,2,closed=True).shape==(3,1)

def test_embedded_infimum_supremum():
    ac=AdaptiveComplex.build(3,[(0,1,2)])
    a,Q=ac.embedded(kind="infimum");b,U=ac.embedded(kind="supremum")
    assert a.dims==(3,0,0) and b.dims==(3,1,1)
    assert a.betti()==b.betti()==(3,0,0)
    assert ac.chain_complex().betti()==(1,0,0)
    assert (0,1) not in ac.active
    # For a closed triangle boundary all three modes agree.
    ac=AdaptiveComplex.build(3,[(0,1),(0,2),(1,2)])
    assert ac.embedded()[0].betti()==(1,1)

def test_weighted_hodge_and_orientation():
    c=triangle();G={0:[1.,2.,3.],1:[[3.,.2,.1],[.2,2.,.4],[.1,.4,1.]],2:[2.]}
    h=HodgeOperator(c,1,G);L=h.apply(np.eye(3))
    np.testing.assert_allclose(L,L.T,atol=1e-12)
    assert np.linalg.eigvalsh(L).min()>0
    x=np.array([.1,.7,-.3]);parts=h.decompose(x)
    np.testing.assert_allclose(sum(parts.values()),x,atol=1e-12)
    assert abs(parts["exact"]@np.asarray(G[1])@parts["coexact"])<1e-12
    B=c.boundary(1).toarray();y=np.array([.3,-.2,.6])
    assert np.allclose((B@x)@(np.asarray(G[0])*y),x@np.asarray(G[1])@h.adjoint(1,y))
    S=np.diag([-1.,1.,-1.])
    rev=ChainComplex(c.dims,{1:B@S,2:S@c.boundary(2).toarray()})
    Gr=dict(G);Gr[1]=S@np.asarray(G[1])@S
    np.testing.assert_allclose(np.linalg.eigvalsh(HodgeOperator(rev,1,Gr).apply(np.eye(3))),np.linalg.eigvalsh(L))
    with pytest.raises(ValueError):CellMetric([-1.,2.],2)
    with pytest.raises(ValueError):CellMetric([[1.,2.],[2.,1.]],2)
    cycle=triangle(False);z=HodgeOperator(cycle,1)
    assert z.bases()["harmonic"].shape[1]==cycle.betti()[1]==1
    np.testing.assert_allclose(z.apply(z.bases()["harmonic"]),0.,atol=1e-12)

def test_sheaf_consistency():
    c=triangle();dims={s:1+len(s)%2 for g in c.labels for s in g}
    # Maps are rank-one transports through a common scalar channel.
    maps={}
    for group in c.labels[1:]:
        for s in group:
            for i in range(len(s)):
                f=s[:i]+s[i+1:];A=np.zeros((dims[s],dims[f]));A[0,0]=1
                maps[f,s]=A
    sh=CellularSheaf(c,dims,maps)
    assert sh.max_defect==0
    np.testing.assert_allclose((sh.coboundary(1)@sh.coboundary(0)).toarray(),0.)
    h=sh.hodge(1);assert h.bases()["harmonic"].shape[1]==sh.dual_chain.betti()[1]
    bad={k:v.copy() for k,v in maps.items()};bad[((0,),(0,1))][0,0]=2
    with pytest.raises(ValueError):CellularSheaf(c,dims,bad)

def test_chain_contraction():
    for c in (triangle(),triangle(False),AdaptiveComplex.build(4,[(0,1,2,3)]).chain_complex()):
        coarse,P,I,H,report=chain_reduce(c,max_pairs=20)
        assert coarse.betti()==c.betti()
        assert sum(coarse.dims)<sum(c.dims)
        assert chain_map_defect(c,coarse,P)["passed"]
        assert chain_map_defect(coarse,c,I)["passed"]
        assert max(max(e) for e in report["homotopy_residuals"])<1e-9
    c=triangle(False);bad=[np.eye(n) for n in c.dims];bad[1][0,0]=2
    assert not chain_map_defect(c,c,bad)["passed"]

def test_hodge_response_cross_sectors():
    c=triangle(False);h=HodgeOperator(c,1);bases=h.bases()
    u=bases["exact"][:,0];v=bases["harmonic"][:,0]
    K=4*np.eye(3)+.5*(np.outer(u,v)+np.outer(v,u))
    b=u+v
    result=PERCSolver().solve_hodge_response(K,b,chain=c,rank=1)
    np.testing.assert_allclose(result["action"],np.linalg.solve(K,b),atol=1e-10)
    assert np.linalg.norm(result["blocks"]["harmonic","exact"])>1e-3
    assert result["reconstruction_error"]<1e-9

@pytest.mark.parametrize("device",["cpu","cuda","mps"])
def test_device_hodge(device):
    if device=="cuda" and not torch.cuda.is_available():pytest.skip("CUDA unavailable")
    if device=="mps" and not torch.backends.mps.is_available():pytest.skip("MPS unavailable")
    c=triangle();G={0:[1.,2.,3.],1:[2.,4.,6.]};h=HodgeOperator(c,1,G)
    dtype=torch.float32 if device=="mps" else torch.float64
    D=DeviceHodge(c,1,G,device=device,dtype=dtype,block=1)
    x=torch.tensor([1.,2.,3.],device=device,dtype=dtype,requires_grad=True)
    y=D.apply(x);L=h.apply(np.eye(3))
    np.testing.assert_allclose(y.detach().cpu().numpy(),L@np.arange(1.,4.),atol=1e-5)
    y.sum().backward()
    np.testing.assert_allclose(x.grad.cpu().numpy(),L@np.ones(3),atol=1e-5)

def test_joint_topology_audit():
    a=AdaptiveComplex.build(3,[(0,1,2)]);b=AdaptiveComplex.build(3,[(0,1),(0,2),(1,2)])
    candidates=[Representation(a,3,1,0,"float64","rhf"),Representation(b,2,1,0,"float64","rhf")]
    base=b.chain_complex().betti()[1]
    r,_,_=select_representation(candidates,lambda r:(None,1.,{"energy":0.}),{"energy":0.,"betti_error":0.},
        topology_audit=lambda r,state:{"betti_error":abs(r.complex.chain_complex().betti()[1]-base)})
    assert r==candidates[1]
