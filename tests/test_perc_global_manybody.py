import math
import itertools
import numpy as np
import pytest
import torch
from tope.quantum.perc.global_complex import GlobalComplex
from tope.quantum.perc.global_tensor_operators import hierarchical_channels,tt_distinct_contract,tucker_distinct_contract,HierarchicalOperator
from tope.quantum.perc.global_manybody import global_channels,dense_global_channels,fragment_increments
from tope.quantum.perc.global_cumulants import connected_cumulant,reconstruct,set_partitions
from tope.quantum.perc.hierarchical_response import HierarchicalResponse,nonlinear_response,aggregation
from tope.quantum.perc.hierarchical_incidence import hasse_edges
from tope.quantum.perc.adaptive_range import GlobalChart,AdaptiveGlobalRange,calibrate_global_margin
from tope.quantum.perc.global_error_audit import GlobalTolerance,global_audit
from tope.quantum.perc.multifidelity_potential import MultimodalPERC

def system():
    R=torch.tensor([[0.,0.,0.],[1.,0.,0.],[4.5,0.,0.],[8.,0.,0.],[9.,1.,0.],[13.,0.,0.]],dtype=torch.double)
    return R,GlobalComplex.from_groups([(0,1),(2,3),(4,5)],6)

def test_coverage():
    R,c=system();counts=c.order_counts(6)
    for k in range(1,7):
        assert sum(v[k-1] for v in counts.values())==math.comb(6,k)
        assert sum(math.prod(math.comb(len(s),m) for s,m in b) for b in c.occupancy_blocks(k))==math.comb(6,k)
    assert c.interaction_owner((0,2,5)) is c.root
    assert len(list(set_partitions(range(6))))==203

def test_exact_factorized_channels_and_forces():
    R,c=system();R.requires_grad_()
    torch.manual_seed(4)
    v=torch.randn(6,3,dtype=R.dtype)*.4+R[:,0,None]*.01
    a=global_channels(R,v,c,6,local_order=3)
    b=dense_global_channels(R,v,c,6,local_order=3)
    for s in a:torch.testing.assert_close(a[s],b[s],atol=1e-10,rtol=1e-10)
    e=sum(x.sum() for x in a.values());f=sum(x.sum() for x in b.values())
    torch.testing.assert_close(torch.autograd.grad(e,R,retain_graph=True)[0],torch.autograd.grad(f,R)[0],atol=1e-10,rtol=1e-10)

def test_tt_tucker_distinct():
    torch.manual_seed(2)
    for k in (3,4,5,6):
        n=6;ranks=[1]+[2]*(k-1)+[1]
        cs=[torch.randn(ranks[i],n,ranks[i+1],dtype=torch.double)*.3 for i in range(k)]
        fs=[torch.randn(n,2,dtype=torch.double)*.3 for i in range(k)]
        core=torch.randn(*([2]*k),dtype=torch.double)
        # Ordered dense tensors, masked to distinct tuples; independent oracle.
        T=cs[0][0]
        for x in cs[1:]:T=torch.tensordot(T,x,dims=1)
        T=T.squeeze(-1)
        U=core
        for f in fs:U=torch.tensordot(U,f,dims=([0],[1]))
        ids=list(itertools.permutations(range(n),k));ix=tuple(torch.tensor(ids).T)
        torch.testing.assert_close(tt_distinct_contract(cs),T[ix].sum()/math.factorial(k),atol=1e-10,rtol=1e-9)
        torch.testing.assert_close(tucker_distinct_contract(core,fs),U[ix].sum()/math.factorial(k),atol=1e-10,rtol=1e-9)

def test_cumulants_and_mobius():
    f=lambda s: sum(s)+ (7 if len(s)==3 else 0)
    a=fragment_increments([(0,),(1,),(2,)],f,3)
    assert a[(0,1,2)]==7 and reconstruct(a,(0,1,2))==10
    assert connected_cumulant((0,1,2),lambda s:math.prod(i+1 for i in s))==0
    assert len(hasse_edges([(0,),(1,),(2,),(0,1),(0,2),(1,2),(0,1,2)])[0])==9

def test_nonlinear_response():
    import scipy.sparse as sp
    h=HierarchicalResponse(sp.csr_matrix([[2.]]))
    d,_=nonlinear_response(h,[np.ones(1)]*3,{2:lambda a,b:3*a*b})
    assert np.allclose(d[(0,)],.5)
    assert np.allclose(d[(0,1)],-.375)
    assert np.allclose(d[(0,1,2)],.84375)

def test_global_audit_adaptive():
    tol=GlobalTolerance(.1,.1,.1,.1)
    ref=dict(energy=0.,forces=torch.zeros(3),response=torch.ones(1),coefficients={(0,1,2):1.})
    assert global_audit(ref,ref,tol).accepted
    assert math.isinf(calibrate_global_margin([("one",ref,ref,[0.,0.,0.,0.])],tol))
    R=torch.ones(1,3,dtype=torch.double)
    charts=[GlobalChart("near",4,2,2,1,lambda r:r.square().sum()),GlobalChart("global",8,6,4,2,lambda r:2*r.square().sum())]
    p=AdaptiveGlobalRange(charts,lambda r,i:torch.stack([r[0,0]*.7]*4),margin=0.)
    a=p.evaluate(R)
    d=torch.zeros_like(R);d[0,0]=1e-5
    fd=-(p.evaluate(R+d).energy-p.evaluate(R-d).energy)/2e-5
    torch.testing.assert_close(a.forces[0,0],fd,atol=1e-6,rtol=1e-6)
    q=AdaptiveGlobalRange(charts,None).evaluate(R)
    assert q.active==("global",)

def test_multimodal_global_six_body():
    torch.manual_seed(1)
    R,c=system();z=torch.tensor([1]*6)
    m=MultimodalPERC(width=6,rank=2,order=3,global_order=6,global_rank=3,fidelities=("a",)).double()
    with torch.no_grad():
        m.global_fusion[0].readout.fill_(.2)
        m.global_fusion[0].order_gate.weight.zero_();m.global_fusion[0].order_gate.bias.fill_(1.)
    e,f,d=m.energy_forces(z,R,global_complex=c)
    assert d["global_by_order"].shape==(5,)
    assert d["global_by_order"][-1].abs()>0
    dr=torch.zeros_like(R);dr[2,0]=1e-5
    fd=-(m(z,R+dr,global_complex=c)-m(z,R-dr,global_complex=c))/2e-5
    torch.testing.assert_close(f[2,0],fd,atol=2e-5,rtol=2e-5)
    torch.testing.assert_close(f.sum(0),torch.zeros(3,dtype=R.dtype),atol=1e-8,rtol=0)


def test_distant_cluster_response():
    from tope.quantum.perc.nonlocal_modal_fusion import GlobalManyBodyFusion
    torch.manual_seed(9)
    R=torch.tensor([[0.,0.,0.],[9.,0.,0.],[18.,0.,0.]],dtype=torch.double,requires_grad=True)
    c=GlobalComplex.from_groups([(0,),(1,),(2,)],3)
    m=GlobalManyBodyFusion(4,2,max_order=3).double()
    with torch.no_grad():m.readout.fill_(1.)
    x=torch.ones(3,5,4,dtype=R.dtype)
    e,d=m(R,x,c,adaptive=False)
    f=torch.autograd.grad(e,R)[0]
    assert f.norm()>1e-9
    assert d["global_by_order"][1].abs()>1e-10
    assert torch.allclose(f.sum(0),torch.zeros(3,dtype=R.dtype),atol=1e-10)
