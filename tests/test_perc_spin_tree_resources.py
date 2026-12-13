import math
import torch
import pytest
from tope.quantum.perc.compression.spin_tree import SpinTree, spin_site, orbital_site, cg, expect
from tope.quantum.perc.compression.resource_extensions import exact_cartesian_response, response_subspaces, generate_cells, ccann_order_charts, CorrelatedCellHead, smooth_energy
from tope.quantum.perc.compression.graph_resources import GraphState,candidate_graphs
from tope.quantum.perc.compression.metal_benchmark import reference
from tope.quantum.perc.compression import metal_benchmark
from pathlib import Path
import json
D=torch.float64

def test_singlet_and_triplet():
    for s,y in ((0,[0,1,-1,0]),(2,[0,1,1,0])):
        ref=torch.tensor(y,dtype=D)/math.sqrt(2);m=SpinTree([spin_site()]*2,(0,1),ref,target=(0,s,0));assert abs(torch.vdot(ref,m.state()))>1-1e-12
        z=torch.diag(torch.tensor([-1.,1.],dtype=D));assert abs(m.product_expectation(m.compile_product(),[z,z])+1)<1e-12
    assert abs(cg(1,1,0).square().sum()-1)<1e-12

def test_fermionic_swap():
    ref=torch.zeros(16,dtype=D);ref[6]=1/math.sqrt(2);ref[9]=-1/math.sqrt(2);m=SpinTree([orbital_site()]*2,(1,0),ref,target=(2,0,0));assert abs(torch.vdot(ref,m.state()))>1-1e-12
    with pytest.raises(ValueError,match='parity-odd'):m.product_expectation(m.compile_product(),[torch.ones(4,4),torch.eye(4)])

def test_published_integrals():
    rows=json.loads(Path(metal_benchmark.__file__).with_name('metal_integrals.json').read_text())
    for row in rows:
        y,ops,e,dim,sd=reference(row);assert abs(expect(y,ops['spin_residual']))<1e-10
        if row.get('reference') is not None:assert abs(e-row['reference'])<1e-8

def test_exact_response():
    H=torch.diag(torch.tensor([0.,2.],dtype=D));g=torch.tensor([.3,.2,-.1],dtype=D);V=g[:,None,None]*torch.tensor([[0.,1.],[1.,0.]],dtype=D);r,_,_=exact_cartesian_response(H,V)
    assert torch.allclose(r[2],-torch.outer(g,g),atol=1e-12)
    assert torch.allclose(r[4],3*torch.einsum('i,j,k,l->ijkl',g,g,g,g),atol=1e-12)
    with pytest.raises(ValueError,match='degenerate'):exact_cartesian_response(torch.zeros(2,2),V)

def test_fixed_ccann_charts_and_long_range_head():
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]],dtype=D,requires_grad=True);z=torch.tensor([1,8,1]);corr=torch.zeros(3,3,dtype=D);corr[0,2]=corr[2,0]=.9
    model=lambda z,r,cells,**kw:r.square().sum()*0+len(cells);head=CorrelatedCellHead().double();charts,cells=ccann_order_charts(model,z,x.detach(),max_order=3,cutoff=1.1,correlation=corr,correlation_floor=.5,cell_factory=tuple,long_range_head=head)
    assert (0,1,2) in cells and charts[0](x)==0
    e=charts[2](x);g=torch.autograd.grad(e,x)[0];assert torch.isfinite(g).all() and g.sum(0).norm()<1e-10
    assert torch.allclose(e,charts[2](x+3),atol=1e-10)

def test_general_cycle():
    graph=GraphState([2]*4,[(0,1),(1,2),(2,3),(0,3)],[2]*4);y=graph.state();assert abs(y.norm()-1)<1e-10
    assert any(len(e)>=4 for e in candidate_graphs([[0],[1],[2],[3]]))
    assert torch.autograd.grad(y[0],graph.params)[0].shape==graph.params[0].shape

def test_conservative_force():
    x=torch.tensor([.5],dtype=D,requires_grad=True);charts=[lambda r:r.square().sum(),lambda r:2*r.square().sum()+.1];scores=[lambda r:r[0]];e,_=smooth_energy(x,charts,scores);f=-torch.autograd.grad(e,x)[0];h=1e-5;fd=-(smooth_energy(x+h,charts,scores)[0]-smooth_energy(x-h,charts,scores)[0])/(2*h);assert torch.allclose(f,fd,atol=1e-8)
