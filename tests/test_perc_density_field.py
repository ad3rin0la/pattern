"""Finite-chart density-field regression tests, independent of graph extras."""
from pathlib import Path
from types import ModuleType, SimpleNamespace
import itertools
import sys

import pytest
import torch

root = Path(__file__).resolve().parents[1] / 'tope' / 'quantum'
for name, path in [('_field_q',root),('_field_q.perc',root/'perc'),
                   ('_field_q.perc.compression',root/'perc'/'compression')]:
    package=ModuleType(name)
    package.__path__=[str(path)]
    sys.modules[name]=package

from _field_q.perc.density_field import (
    TensorTrain,SpatialHierarchy,OperatorDNC,JointTemporalModes,DensityField,
    purified_density,conservative_force,variational_energy,restrict,product,
)
from _field_q.perc.mps_solver import ProductTerm
from _field_q.perc.electron_nuclear_ccann import CCANNFeedback


def ket(bits,coefficient=1):
    basis=torch.eye(2,dtype=torch.cdouble)
    return TensorTrain.product([basis[int(i)] for i in bits],coefficient)


def dense(op):
    n=len(op.cores)
    v=torch.stack([op.entry(i) for i in itertools.product(range(4),repeat=n)])
    return v.reshape((2,)*(2*n)).permute(
        tuple(range(0,2*n,2))+tuple(range(1,2*n,2))).reshape(2**n,2**n)


def test_purification_partial_trace_and_connected_aggregation():
    x=ket('100').add(ket('011',1j))
    rho=purified_density(x,(0,2))
    expected=torch.diag(torch.tensor([0.,.5,.5,0.],dtype=torch.cdouble))
    torch.testing.assert_close(dense(rho),expected)
    for cell,marginal,connected in SpatialHierarchy(2).fields(rho):
        d=dense(marginal)
        assert torch.linalg.eigvalsh(d).min()>=0
        torch.testing.assert_close(d.trace(),d.new_tensor(1))
        if cell.stop-cell.start==2:
            a,b=restrict(rho,0,1),restrict(rho,1,2)
            torch.testing.assert_close(dense(connected)+dense(product(a,b)),expected)
            for i,j in [(0,1),(1,2)]:
                torch.testing.assert_close(dense(restrict(connected,i,j)),torch.zeros_like(dense(a)))


def test_operator_discovery_distinguishes_three_body_phase_without_atlas():
    a=ket('111000').add(ket('000111'))
    b=ket('111000').add(ket('000111',1j))
    field=DensityField(range(6),3,memory=OperatorDNC(max_channels=3,max_bond=32))
    s=field.sample(a,refine=True,time=0.)
    t=field.sample(b,refine=True,time=1.)
    assert s.accepted and t.accepted
    assert s.root_error_bound<1e-6 and t.root_error_bound<1e-6
    torch.testing.assert_close(s.density.gamma,t.density.gamma)
    torch.testing.assert_close(s.density.Gamma,t.density.Gamma)
    assert t.fits[0].rank==2
    assert field.temporal.times==[1.]
    u=field.sample(a,time=2.)
    v=field.sample(b,time=3.)
    assert u.version==v.version
    assert not torch.allclose(u.coordinates,v.coordinates)
    assert v.prediction_error is not None
    assert len(field.temporal.rows)==3
    assert all(len(x)<=3 for x in field.memory.bases.values())
    assert not hasattr(field.memory,'_states')


def test_fail_closed_on_sector_and_rank():
    field=DensityField(range(2),1,memory=OperatorDNC(max_channels=1,max_bond=16))
    assert field.sample(ket('10'),refine=True).accepted
    sample=field.sample(ket('01'),refine=True)
    assert not sample.accepted
    assert sample.root_error_bound>.1
    with pytest.raises(ValueError,match='charge sector'):
        field.sample(ket('00').add(ket('11')),refine=True)
    spinfield=DensityField(range(2),1,spin=(1,-1),spin_target=1)
    with pytest.raises(ValueError,match='charge sector'):
        spinfield.sample(ket('01'))


def test_joint_temporal_modes_rank_and_error():
    engine=JointTemporalModes(window=3,max_rank=1,tolerance=1e-12)
    for i in range(4):
        assert engine.append(i,torch.tensor([i+1.,2*(i+1.)],dtype=torch.double),1)<1e-12
    assert engine.times==[1.,2.,3.]
    torch.testing.assert_close(engine.predict(4.),torch.tensor([5.,10.],dtype=torch.double))
    assert engine.append(4.,torch.tensor([1.,0.],dtype=torch.double),1)>.1
    engine.append(5.,torch.tensor([1.,0.],dtype=torch.double),2)
    assert engine.times==[5.]


def test_shared_ccann_packet_and_frozen_gradient():
    field=DensityField(range(2),1,probes=((0,1),),memory=OperatorDNC(max_channels=3,max_bond=16))
    class Model:
        modal=SimpleNamespace(in_features=13)
        def __call__(self,*args,modal):
            return modal.clone()
    h=SimpleNamespace(shape=(2,2),values=lambda *_:{})
    bridge=CCANNFeedback(h,Model(),None,torch.zeros(2,3,dtype=torch.double),None,
        SimpleNamespace(nsites=2),[],[(0,1)],orbital_sites=(0,1),orbital_atoms=(0,1))
    a=ket('10').add(ket('01',1j))
    _,modal,sample=bridge.report_field(a,field,refine=True,time=0.)
    assert sample.accepted and bridge.calls==1
    assert modal[0,-1]==pytest.approx(.5)
    theta=torch.tensor(.8,dtype=torch.double,requires_grad=True)
    x=ket('10').add(ket('01',1j*theta))
    _,_,sample=bridge.report_field(x,field)
    g,=torch.autograd.grad(sample.coordinates.square().sum(),theta)
    assert torch.isfinite(g)


def test_conservative_force_with_state_response_and_normalization():
    z=torch.diag(torch.tensor([0.,1.],dtype=torch.cdouble))
    eye=torch.eye(2,dtype=torch.cdouble)
    def state(r):
        return ket('10',torch.cos(r[0])).add(ket('01',torch.sin(r[0])))
    def terms(r):
        return (ProductTerm(r[0],(z,eye)),ProductTerm(2.,(eye,z)))
    def nuclear(r):
        return r.square().sum()/2
    r=torch.tensor([.7],dtype=torch.double,requires_grad=True)
    e,f=conservative_force(r,state,terms,nuclear)
    expected=r[0]*torch.cos(r[0])**2+2*torch.sin(r[0])**2+nuclear(r)
    torch.testing.assert_close(e,expected)
    def energy(x):
        return variational_energy(state(x),terms(x),nuclear(x))
    delta=1e-5
    torch.testing.assert_close(f,(energy(r-delta)-energy(r+delta)).reshape(1)/(2*delta),rtol=1e-8,atol=1e-9)
    assert torch.isfinite(torch.autograd.grad(f.sum(),r)[0]).all()


def test_temporal_forecast_reuses_certified_cell_channels():
    a=ket('10').add(ket('01',1j))
    field=DensityField(range(2),1,memory=OperatorDNC(max_channels=3,max_bond=16))
    first=field.sample(a,refine=True,time=0.)
    second=field.sample(a,refine=True,time=1.)
    assert first.accepted and second.accepted
    assert second.reused_cells==len(second.cells)
    torch.testing.assert_close(first.coordinates,second.coordinates)
    changed=field.sample(ket('10'),refine=True,time=2.)
    assert changed.reused_cells<len(changed.cells)
    assert changed.accepted
