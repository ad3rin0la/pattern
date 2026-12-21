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


def test_orbital_link_exact_fermionic_rotation_and_retrieval():
    from _field_q.perc.density_transport import OrbitalLink,transport_orbitals
    gen=torch.Generator().manual_seed(12)
    U,_=torch.linalg.qr(torch.randn(4,4,dtype=torch.cdouble,generator=gen))
    link=OrbitalLink.from_overlap(U)
    state=ket('1100').add(ket('0011',.3j))
    rotated=transport_orbitals(state,range(4),link)
    assert rotated.error_bound<1e-8
    # Exterior-power oracle on the two-electron sector.
    for ids in itertools.combinations(range(4),2):
        bits=tuple(int(i in ids) for i in range(4))
        expected=torch.linalg.det(U[list(ids)][:,[0,1]])+.3j*torch.linalg.det(U[list(ids)][:,[2,3]])
        torch.testing.assert_close(rotated.state.entry(bits),expected,atol=1e-9,rtol=1e-9)
    field=DensityField(range(4),2,memory=OperatorDNC(max_channels=4,max_bond=32))
    a=field.sample(state,refine=True,time=0.)
    b,receipt=field.sample_in_frame(rotated.state,OrbitalLink.from_overlap(U.mH),
                                    refine=True,time=1.)
    assert a.accepted and b.accepted
    torch.testing.assert_close(a.coordinates,b.coordinates,atol=1e-8,rtol=1e-8)
    assert b.version==a.version
    assert b.reused_cells>0
    with pytest.raises(ValueError,match='subspace'):
        OrbitalLink.from_overlap(.8*U)
    with pytest.raises(ValueError,match='compression'):
        transport_orbitals(state,range(4),link,max_bond=1)


def test_adaptive_hierarchy_reroutes_dimer_correlations():
    dimer=ket('10').add(ket('01'))
    state=TensorTrain(dimer.cores+dimer.cores+dimer.cores)
    field=DensityField(range(6),3,adaptive_topology=True,
                       memory=OperatorDNC(max_channels=4,max_bond=32))
    rho=purified_density(state,range(6))
    old=field.hierarchy.objective(rho)
    sample=field.sample(state,refine=True,time=0.)
    assert sample.accepted and sample.topology_changed
    assert sample.cells[0].split in (2,4)
    assert field.hierarchy.objective(rho)<old
    assert max(c.depth for c in sample.cells)<field.modal_depth
    version=sample.version
    assert not field.sample(state,refine=True,time=1.).topology_changed
    assert field.memory.version==version


def test_learned_controller_uses_bounded_observed_refinement():
    from _field_q.perc.density_control import LearnedRefinement
    torch.manual_seed(4)
    controller=LearnedRefinement(hidden=8,replay_capacity=4)
    field=DensityField(range(2),1,controller=controller,refinement_budget=1,
                       memory=OperatorDNC(max_channels=3,max_bond=16))
    state=ket('10').add(ket('01',1j))
    first=field.sample(state,refine=True)
    assert first.refinement_count==1 and not first.accepted
    opt=torch.optim.Adam(controller.parameters(),lr=.01)
    losses=[controller.train_step(opt) for _ in range(30)]
    assert losses[-1]<losses[0]
    second=field.sample(state,refine=True)
    third=field.sample(state,refine=True)
    assert second.refinement_count<=1 and third.refinement_count<=1
    assert third.accepted and third.root_error_bound<1e-7
    assert len(controller.replay)<=4 and int(controller.updates)==30


def test_moving_frame_force_includes_ao_metric_and_gauge():
    from _field_q.perc.density_transport import moving_frame_force,orthonormal_frame
    z=torch.diag(torch.tensor([0.,1.],dtype=torch.double))
    eye=torch.eye(2,dtype=torch.double)
    create=torch.tensor([[0.,0.],[1.,0.]],dtype=torch.double)
    destroy=create.T
    v=torch.tensor([1.,.5],dtype=torch.double)
    def overlap(r):
        return eye+r[0]*torch.tensor([[.2,.1],[.1,.3]],dtype=r.dtype)
    def ao(r):
        return torch.diag(torch.stack((r[0],2+r[0]**2)))
    def generator(r):
        return r[0]*torch.tensor([[0.,1.],[-1.,0.]],dtype=r.dtype)
    def state(r,c):
        x=torch.linalg.solve(c,v)
        return ket('10',x[0]).add(ket('01',x[1]))
    def terms(r,c):
        h=c.T@ao(r)@c
        return (ProductTerm(h[0,0],(z,eye)),ProductTerm(h[1,1],(eye,z)),
                ProductTerm(h[0,1],(create,destroy)),ProductTerm(h[1,0],(destroy,create)))
    def nuclear(r):return r.square().sum()/2
    def analytic(r):return (v@ao(r)@v)/(v@overlap(r)@v)+nuclear(r)
    r=torch.tensor([.4],dtype=torch.double,requires_grad=True)
    e,f,c=moving_frame_force(r,overlap,state,terms,nuclear,generator_builder=generator)
    torch.testing.assert_close(c.T@overlap(r)@c,eye)
    torch.testing.assert_close(e,analytic(r))
    delta=1e-5
    torch.testing.assert_close(f,((analytic(r-delta)-analytic(r+delta))/(2*delta)).reshape(1),
                               atol=1e-9,rtol=1e-8)
    e2,f2,_=moving_frame_force(r,overlap,state,terms,nuclear)
    torch.testing.assert_close(e,e2)
    torch.testing.assert_close(f,f2)
    assert torch.isfinite(torch.autograd.grad(f.sum(),r)[0]).all()


@pytest.mark.parametrize('twoS',[0,2])
def test_native_su2_density_field_contraction(twoS):
    from _field_q.perc.compression.spin_tree import orbital_site
    from _field_q.perc.compression.su2_dmrg import SU2TreeDMRG
    from _field_q.perc.density_su2 import spin_tree_train,native_operator_expectation
    model=SU2TreeDMRG([orbital_site()]*2,(0,1),(2,twoS,0),cap=2,seed=3)
    state,err=spin_tree_train(model)
    assert err<1e-10
    field=DensityField(range(4),2,spin=(1,-1,1,-1),spin_target=0,
                       memory=OperatorDNC(max_channels=3,max_bond=32))
    result=field.sample_su2(model,refine=True)
    assert result.sample.accepted and result.target==(2,twoS,0)
    assert result.channel_error<1e-8
    # Independent spin-square oracle: (S+S- + S-S+)/2 at M=0.
    psi=torch.stack([state.entry(b) for b in itertools.product(range(2),repeat=4)])
    up=torch.zeros(4,4,dtype=psi.dtype)
    up[2,1]=1
    ident=torch.eye(4,dtype=psi.dtype)
    plus=torch.kron(up,ident)+torch.kron(ident,up)
    s2=(plus@plus.mH+plus.mH@plus)/2
    torch.testing.assert_close((psi.conj()@(s2@psi)).real,psi.real.new_tensor(twoS*(twoS+2)/4))
    # Complex global phase in the operator's factors survives grouped MPO contraction.
    matrix=torch.tensor([[1.,.2j],[-.3j,2.]],dtype=torch.cdouble)
    op=TensorTrain.product([matrix.flatten(),matrix.flatten()],.7j)
    target=dense(op)
    rho=dense(restrict(purified_density(state,range(4)),0,2)).to(target)
    expected=complex(torch.trace(target@rho))
    assert native_operator_expectation(model,op)==pytest.approx(expected,abs=1e-9)


def test_spin_scalar_frame_and_adaptive_ccann():
    from _field_q.perc.density_transport import OrbitalLink,transport_orbitals
    state=ket('1001').add(ket('0110',-1))
    # Start with real operator memory, then return through a complex gauge.
    state=TensorTrain(tuple(a.real for a in state.cores))
    spatial=torch.tensor([[1.,1j],[1j,1.]],dtype=torch.cdouble)/2**.5
    link=OrbitalLink.spin_scalar(spatial)
    transported=transport_orbitals(state,range(4),link)
    field=DensityField(range(4),2,spin=(1,-1,1,-1),spin_target=0,
        memory=OperatorDNC(max_channels=3,max_bond=32),adaptive_topology=True)
    class Model:
        modal=SimpleNamespace(in_features=5+field.modal_depth*3)
        def __call__(self,*args,modal):return modal.clone()
    h=SimpleNamespace(shape=state.shape,values=lambda *_:{})
    bridge=CCANNFeedback(h,Model(),None,torch.zeros(2,3,dtype=torch.double),None,
        SimpleNamespace(nsites=2),[],[(0,1)]*3,orbital_sites=range(4),orbital_atoms=(0,0,1,1))
    _,modal,a=bridge.report_field(state,field,refine=True,time=0.)
    _,modal2,b=bridge.report_field(transported.state,field,refine=True,time=1.,
                                   frame_link=OrbitalLink.spin_scalar(spatial.mH))
    assert a.accepted and b.accepted
    assert a.version==b.version
    torch.testing.assert_close(modal,modal2,atol=1e-8,rtol=1e-8)
    assert b.transport_error<1e-8 and b.orbital_subspace_error<1e-8


def test_native_su2_right_subtree_and_ccann():
    from _field_q.perc.compression.spin_tree import orbital_site
    from _field_q.perc.compression.su2_dmrg import SU2TreeDMRG
    from _field_q.perc.density_su2 import spin_tree_train
    model=SU2TreeDMRG([orbital_site()]*3,(0,(1,2)),(3,1,1),cap=2,seed=11)
    state,_=spin_tree_train(model)
    field=DensityField(range(6),3,spin=(1,-1)*3,spin_target=1,
                       memory=OperatorDNC(max_channels=3,max_bond=32))
    class Model:
        modal=SimpleNamespace(in_features=5+field.modal_depth*3)
        def __call__(self,*args,modal):return modal.clone()
    h=SimpleNamespace(shape=state.shape,values=lambda *_:{})
    bridge=CCANNFeedback(h,Model(),None,torch.zeros(3,3,dtype=torch.double),None,
        SimpleNamespace(nsites=3),[],[(0,1)]*5,orbital_sites=range(6),
        orbital_atoms=(0,0,1,1,2,2))
    _,modal,result=bridge.report_su2_field(model,field,refine=True)
    assert result.sample.accepted and result.channel_error<1e-8
    assert result.target==(3,1,1) and bridge.calls==1
    assert torch.isfinite(modal).all()


def test_arbitrary_fermionic_permutation_spectator_and_inverse():
    from _field_q.perc.orbital_ordering import permute_orbitals
    # Electron modes 0,2,3; middle spectator has three levels.
    basis=torch.eye(2,dtype=torch.cdouble)
    vib=torch.eye(3,dtype=torch.cdouble)
    a=TensorTrain.product((basis[1],vib[2],basis[0],basis[1]))
    b=TensorTrain.product((basis[0],vib[1],basis[1],basis[1]),.3j)
    state=a.add(b);sites=(0,2,3);order=(2,0,1)
    receipt=permute_orbitals(state,sites,order)
    for bits in itertools.product(range(2),range(3),range(2),range(2)):
        old=[bits[i] for i in sites]
        sign=(-1)**sum(old[order[i]]*old[order[j]] for i in range(3) for j in range(i+1,3)
                       if order[i]>order[j])
        new=list(bits)
        for i,label in zip(sites,order):new[i]=old[label]
        torch.testing.assert_close(receipt.state.entry(new),sign*state.entry(bits),
                                   atol=1e-9,rtol=1e-9)
    inv=tuple(order.index(i) for i in range(3))
    recovered=permute_orbitals(receipt.state,sites,inv).state
    torch.testing.assert_close(purified_density(state,sites).entry((0,3,3)),
                               purified_density(recovered,sites).entry((0,3,3)))


def test_unrestricted_adaptive_orbital_reordering():
    from _field_q.perc.orbital_ordering import ordering_cost
    # Two entangled pairs cross the original interval split: (0,2),(1,3).
    a=ket('1100').add(ket('1001')).add(ket('0110',-1)).add(ket('0011'))
    field=DensityField(range(4),2,adaptive_order=True,adaptive_topology=True,
                       memory=OperatorDNC(max_channels=3,max_bond=32))
    s=field.sample(a,refine=True,time=0.)
    affinity=s.density.gamma.abs().square()
    assert s.accepted and s.orbital_order!=tuple(range(4))
    assert ordering_cost(affinity,s.orbital_order)<ordering_cost(affinity,range(4))
    b=field.sample(a,refine=True,time=1.,orbital_order=(3,2,1,0))
    assert b.topology_changed and b.version>s.version
    assert b.accepted and b.permutation_error<1e-8
    torch.testing.assert_close(s.density.gamma,b.density.gamma)


def test_reduced_wigner_matches_magnetic_for_general_complex_mpo():
    from _field_q.perc.compression.spin_tree import orbital_site
    from _field_q.perc.compression.su2_dmrg import SU2TreeDMRG
    from _field_q.perc.density_su2 import native_operator_expectation
    model=SU2TreeDMRG([orbital_site()]*3,(0,(1,2)),(3,1,1),cap=2,seed=10)
    gen=torch.Generator().manual_seed(15)
    op=TensorTrain(tuple(torch.randn(l,4,r,dtype=torch.cdouble,generator=gen)
                         for l,r in [(1,2),(2,2),(2,2),(2,2),(2,2),(2,1)]))
    a=native_operator_expectation(model,op)
    b=native_operator_expectation(model,op,reduced=False)
    assert a==pytest.approx(b,abs=1e-9,rel=1e-9)


def test_native_reduced_spin_with_noncontiguous_orbitals():
    from _field_q.perc.compression.spin_tree import orbital_site
    from _field_q.perc.compression.su2_dmrg import SU2TreeDMRG
    from _field_q.perc.density_su2 import native_operator_expectation,spin_tree_train
    model=SU2TreeDMRG([orbital_site()]*3,((2,0),1),(3,1,1),cap=2,seed=10)
    state,_=spin_tree_train(model,max_bond=128)
    gen=torch.Generator().manual_seed(7)
    matrix=torch.randn(2,2,dtype=torch.cdouble,generator=gen)
    op=TensorTrain.product([matrix.flatten(),matrix.flatten()])
    rho=dense(restrict(purified_density(state,range(6)),2,4)).to(matrix)
    assert native_operator_expectation(model,op,2)==pytest.approx(complex(torch.trace(dense(op)@rho)),abs=1e-8)
    field=DensityField(range(6),3,spin=(1,-1)*3,spin_target=1,
                       memory=OperatorDNC(max_channels=3,max_bond=32))
    result=field.sample_su2(model,refine=True,orbital_order=(5,0,4,1,3,2))
    assert result.sample.accepted and result.channel_error<1e-8


def test_coupled_stationary_response_and_relaxed_hessian():
    from _field_q.perc.coupled_response import optimize_coupled,coupled_response
    H=torch.tensor([[4.,1.3],[1.3,2.]],dtype=torch.double)
    B=torch.tensor([[.5,1.],[1.1,-.3]],dtype=torch.double)
    G=torch.tensor([[3.,.2],[.2,2.]],dtype=torch.double)
    def energy(R,a,b):
        q=torch.cat((a,b))
        return q@H@q/2+q@B@R+R@G@R/2
    R=torch.tensor([.5,-.7],dtype=torch.double)
    z=torch.zeros(1,dtype=torch.double)
    sol=optimize_coupled(energy,R,z,z,tolerance=1e-10)
    assert sol.converged and sol.residual<1e-10
    result=coupled_response(energy,R,sol,response_tolerance=1e-10)
    expected=-torch.linalg.solve(H,B)
    torch.testing.assert_close(result.parameter_response,expected,atol=1e-9,rtol=1e-9)
    torch.testing.assert_close(result.relaxed_hessian,G+B.T@expected,atol=1e-9,rtol=1e-9)
    torch.testing.assert_close(result.force,-result.relaxed_hessian@R,atol=1e-9,rtol=1e-9)


def test_coupled_response_rejects_gauge_null_space():
    from _field_q.perc.coupled_response import optimize_coupled,coupled_response
    def energy(R,a,b):return (a+b-R).square().sum()+R.square().sum()
    R=torch.tensor([.3],dtype=torch.double)
    z=torch.zeros(1,dtype=torch.double)
    sol=optimize_coupled(energy,R,z,z)
    assert sol.converged
    with pytest.raises(ValueError,match="gauge-null"):
        coupled_response(energy,R,sol)


def test_reduced_wigner_ritz_sweep():
    from _field_q.perc.compression.spin_tree import orbital_site
    from _field_q.perc.compression.su2_dmrg import SU2TreeDMRG
    from _field_q.perc.reduced_spin import reduced_sweep,reduced_expectation
    model=SU2TreeDMRG([orbital_site()]*2,(0,1),(2,0,0),cap=2,seed=9)
    # Onsite occupation penalty and a site energy; lowest singlet has one
    # electron on each site. MPO sum with bond two.
    number=torch.diag(torch.tensor([0.,1.,1.,2.],dtype=torch.double))
    double=torch.diag(torch.tensor([0.,0.,0.,1.],dtype=torch.double))
    eye=torch.eye(4,dtype=torch.double)
    left=torch.stack((2*double+.2*number,eye)).reshape(1,2,4,4)
    right=torch.stack((eye,2*double)).reshape(2,1,4,4)
    history=reduced_sweep(model,(left,right),sweeps=3,tolerance=1e-10)
    assert history[-1]<=history[0]+1e-10
    assert history[-1]==pytest.approx(.2,abs=1e-9)
    assert float(reduced_expectation(model,(left,right)))==pytest.approx(.2,abs=1e-9)


def test_differentiable_frozen_permutation():
    from _field_q.perc.orbital_ordering import permute_orbitals
    t=torch.tensor(.4,dtype=torch.double,requires_grad=True)
    state=ket('110').add(ket('011',t))
    order=(2,1,0)
    x=permute_orbitals(state,range(3),order,differentiable=True).state
    y=x.entry((1,1,0)).real
    g,=torch.autograd.grad(y,t)
    torch.testing.assert_close(y,-t)
    torch.testing.assert_close(g,t.new_tensor(-1.))


def test_bound_aware_controller_training():
    from _field_q.perc.density_control import BoundAwareRefinement
    policy=BoundAwareRefinement(hidden=8,replay_capacity=16)
    field=DensityField(range(2),1,controller=policy,refinement_budget=2,
                       memory=OperatorDNC(max_channels=2,max_bond=16))
    state=ket('10').add(ket('01'))
    first=field.sample(state,refine=True)
    assert first.refinement_count<=2
    optimizer=torch.optim.Adam(policy.parameters(),lr=.01)
    losses=[policy.train_rank_step(optimizer) for _ in range(20)]
    assert losses[-1]<losses[0]
    assert field.sample(state,refine=True).accepted
