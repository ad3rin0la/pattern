import torch
import pytest
from tope.quantum.perc import PERCSolver,AdaptiveComplex,Representation,device_connected_cells,refine_with_bounds

def test_bounded_refinement_and_joint_choice():
    c=AdaptiveComplex.build(3);cells=[(0,1),(1,2)]
    def bound(c,state):return {s:{"energy":.2 if s==(0,1) else .01} for s in cells},{"energy":.01}
    result,a=refine_with_bounds(c,cells,lambda c:len(c.active),bound,{"energy":.05})
    assert result.converged and a.passed and (0,1) in result.complex.active and (1,2) not in result.complex.active
    r=[Representation(c,1,1,0,"float32","rhf"),Representation(result.complex,2,2,0,"float64","rks")]
    selected,_,_=PERCSolver().optimize_representation(r,lambda x:(None,x.rank,{"energy":.1/x.rank}),{"energy":.06})
    assert selected==r[1]

def test_device_cells():
    e=torch.tensor([[0,1],[1,2],[2,3]])
    rows=device_connected_cells(4,e,max_order=3,block=1)
    assert set(map(tuple,rows[2].tolist()))=={(0,1,2),(1,2,3)}
    with pytest.raises(ValueError):device_connected_cells(4,e,max_candidates=5)

def test_reference_free_native():
    z=[1]*4
    R=torch.tensor([[0.,0.,0.],[0.,0.,.74],[0.,0.,20.],[0.,0.,20.74]],dtype=torch.double)
    # Explicit supplied demonstration bound, not a derived certificate.
    def bound(c,state):return {},{"energy":1.}
    out=PERCSolver().solve(z,R,forces=False,groups=[[0,1],[2,3]],cutoff=2.,
             tolerances={"energy":1.},topology_options={"bound_provider":bound,"bound_kind":"calibrated"})
    assert out.diagnostics["reference_solves"]==0 and out.diagnostics["subset_solves"]==2

def test_tree_transport():
    from tope.quantum.perc.compression.su2_dmrg import SU2TreeDMRG
    from tope.quantum.perc.compression.spin_tree import orbital_site
    from tope.quantum.perc.compression.state_transport import dense_tree_state
    m=SU2TreeDMRG([orbital_site()]*3,((0,1),2),(2,0,0),cap=4)
    new,a=PERCSolver().transport_state(m,(2,(0,1)),cap=4)
    assert a["fidelity"]>1-1e-10
    torch.testing.assert_close(dense_tree_state(m),dense_tree_state(new),atol=1e-9,rtol=1e-9)
    with pytest.raises(ValueError):PERCSolver().transport_state(m,(2,(0,1)),max_dim=1)

def test_electronic_feedback_and_calibration():
    from tope.quantum.perc.topology_refinement import GroupedOmissionCalibration
    cal=GroupedOmissionCalibration.fit([(i,{"energy":.1},{"energy":.2}) for i in range(10)],alpha=.2)
    assert abs(cal.margins["energy"]-.1)<1e-12
    with pytest.raises(ValueError):GroupedOmissionCalibration.fit([(0,{"energy":0.},{"energy":1.})],training_groups=[0])
    z=[1]*4;R=torch.tensor([[0.,0.,0.],[0.,0.,.74],[0.,0.,20.],[0.,0.,20.74]],dtype=torch.double)
    def predictor(c,state,electronic):
        assert all("density" in electronic[s] for s in c.active)
        return {},{"energy":.1}
    out=PERCSolver().solve(z,R,forces=False,groups=[[0,1],[2,3]],cutoff=2.,
       tolerances={"energy":.3},topology_options={"electronic_bound_provider":cal.provider(predictor),"bound_kind":"calibrated"})
    assert out.diagnostics["electronic_feedback"] and out.diagnostics["reference_solves"]==0

def test_adaptive_qmmm_transition():
    z=[1]*4;solver=PERCSolver()
    R=torch.tensor([[0.,0.,0.],[0.,0.,.74],[0.,0.,3.],[0.,0.,3.74]],dtype=torch.double)
    def residual(qm,r):
        mm=[i for i in range(4) if i not in qm]
        f=torch.zeros_like(r)
        if not mm:return r.new_zeros(()),f
        a=solver.solve_fixed([1]*len(mm),r[mm],method="rhf")
        f[mm]=a.forces
        return a.energy,f
    def ref(r):
        a=solver.solve_fixed(z,r,method="rhf")
        return a.energy,a.forces
    policy=solver.adaptive_qmmm(z,core=[0,1],fragments=[[2,3]],fragment_charges=[0,0],
      atomic_mm_charges=[0.]*4,mm_residual=residual,anchor=0,inner=2.,outer=5.,
      reference=ref,energy_tol=1.,force_tol=1.)
    a=policy.evaluate(R);assert len(a.active)==2 and abs(float(a.weights.sum())-1)<1e-12
    h=1e-4;d=torch.zeros_like(R);d[2,2]=h
    fd=-(policy.evaluate(R+d).energy-policy.evaluate(R-d).energy)/(2*h)
    torch.testing.assert_close(a.forces[2,2],fd,atol=1e-5,rtol=1e-4)
