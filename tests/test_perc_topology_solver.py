"""Integration regressions use the real unified solver and fixed charts."""
import numpy as np
import pytest
import torch
from tope.quantum.perc import PERCSolver,AdaptiveComplex
from tope.quantum.perc.solver import device_pairs,FragmentChart,fragment_resolution,topology_policy,solver_resolution
from tope.quantum.perc.compression.operator_schmidt import spin_tree_from_complex
from tope.quantum.perc.qmmm import native_qmmm_resolution
from tope.quantum.perc.hierarchical_response import topology_response

def test_native_fragment_dispatch():
    R=torch.tensor([[0.,0.,0.],[0.,0.,.74],[0.,0.,4.],[0.,0.,4.74]],dtype=torch.double)
    z=[1]*4;solver=PERCSolver()
    exact=solver.solve(z,R,method="rhf",forces=False)
    result=solver.solve(z,R,method="rhf",forces=False,groups=[[0,1],[2,3]],max_order=2,cutoff=8.,
                        energy_tol=1e-8,max_subsets=3)
    assert result.diagnostics["converged"]
    assert torch.allclose(result.energy,exact.energy,atol=1e-8,rtol=0.)
    assert result.diagnostics["subset_solves"]<=3
    with pytest.raises(RuntimeError):
        solver.solve(z,R,method="rhf",forces=False,groups=[[0,1],[2,3]],max_order=1,energy_tol=0.)

def test_device_edges_and_orbital_tree():
    R=torch.tensor([[0.,0.,0.],[0.,0.,1.],[0.,0.,2.],[0.,0.,3.]],dtype=torch.double)
    a=device_pairs(R,1.1,block=2)
    assert set(map(tuple,a.tolist()))=={(0,1),(1,2),(2,3)}
    with pytest.raises(ValueError):device_pairs(R,1.1,max_edges=1)
    c=AdaptiveComplex.build(4,[(0,2),(1,3)])
    t=spin_tree_from_complex(c,torch.zeros(4,4))
    assert {frozenset(s) for s in t}=={frozenset((0,2)),frozenset((1,3))}

def test_native_qmmm_full_force():
    solver=PERCSolver();z=[1,1,1]
    R=torch.tensor([[0.,0.,0.],[0.,0.,.74],[0.,0.,3.]],dtype=torch.double)
    chart=solver.qmmm_resolution(z,qm_sites=[0,1],mm_charges=[.2],qm_charge=0,
          mm_energy_forces=lambda r:(r.new_zeros(()),torch.zeros_like(r)),name="qmmm")
    e,f=chart.energy_forces(R);h=1e-4
    d=torch.zeros_like(R);d[2,2]=h
    fd=-(chart.energy_forces(R+d)[0]-chart.energy_forces(R-d)[0])/(2*h)
    assert torch.allclose(f[2,2],fd,atol=1e-5,rtol=1e-4)
    assert f.sum(0).norm()<1e-5

def test_existing_policy_and_response():
    solver=PERCSolver(reference="absolute eV, native RHF")
    z=[1,1];R=torch.tensor([[0.,0.,0.],[0.,0.,.74]],dtype=torch.double)
    a=solver_resolution(solver,z,name="full",method="rhf",order=2,rank=1)
    p=topology_policy([a],[],reference=a.energy_forces,energy_tol=1e-9,force_tol=1e-9)
    r=solver.solve(z,R,topology_options={"policy":p})
    assert r.diagnostics["audit"].accepted
    K=np.array([[4.,1.],[1.,3.]])
    b=np.array([1.,2.]);ans=solver.solve_response(K,b,affinity=np.array([[0.,1.],[1.,0.]]))
    assert np.allclose(ans.action,np.linalg.solve(K,b))
    fixed=solver.solve_response(K,b,adaptive_topology=False)
    assert np.allclose(ans.action,fixed.action)

def test_actual_native_schmidt_integration(tmp_path):
    from tope.quantum.perc.compression.direct_integrals import IntegralColumns
    from tope.quantum.perc.compression.weighted_complementary import GroupedWigner,build_weighted
    from tope.quantum.perc.compression.operator_schmidt import adaptive_schmidt_search
    from tope.quantum.perc.compression.benchmark_su2_dmrg import compact
    n=3
    h=torch.diag(torch.tensor([-1.,0.,1.],dtype=torch.double))
    g=torch.zeros((n,)*4,dtype=torch.double)
    source=IntegralColumns.dense(h,g,.1)
    kernel=GroupedWigner(build_weighted(tmp_path/"topology.so"),allow_fallback=True)
    R=torch.tensor([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]],dtype=torch.double)
    corr=torch.tensor([[0.,0.,1.],[0.,0.,0.],[1.,0.,0.]],dtype=torch.double)
    number=compact(n,[(1.,[(s,1),(s,0)]) for s in (0,1)])
    _,_,row,records,truth=PERCSolver().solve_active_space(source,R,target=(2,0,0),native_kernel=kernel,
        correlation=corr,max_topologies=2,caps=(2,),operator_budgets=(),state_budgets=(),
        sweeps=2,energy_tol=1e-7,observables={"occupation":number},tolerances={"occupation":1e-7},
        audit_reference={"energy":-1.9,"occupation":2.})
    assert row["feasible"] and row["topologies_evaluated"]==2 and row["independent_reference"]
    assert abs(row["energy"]+1.9)<1e-7
    assert len({x["selected_tree"] for x in records})==2

def test_default_topology_and_fixed_reference():
    from tope.quantum.perc import PERC,Coupling
    c=PERC([10,20,30],[Coupling((10,30),1.)]).adaptive_support()
    assert (0,2) in c.active and (0,1) not in c.active
    solver=PERCSolver()
    z=[1,1];R=torch.tensor([[0.,0.,0.],[0.,0.,.74]],dtype=torch.double)
    a=solver.solve(z,R,forces=False)
    b=solver.solve_fixed(z,R,forces=False)
    assert a.diagnostics["topology"]["mode"]=="full representation"
    assert b.diagnostics["topology"]["mode"]=="fixed"
    assert torch.equal(a.energy,b.energy)
    with pytest.raises(ValueError):solver.solve(z,R,forces=False,tolerances={"spin":1e-4})
