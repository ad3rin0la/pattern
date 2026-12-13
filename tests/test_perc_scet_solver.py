"""Integration regressions use the real unified solver and fixed charts."""
import numpy as np
import pytest
import torch
from tope.quantum.perc import PERCSolver,AdaptiveComplex
from tope.quantum.perc.scet_solver import device_pairs,FragmentChart,fragment_resolution,scet_policy,solver_resolution
from tope.quantum.perc.scet_dmrg import spin_tree_from_complex
from tope.quantum.perc.scet_qmmm import native_qmmm_resolution
from tope.quantum.perc.scet_response import scet_response

def test_native_fragment_dispatch():
    R=torch.tensor([[0.,0.,0.],[0.,0.,.74],[0.,0.,4.],[0.,0.,4.74]],dtype=torch.double)
    z=[1]*4;solver=PERCSolver()
    exact=solver.solve(z,R,method="rhf",forces=False)
    result=solver.solve(z,R,method="scet_fragment",forces=False,groups=[[0,1],[2,3]],max_order=2,cutoff=8.,
                        energy_tol=1e-8,max_subsets=3)
    assert result.diagnostics["converged"]
    assert torch.allclose(result.energy,exact.energy,atol=1e-8,rtol=0.)
    assert result.diagnostics["subset_solves"]<=3
    with pytest.raises(RuntimeError):
        solver.solve(z,R,method="scet_fragment",forces=False,groups=[[0,1],[2,3]],max_order=1,energy_tol=0.)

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
    chart=native_qmmm_resolution(solver,z,qm_sites=[0,1],mm_charges=[.2],qm_charge=0,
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
    p=scet_policy([a],[],reference=a.energy_forces,energy_tol=1e-9,force_tol=1e-9)
    r=solver.solve(z,R,method="scet_policy",policy=p)
    assert r.diagnostics["audit"].accepted
    K=np.array([[4.,1.],[1.,3.]])
    b=np.array([1.,2.]);ans=scet_response(K,np.array([[0.,1.],[1.,0.]]),b)
    assert np.allclose(ans.action,np.linalg.solve(K,b))
