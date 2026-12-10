import math
import numpy as np
import pytest
import torch
from tope.quantum.perc.open_shell import uhf
from tope.quantum.perc.orbital_response import orbital_stability,state_specific_uhf,response_gradient
from tope.quantum.perc.spin_dmrg_scf import dmrg_scf,active_integrals
from tope.quantum.perc.multireference import spin_orbit_one_body,state_interaction,multireference_energy
from tope.quantum.perc.periodic_polarization import ewald_charge_energy,periodic_dipole_kernel,polarizable_periodic
D=torch.float64

def test_state_specific_stability():
    h=torch.diag(torch.tensor([-2.,-1.],dtype=D));g=torch.zeros((2,)*4,dtype=D);S=torch.eye(2,dtype=D)
    C=torch.stack((S.flip(1),S))
    excited,a=state_specific_uhf(h,g,S,C,(1,0))
    assert float(excited.energy)==-1.
    assert not orbital_stability(h,g,excited)["stable"]
    ground=uhf(h,g,S,1,spin=1)
    assert orbital_stability(h,g,ground)["stable"]
    assert a["root_overlap"][0]==1.

def test_response():
    x=torch.tensor([2.],dtype=D);R=torch.tensor([4.],dtype=D)
    g,z=response_gradient(lambda x,R:x.square().sum()+R.sum(),
                          lambda x,R:2*x-R,x,R)
    assert torch.allclose(g,torch.tensor([3.],dtype=D))
    assert torch.allclose(z,x)

def test_spin_dmrg():
    h=torch.diag(torch.tensor([-1.,.5],dtype=D));g=torch.zeros((2,)*4,dtype=D)
    s=dmrg_scf(h,g,torch.eye(2,dtype=D),ncore=0,nactive=2,occupations=[1,1,0,0],sweeps=3)
    assert s.converged and abs(s.energy+2)<1e-9 and abs(s.spin_squared)<1e-8
    t=dmrg_scf(h,g,torch.eye(2,dtype=D),ncore=0,nactive=2,occupations=[1,0,1,0],sweeps=3)
    assert t.converged and abs(t.energy+.5)<1e-9 and abs(t.spin_squared-2)<1e-8

def test_dmrg_orbital_optimization():
    h=torch.tensor([[-1.,.1],[.1,.5]],dtype=D);g=torch.zeros((2,)*4,dtype=D)
    s=dmrg_scf(h,g,torch.eye(2,dtype=D),ncore=0,nactive=1,occupations=[1,1],
               macro_iterations=40,orbital_tolerance=1e-5)
    assert s.converged
    assert abs(s.energy-2*float(torch.linalg.eigvalsh(h)[0]))<1e-8

def test_soc():
    p=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])/2
    so=spin_orbit_one_body(p)
    e,_=state_interaction(np.zeros(4),so)
    assert np.allclose(e,[-.75,.25,.25,.25])

def test_ewald_and_polarization():
    R=torch.tensor([[1.,2.,3.],[3.,2.,3.]],dtype=D)
    q=torch.tensor([1.,-1.],dtype=D);A=12*torch.eye(3,dtype=D)
    kw=dict(eta=.3,real_shell=2,reciprocal_shell=4)
    e=ewald_charge_energy(R,q,A,**kw)
    assert abs(float(e-ewald_charge_energy(R+torch.tensor([.3,.1,.2]),q,A,**kw)))<1e-8
    Dg,T=periodic_dipole_kernel(R,A,**kw)
    assert torch.allclose(Dg,-Dg.transpose(0,1))
    assert torch.allclose(T,T.transpose(0,1))
    field=torch.full_like(R,.01)
    a=polarizable_periodic(R,q,[.5,.5],A,lambda mu:(-(mu*field).sum(),field),**kw)
    assert a["residual"]<1e-8
    assert a["energy"]<float(e)

def test_external_nevpt2():
    pytest.importorskip("pyscf")
    r=multireference_energy([3,1],[[0,0,0],[0,0,3.]],active=(2,(1,1)),
                            basis="sto-3g",dynamic=True,scalar_x2c=True)
    assert np.isfinite(r["energy"]) and r["nevpt2"]<=1e-8
    assert abs(r["spin_squared"])<1e-5

def test_adaptive_force_and_joint_training():
    from tope.quantum.perc.metal_adaptive import MetalAdaptivePotential,train_adaptive
    from tope.quantum.perc.metal_joint import train_metal_joint
    torch.manual_seed(5)
    z=torch.tensor([26,1,1]);R=torch.tensor([[0.,0,0],[1.5,0,0],[0,1.5,0]])
    model=MetalAdaptivePotential((2,3),8)
    e,f,w,c,es=model.energy_forces(z,R,spin=2)
    assert torch.allclose(w.sum(),torch.tensor(1.))
    dr=torch.zeros_like(R);dr[1,0]=1e-3
    fd=-(model(z,R+dr,spin=2)[0]-model(z,R-dr,spin=2)[0])/.002
    assert abs(float(fd-f[1,0]))<2e-3
    rows=[dict(group=str(i),split=s,z=z.tolist(),positions=R.tolist(),charge=0,spin=2,
          energy=-1.,forces=torch.zeros_like(R).tolist(),reference="synthetic")
          for i,s in enumerate(("train","validation","test"))]
    _,m=train_adaptive(rows,orders=(2,3),width=8,epochs=1)
    assert math.isfinite(m["test"]["force_rmse"])
    for i,r in enumerate(rows):
        r.update(split=("train","calibration","test")[i],cells=[[0,1],[0,2],[1,2]],
                 descriptors=[[2,3,0,32],[3,6,1,64]],energies=[-.8,-1.],
                 forces=[torch.zeros_like(R).tolist()]*2,costs=[1.,3.])
    _,report=train_metal_joint(rows,et=.01,ft=.01,epochs=1,width=8)
    assert report["force_reference"] and report["test"][0]["pass_tolerance"]
