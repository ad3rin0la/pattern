import numpy as np
import pytest
import torch
from tope.quantum.perc.open_shell import uhf,molecular_uhf
from tope.quantum.perc.integrals import molecular_rhf,Shell,molecular_integrals
from tope.quantum.perc.metal_reference import nuclear_gradient,reference_energy
from tope.quantum.perc.metal_qmmm import LinkAtom,boundary_geometry,project_link_gradient,additive_forces

def test_native_h_and_closed_shell():
    h=molecular_uhf([1],[[0,0,0]],spin=1)
    assert abs(float(h.energy)+.46658185)<1e-7
    assert abs(float(h.spin_squared)-.75)<1e-10
    z=[1,1];R=[[0,0,0],[0,0,1.4]]
    a=molecular_uhf(z,R,spin=0);b=molecular_rhf(z,R)
    assert abs(float(a.energy-b.energy))<1e-8
    assert abs(float(a.spin_squared))<1e-9
    with pytest.raises(ValueError):molecular_uhf(z,R,spin=1)

def test_d_shell():
    ints=molecular_integrals([21],[[0,0,0]],charge=20,shells=[Shell(0,2,(2.,),(1.,))])
    assert ints.overlap.shape==(6,6)
    assert torch.allclose(ints.overlap.diag(),torch.ones(6,dtype=torch.float64))
    r=uhf(ints.core,ints.eri,ints.overlap,1,spin=1)
    assert abs(float(r.spin_squared)-.75)<1e-9
    assert abs(float(r.energy-r.orbital_energies[0,0]))<1e-8

def test_link_force():
    R=np.array([[0.,0.,0.],[2.,0.,0.],[4.,0.,0.]])
    link=LinkAtom(0,1,.5)
    zq,X,M,q=boundary_geometry([6,6,1],R,[0],[.3,-.2],[link],{1:{2:1.}})
    assert zq==[6,1] and np.allclose(X[1],[1,0,0])
    assert np.allclose(q,[0,.1])
    def quantum(zq,X,M,q):return ((X[1]-M[1])**2).sum()
    f,err=additive_forces([6,6,1],R,[0],[.3,-.2],quantum,lambda R:0.,
                         links=[link],redistribution={1:{2:1.}})
    g=project_link_gradient(np.array([[0,0,0],[-6,0,0]]),np.array([[0,0,0],[6,0,0]]),[0],[1,2],[link])
    assert np.allclose(f,-g,atol=1e-9)
    assert np.allclose(f.sum(0),0,atol=1e-9)

def test_general_gradient():
    R=np.array([[1.,2.,3.]])
    g,err=nuclear_gradient(lambda x:(x**4).sum(),R)
    assert np.allclose(g,4*R**3,atol=1e-8)

def test_external_correlated_gradient():
    pytest.importorskip("pyscf")
    z=[1,1];R=np.array([[0,0,0],[0,0,1.4]])
    kw=dict(basis="sto-3g",method="uccsd",spin=0)
    a=reference_energy(z,R,gradient=True,**kw)
    g,_=nuclear_gradient(lambda x:reference_energy(z,x,**kw).energy,R,refine=False)
    assert np.allclose(a.gradient,g,atol=1e-5)

def test_independent_solver():
    pytest.importorskip("pyscf")
    from pyscf import gto,scf
    mol=gto.M(atom="Ti 0 0 0",basis="sto-3g",spin=2,cart=True,verbose=0)
    mf=scf.UHF(mol);mf.conv_tol=1e-11;mf.kernel()
    assert mf.converged
    t=lambda a:torch.tensor(a,dtype=torch.float64)
    r=uhf(t(mf.get_hcore()),t(mol.intor("int2e")),t(mf.get_ovlp()),mol.nelectron,
          spin=mol.spin,constant=mol.energy_nuc(),initial_density=t(mf.make_rdm1()),occupation="maximum_overlap",tolerance=1e-7)
    assert abs(float(r.energy)-mf.e_tot)<1e-7

def test_training(tmp_path):
    import json
    from tope.quantum.perc.metal_training import load_records,train_grouped
    path=tmp_path/"sample.jsonl"
    rows=[dict(id=str(i),group=str(i),split=s,z=[1,1],positions=[[0,0,0],[0,0,1.+.1*i]],
               energy=.1*i,forces=[[0,0,.1],[0,0,-.1]],charge=0,spin=0,reference="synthetic")
          for i,s in enumerate(("train","validation","test"))]
    path.write_text("\n".join(map(json.dumps,rows)))
    model,report=train_grouped(load_records(path),epochs=1,order=2,width=8)
    assert np.isfinite(report["test"]["force_rmse_eV_per_angstrom"])
    rows[2]["group"]=rows[0]["group"];path.write_text("\n".join(map(json.dumps,rows)))
    with pytest.raises(ValueError):load_records(path)

def test_native_uhf_analytic_gradient():
    from tope.quantum.perc import uhf_analytic_forces
    z=[1,1];R=np.array([[0.,0.,0.],[0.,0.,1.4]])
    opts=dict(spin=1,charge=1,mm_positions=[[3.,0.,0.]],mm_charges=[.1])
    _,f,m=uhf_analytic_forces(z,R,**opts)
    g,_=nuclear_gradient(lambda x:molecular_uhf(z,x,**opts).energy,R,refine=False)
    assert np.allclose(f,-g,atol=2e-6)
    assert np.allclose(f.sum(0)+m.sum(0),0,atol=1e-8)

def test_independent_cartesian_d_integrals():
    pytest.importorskip("pyscf")
    from pyscf import gto
    mol=gto.M(atom="Sc 0 0 0",basis={"Sc":[[2,[2.,1.]]]},
              spin=1,charge=20,cart=True,verbose=0)
    ints=molecular_integrals([21],[[0,0,0]],charge=20,
                             shells=[Shell(0,2,(2.,),(1.,))])
    S=mol.intor("int1e_ovlp")
    scale=1/np.sqrt(S.diagonal())
    D=scale[:,None]*scale[None,:]
    assert np.allclose(ints.overlap,S*D,atol=1e-10)
    assert np.allclose(ints.kinetic,mol.intor("int1e_kin")*D,atol=1e-9)
    assert np.allclose(ints.attraction,mol.intor("int1e_nuc")*D,atol=1e-9)
    assert np.allclose(ints.eri,mol.intor("int2e")*D[:,:,None,None]*D[None,None,:,:],atol=1e-9)

def test_maximum_overlap_occupation():
    h=torch.diag(torch.tensor([-2.,-1.],dtype=torch.float64))
    p=torch.zeros((2,2,2),dtype=h.dtype);p[0,1,1]=1.
    r=uhf(h,torch.zeros((2,2,2,2),dtype=h.dtype),torch.eye(2,dtype=h.dtype),
          1,spin=1,initial_density=p,occupation="maximum_overlap")
    assert float(r.energy)==-1.
    assert torch.allclose(r.density,p)
