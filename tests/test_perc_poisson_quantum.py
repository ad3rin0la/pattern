"""Field-only wavefunction and physical asymptote regression."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from poisson_quantum_reference import dense_reference
from tope.quantum.perc.poisson_quantum import (
    PoissonSources,molecular_poisson_fields,solve_poisson_quantum,GaussianShell)


def compare(z,R,charge=0,spin=0,**options):
    molecule=molecular_poisson_fields(z,R,charge=charge,tolerance=1.e-9)
    result=solve_poisson_quantum(molecule,spin=spin,tolerance=1.e-7,
                                initial_rank=16 if len(z)>=4 else 4,max_rank=16,sweeps=5,
                                operator_options=dict(max_rank=64,tolerance=1.e-11),**options)
    oracle=dense_reference(molecule,spin)
    assert result.certificate.eigenpair_converged
    assert abs(result.certificate.energy-oracle["energy"])<1.e-7
    psi=np.array([result.amplitude([(b>>(2*i))&3 for i in range(len(molecule.h))])
                  for b in oracle["bits"]])
    fidelity=min(1.,float(abs(np.vdot(oracle["state"],psi))**2/(np.vdot(psi,psi).real*np.vdot(oracle["state"],oracle["state"]).real)))
    assert fidelity>1-1.e-7
    err=np.max(np.abs(result.spin_rdm()-oracle["rdm"]))
    assert err<1.e-6
    return result,dict(reference_energy=oracle["energy"],energy=result.certificate.energy,
                       error=abs(result.certificate.energy-oracle["energy"]),
                       fidelity=float(fidelity),rdm_max=float(err),gap=oracle["gap"],
                       field_rank=molecule.pivot_count,state_rank=result.certificate.state_rank,
                       operator_rank=result.certificate.operator_rank,
                       residual=result.certificate.residual,
                       field_error_bound=molecule.integral_error_bound)


def test_h2_ground_wavefunction_and_stretched():
    for r in (1.4,6.):
        result,_=compare([1,1],[[0,0,0],[0,0,r]])
        assert abs(result.spatial_rdm().trace()-2)<1.e-8
        assert (result.density([[0,0,.3],[0,0,2]])>=0).all()


def test_heteronuclear_wavefunction():
    compare([2,1],[[0,0,0],[0,0,1.5]],charge=1,spin=0)


def test_cation_tail_and_gaussian_fields():
    result,_=compare([1,1],[[0,0,-1],[0,0,1]],charge=1,spin=1)
    radii=np.array([30.,60.,120.])
    V=result.potential(np.column_stack((radii,radii*0,radii*0)))
    assert abs(radii[-1]*V[-1]-1)<2.e-4
    assert abs(radii[-1]*V[-1]-1)<abs(radii[0]*V[0]-1)
    a=PoissonSources(np.array([[0.,0.,0.]]),np.array([1.]),np.array([2.]))
    b=PoissonSources(np.array([[0.,0.,100.]]),np.array([.2]),np.array([-3.]))
    assert abs(a.interaction(b)*100+6)<1.e-12
    assert abs(a.potential([[0,0,0]])[0]-4/np.sqrt(np.pi))<1.e-12


def test_antisymmetric_coordinate_readout():
    # Two same-spin electrons in two spatial orbitals: unique determinant.
    m=molecular_poisson_fields([1,1],[[0,0,0],[0,0,3.]])
    r=solve_poisson_quantum(m,spin=2,tolerance=1.e-7,initial_rank=2,max_rank=4)
    points=[[0,0,.1],[0,0,2.9]]
    v=r.coordinate_wavefunction(points,[])
    assert abs(v)>1.e-4
    assert abs(v+r.coordinate_wavefunction(points[::-1],[]))<1.e-12
    assert abs(r.coordinate_wavefunction([points[0],points[0]],[]))<1.e-12


def test_rank_budget_rejects_unresolved():
    try:
        molecular_poisson_fields([1,1],[[0,0,0],[0,0,1.4]],max_rank=1,tolerance=1.e-10)
    except RuntimeError as e:
        assert 'rank budget' in str(e)
    else:
        raise AssertionError('expected unresolved Poisson rank budget')


def test_h4_nonlocal_correlated_wavefunction():
    compare([1]*4,[[0,0,i*1.8] for i in range(4)])


def test_operator_budget_rejects_unresolved():
    m=molecular_poisson_fields([1]*4,[[0,0,i*1.8] for i in range(4)])
    try:
        solve_poisson_quantum(m,operator_options={"max_rank":8},tolerance=1.e-7)
    except RuntimeError as e:
        assert "operator rank budget" in str(e)
    else:
        raise AssertionError("expected rejected operator budget")

def test_neutral_dipole_asymptote():
    # Signed Gaussian charge pair with dipole along z.
    src=PoissonSources(np.array([[0.,0.,.5],[0.,0.,-.5]]),np.ones(2),np.array([1.,-1.]))
    distance=np.array([20.,100.,200.])
    v=src.potential(np.column_stack((distance*0,distance*0,distance)))
    np.testing.assert_allclose(distance[-1]**2*v[-1],src.dipole[2],atol=1.e-5,rtol=0)
    assert abs(distance[-1]**2*v[-1]-1)<abs(distance[0]**2*v[0]-1)


def test_geometry_dispatch():
    # Full front-end CI test; the independent native harness skips this function.
    import pytest
    torch=pytest.importorskip("torch")
    from tope.quantum.perc import PERCSolver
    solver=PERCSolver()
    z=[1,1]
    R=torch.tensor([[0.,0.,0.],[0.,0.,1.4/1.8897261254578281]],dtype=torch.float64)
    with pytest.raises(ValueError,match="forces"):
        solver.solve(z,R,method="poisson_quantum")
    value=solver.solve(z,R,method="poisson_quantum",forces=False)
    assert value.backend=="poisson_mps"
    assert abs(float(value.energy)/27.211386245988+1.137275943617064)<1.e-7


def test_discarded_poisson_channel_operator_bound():
    from tope.quantum.perc.ab_initio.joint import hamiltonian
    m=molecular_poisson_fields([1,1],[[0,0,0],[0,0,6.]],tolerance=1.e-3)
    assert m.pivot_count==2 and m.integral_error_bound>0
    ref=dense_reference(m,spin=0)
    # Dense construction is exclusively a small-system independent audit.
    g=np.einsum("Qpq,Qrs->pqrs",m.factors,m.factors).transpose(0,2,1,3)
    direct=np.einsum("ijkl,ac,bd->iajbkcld",g,np.eye(2),np.eye(2)).reshape((4,)*4)
    H,_=hamiltonian(np.kron(m.h,np.eye(2)),direct-direct.swapaxes(2,3),m.electrons)
    actual=np.linalg.norm((H-ref["hamiltonian"]).toarray(),2)
    assert actual>0 and actual<=m.integral_error_bound+1.e-10


def hydrogen_basis_results():
    """Independent continuum check against E=-1/2 and exp(-r)/sqrt(pi)."""
    from numpy.polynomial.legendre import leggauss
    rows=[]
    x,w=leggauss(160); radius=(x+1)*20; weights=w*20
    points=np.column_stack((radius,0*radius,0*radius))
    for exps in ((.2,1.5),(.08,.2,.5,1.5,4.,12.),(.03,.08,.2,.5,1.5,4.,12.,36.,108.)):
        shells=[GaussianShell(0,(a,),(1.,)) for a in exps]
        m=molecular_poisson_fields([1],[[0,0,0]],shells=shells)
        r=solve_poisson_quantum(m,spin=1,tolerance=2.e-8,initial_rank=2,max_rank=4,sweeps=5)
        assert r.certificate.eigenpair_converged
        amp=np.array([r.amplitude([int(i==j) for i in range(len(exps))]) for j in range(len(exps))])
        psi=m.orbital_values(points) @ amp
        ov=np.sum(weights*4*np.pi*radius**2*np.exp(-radius)/np.sqrt(np.pi)*psi)
        assert m.pivot_count==0
        rows.append(dict(orbitals=len(exps),energy=r.certificate.energy,
                         continuum_energy_error=r.certificate.energy+.5,
                         exact_1s_fidelity=float(abs(ov)**2),residual=r.certificate.residual,
                         state_rank=r.certificate.state_rank))
    return rows


def test_hydrogen_continuum_basis_convergence():
    rows=hydrogen_basis_results()
    errors=[r["continuum_energy_error"] for r in rows]
    assert 0<errors[-1]<errors[1]<errors[0]
    assert errors[-1]<5.e-5 and rows[-1]["exact_1s_fidelity"]>.9999
