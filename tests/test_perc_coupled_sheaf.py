"""Reciprocal energy and independent singlet reference checks."""
import numpy as np
import pytest
import torch
from scipy.optimize import minimize
from tope.quantum.perc import (AdaptiveComplex,Representation,EnergeticSheafRepresentation,
    EnergeticSheafModel,PERCSolver,coupled_active_space)
from tope.quantum.perc.compression.direct_integrals import IntegralColumns

def problem():
    h=torch.tensor([[-.12,-.7],[-.7,.12]],dtype=torch.double)
    g=torch.zeros((2,)*4,dtype=torch.double);g[0,0,0,0]=g[1,1,1,1]=1.4
    source=IntegralColumns.dense(h,g,constant=.3)
    c=AdaptiveComplex.build(2,[(0,1)])
    res=Representation(c,2,2,0,"float64","dmrg")
    cells=sorted(c.closure,key=lambda c:(len(c),c));dims={s:1 for s in cells}
    rep=EnergeticSheafRepresentation(res,dims,{((0,),(0,1)):np.ones((1,1)),((1,),(0,1)):np.ones((1,1))},
       {s:np.array([[v]]) for s,v in zip(cells,(1.2,.9,.7))},{s:.4 for s in cells},1)
    W={(0,):np.array([[[.2,0],[0,-.2]]]),(1,):np.array([[[-.12,0],[0,.12]]]),(0,1):np.array([[[0,.08],[.08,0]]])}
    b={s:np.array([v]) for s,v in zip(cells,(.1,-.05,.03))}
    return source,rep,W,b

def direct_reference(rep,b):
    # Explicit Hubbard singlet basis: two doubly occupied configurations
    # and the singly occupied singlet. Independent analytic construction.
    K=np.array([[1.6,0,-.4],[0,1.3,-.4],[-.4,-.4,1.5]])
    B=np.concatenate([b[c] for c in ((0,),(1,),(0,1))])
    def objective(x):
        d=-.12+.2*x[0]-.12*x[1];t=-.7+.08*x[2]
        H=np.array([[1.4+2*d,np.sqrt(2)*t,0],[np.sqrt(2)*t,0,np.sqrt(2)*t],[0,np.sqrt(2)*t,1.4-2*d]])
        e,u=np.linalg.eigh(H);v=u[:,0];a=v[0]**2-v[2]**2
        grad=np.array([.4*a,-.24*a,.16*np.sqrt(2)*v[1]*(v[0]+v[2])])
        return e[0]+.3+.5*x@K@x-B@x, K@x-B+grad
    out=minimize(objective,np.zeros(3),jac=True,method="BFGS",options={"gtol":1e-11})
    assert np.linalg.norm(out.jac)<1e-8
    return out.fun,out.x

@pytest.mark.parametrize("backend",["fci","su2"])
def test_reciprocal_stationarity(backend):
    s,r,W,b=problem();out=PERCSolver().solve_coupled_energetic_sheaf(s,r,W,b,target=(2,0,0),backend=backend)
    ref,x=direct_reference(r,b)
    assert out.converged,out.reason
    assert out.electronic_residual<1e-8 and out.stalk_residual<1e-9
    assert out.energy==pytest.approx(ref,abs=1e-8)
    np.testing.assert_allclose(np.concatenate([out.stalks[c] for c in ((0,),(1,),(0,1))]),x,atol=1e-7)
    assert out.energy==pytest.approx(out.electronic_energy+out.sheaf_energy+out.coupling_energy,abs=1e-12)
    assert abs(out.coupling_energy)>1e-5
    assert out.stability_minimum>0
    assert max(np.diff([v["energy"] for v in out.history]))<1e-9

def test_zero_coupling_and_source_derivative():
    from tope.quantum.perc.compression.metal_benchmark import reference
    from tope.quantum.perc.compression.benchmark_carbonic_anhydrase import fci_row
    s,r,W,b=problem();a=coupled_active_space(s,r,{},b,target=(2,0,0))
    assert a.energy==pytest.approx(reference(fci_row(s,(2,0,0)))[2]+r.solve(b)["energy"],abs=1e-10)
    x=coupled_active_space(s,r,W,b,target=(2,0,0))
    h=1e-4
    plus={**b,(0,):b[(0,)]+h};minus={**b,(0,):b[(0,)]-h}
    fd=(coupled_active_space(s,r,W,plus,target=(2,0,0)).energy-coupled_active_space(s,r,W,minus,target=(2,0,0)).energy)/(2*h)
    assert fd==pytest.approx(-x.stalks[(0,)][0],abs=1e-7)
    with pytest.raises(ValueError):coupled_active_space(s,r,{(0,):np.array([[[0.,1.],[0.,0.]]])},b,target=(2,0,0))
    assert not coupled_active_space(s,r,W,b,target=(2,0,0),max_iterations=1).converged

def test_adaptive_reciprocal_outer():
    s,r,W,b=problem();model=EnergeticSheafModel(1,1,metric_floor=1.)
    with torch.no_grad():
        for p in model.parameters():p.zero_()
    full=r.resolution;small=Representation(AdaptiveComplex.build(2),1,1,0,"float64","dmrg")
    dims=lambda v:{c:1 for c in v.complex.closure}
    desc=lambda res,d,ctx:{c:[float(np.linalg.norm(ctx.get(c,[0.])))] for c in d}
    # Exact independent full-chart result for the same frozen network output.
    target=EnergeticSheafRepresentation.predict(model,full,desc(full,dims(full),{}),dims(full),latent_rank=1)
    truth=coupled_active_space(s,target,W,b,target=(2,0,0))
    out=PERCSolver().solve_adaptive_coupled_energetic_sheaf(s,small,lambda cur,ctx:[(small,dims(small),1),(full,dims(full),1)],
        model,desc,lambda rep:{c:W[c] for c in rep.complex.active},lambda rep:{c:b[c] for c in rep.complex.closure},
        lambda rep,state:{"energy":abs(state["energy"]-truth.energy),"support":float((0,1) not in rep.complex.active)},
        {"energy":1e-8,"support":0.},target=(2,0,0),backend="fci",max_iterations=6)
    assert out.converged and out.representation.resolution==full
    assert out.state["coupled"].converged
