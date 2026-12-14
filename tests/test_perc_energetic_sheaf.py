"""Joint energetic sheaf construction, training, fixed point and rejection."""
import numpy as np
import pytest
import torch
from tope.quantum.perc import (AdaptiveComplex,Representation,EnergeticSheafModel,
    EnergeticSheafRepresentation,energetic_sheaf_quadratic,fit_energetic_sheaf,
    energetic_sheaf_errors,PERCSolver)

def setup(rank=2):
    c=AdaptiveComplex.build(3,[(0,1),(0,2),(1,2),(0,1,2)])
    r=Representation(c,3,rank,0,"float64","rhf")
    dims={s:2 for s in c.closure};features={s:[len(s)/3.,.2] for s in dims}
    sources={s:np.array([.1,-.2]) if len(s)==1 else np.zeros(2) for s in dims}
    return r,dims,features,sources

def test_sparse_dense_and_sheaf():
    torch.manual_seed(4)
    r,d,f,b=setup();model=EnergeticSheafModel(2,2)
    T,G,W=model(r,f,d,latent_rank=2)
    a=energetic_sheaf_quadratic(r,d,T,G,W,b)
    rep=EnergeticSheafRepresentation.predict(model,r,f,d,latent_rank=2)
    out=rep.solve(b)
    assert rep.sheaf().max_defect<1e-12
    np.testing.assert_allclose(a["stiffness"].detach().numpy(),out["stiffness"].toarray(),atol=1e-12)
    for c,x in out["stalks"].items():np.testing.assert_allclose(x,a["stalks"][c].detach(),atol=1e-9)
    assert out["energy"]==pytest.approx(float(a["energy"].detach()),abs=1e-9)
    h=rep.hodge(1);x=np.arange(h.n,dtype=float);parts=h.decompose(x)
    np.testing.assert_allclose(sum(parts.values()),x,atol=1e-8)
    with pytest.raises(ValueError):rep.metrics[(0,)][0,0]=0

def test_training_and_independent_rejection():
    torch.manual_seed(7);r,d,f,b=setup();model=EnergeticSheafModel(2,2,metric_floor=.2)
    teacher=EnergeticSheafModel(2,2,metric_floor=.2)
    # Known constant sheaf used only as a deterministic training control.
    with torch.no_grad():
        for p in teacher.parameters():p.zero_()
    target=EnergeticSheafRepresentation.predict(teacher,r,f,d,latent_rank=2)
    truth=target.solve(b)
    record=dict(group="train",resolution=r,stalk_dims=d,features=f,latent_rank=2,sources=b,
        maps=target.restrictions,metrics=target.metrics,weights=target.weights,stalks=truth["stalks"],energy=truth["energy"])
    fit=fit_energetic_sheaf(model,[record],steps=60,lr=.02)
    assert fit["loss"][-1]<fit["loss"][0]
    cand=lambda current,state:[(r,d,2)]
    desc=lambda res,dims,state:f
    source=lambda rep:b
    failed=PERCSolver().solve_energetic_sheaf(r,cand,model,desc,source,lambda rep,s:{"energy":1.},{"energy":0.},max_iterations=3)
    assert not failed.converged
    with pytest.raises(ValueError):PERCSolver().solve_energetic_sheaf(r,cand,model,desc,source,lambda rep,s:{},{"chain_defect":1e-9})

def test_joint_fixed_point_rank_and_support():
    r,d,f,b=setup();model=EnergeticSheafModel(2,2,metric_floor=.2)
    with torch.no_grad():
        for p in model.parameters():p.zero_()
    small=Representation(AdaptiveComplex.build(3,[(0,1),(0,2),(1,2)]),2,1,0,"float64","rhf")
    dsmall={s:1 for s in small.complex.closure}
    # Independent reference: compare the rank-two full chart against a
    # direct NumPy solve, with a requested topology and stalk dimension.
    target=EnergeticSheafRepresentation.predict(model,r,f,d,latent_rank=2)
    K,off=target.stiffness()
    x=np.linalg.solve(K.toarray(),np.concatenate([b[c] for c in off]))
    def audit(rep,state):
        if rep.resolution!=r or dict(rep.stalk_dims)!=d:return {"stalks":1.,"topology":1.}
        return {"stalks":np.linalg.norm(np.concatenate([state["stalks"][c] for c in off])-x),"topology":0.}
    def describe(res,dims,state):
        # Real state feedback into the shared descriptor, with a fixed
        # coordinate convention. Constant network isolates the loop audit.
        return {c:[len(c)/3.,float(np.linalg.norm(state.get(c,np.zeros(dims[c]))))] for c in dims}
    result=PERCSolver().solve_energetic_sheaf(small,lambda current,state:[(small,dsmall,1),(r,d,2)],model,describe,
        lambda rep:{c:b[c][:dim] for c,dim in rep.stalk_dims.items()},audit,{"stalks":1e-8,"topology":0.,"chain_defect":1e-10},max_iterations=8)
    assert result.converged and result.representation.resolution==r
    assert result.history[0]["candidates"][0]["accepted"] is False


def test_native_electronic_feedback():
    torch.manual_seed(8)
    solver=PERCSolver();z=[1,1,1,1];R=torch.tensor([[0.,0.,0.],[0.,0.,.74],[0.,0.,5.],[0.,0.,5.74]],dtype=torch.double)
    small=Representation(AdaptiveComplex.build(2),1,1,0,"float64","rhf")
    full=Representation(AdaptiveComplex.build(2,[(0,1)]),2,1,0,"float64","rhf")
    model=EnergeticSheafModel(2,1)
    with torch.no_grad():
        for p in model.parameters():p.zero_()
    d=lambda r:{c:1 for c in r.complex.closure}
    ref=solver.solve_fixed(z,R,forces=False).energy
    def describe(res,dims,ctx,physical):
        assert all("density" in physical["electronic"][c] for c in dims)
        return {c:[float(physical["increments"][c][0])/100.,float(np.linalg.norm(ctx.get(c,[0.]))) ] for c in dims}
    def audit(rep,state):
        return {"electronic_energy":abs(float(state["physical"]["energy"]-ref)),"support":float((0,1) not in rep.complex.active)}
    result=solver.solve_native_energetic_sheaf(z,R,small,lambda current,ctx:[(small,d(small),1),(full,d(full),1)],
       model,describe,lambda rep:{c:np.array([.1]) if len(c)==1 else np.zeros(1) for c in rep.complex.closure},audit,
       {"electronic_energy":1e-8,"support":0.},groups=[[0,1],[2,3]],max_iterations=8)
    assert result.converged and result.representation.resolution==full
    assert result.state["physical"]["method"]=="rhf"
