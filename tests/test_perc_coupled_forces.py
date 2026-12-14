"""Fixed-chart exact integral / orbital / nonlinear environment force audit."""
import torch
import pytest
from tope.quantum.perc import coupled_molecular_forces
D=torch.double
def environment(r,X,mol):
    d=torch.linalg.vector_norm(r[1]-r[0])
    # Analytic model environment, all coefficients depend on geometry.
    return dict(K=(1.4+.05*d).reshape(1,1),b=(.2+.01*d).reshape(1),
        W=(.08*d*torch.diag(r.new_tensor([1.,-1.])))[None],
        quartic=(.6+.02*d).reshape(1),beta=(.2+.01*d).reshape(1),
        delta_h=.01*d*torch.tensor([[0.,1.],[1.,0.]],dtype=D),
        extra_energy=.005*d.square())
def test_conservative_force_finite_difference():
    R=torch.tensor([[0.,0.,0.],[0.,0.,1.6]],dtype=D)
    opts=dict(cap=2,tol=1e-8,stability_tol=1e-9)
    a=coupled_molecular_forces([1,1],R,environment,solver_options=opts)
    assert a["energy_parity"]<1e-8
    assert a["result"].electronic_residual<1e-8 and a["result"].stalk_residual<1e-8
    assert torch.linalg.vector_norm(a["forces"].sum(0))<1e-8
    eps=1e-4;dr=torch.zeros_like(R);dr[1,2]=eps
    b=coupled_molecular_forces([1,1],R+dr,environment,solver_options=opts)
    c=coupled_molecular_forces([1,1],R-dr,environment,solver_options=opts)
    fd=-(b["energy"]-c["energy"])/(2*eps)
    assert float(a["forces"][1,2])==pytest.approx(float(fd),abs=2e-6)
