import itertools
import math
import torch
import numpy as np
from tope.quantum.perc.reciprocal_manybody import distinct_mode_product,ReciprocalManyBody
from tope.quantum.perc.response_rank import audit_jet_ranks
from tope.quantum.perc.counterpoise_reference import counterpoise_expansion

def test_reciprocal_distinct_and_force():
    torch.manual_seed(3)
    v=torch.randn(5,4,dtype=torch.complex128)
    ref=sum(torch.stack([v[i,j] for j,i in enumerate(p)]).prod() for p in itertools.permutations(range(5),4))/math.factorial(4)
    torch.testing.assert_close(distinct_mode_product(v),ref)
    R=torch.randn(5,3,dtype=torch.double,requires_grad=True)
    A=torch.tensor([[7.,0,0],[1.,8.,0],[.4,.8,9.]],dtype=R.dtype)
    m=ReciprocalManyBody([[[1,0,0],[0,1,0],[-1,-1,0]]],torch.tensor([.4],dtype=R.dtype))
    e=m(R,A);f=-torch.autograd.grad(e,R)[0]
    x=R.detach().clone();x[2]+=A[1];x+=.7
    torch.testing.assert_close(m(x,A),e,atol=1e-12,rtol=1e-10)
    d=torch.zeros_like(R);d[1,0]=1e-5
    torch.testing.assert_close(f[1,0],-(m(R+d,A)-m(R-d,A))/2e-5,atol=1e-9,rtol=1e-7)

def test_response_rank_refinement():
    j={s:dict(energy=.1,forces=np.array([.2,.4]),response=np.array([.3,-.2])) for s in itertools.combinations(range(4),3)}
    v=audit_jet_ranks(4,3,j,ranks=(1,2,4,8,16),energy_tol=1e-9,force_tol=1e-9,response_tol=1e-9)
    assert v["required_rank"] is not None
    assert v["history"][-1]["accepted"]

def test_counterpoise_ghost_basis():
    z=[1,1,1,1];R=[[0,0,0],[0,0,.74],[0,0,3.],[0,0,3.74]]
    a=counterpoise_expansion(z,R,[[0,1],[2,3]],method="rhf",basis="sto-3g")
    assert np.isfinite(a[(0,1)])
    assert abs(a[(0,1)])<1.


def test_shared_rank_and_reciprocal_fit():
    from tope.quantum.perc.response_rank import shared_jet_rank
    from tope.quantum.perc.reciprocal_manybody import fit_reciprocal_modes
    j={s:dict(energy=.1*(1+s[0]),forces=np.array([.2,.4]),response=np.array([.3,-.2])) for s in itertools.combinations(range(4),3)}
    result=shared_jet_rank(4,3,j,ranks=(1,2,4,8,16),energy_tol=1e-9,force_tol=1e-9,response_tol=1e-9)
    assert result["required_rank"] is not None
    modes=[[[1,0,0],[0,1,0],[-1,-1,0]],[[0,0,1],[1,0,0],[-1,0,-1]]]
    ref=ReciprocalManyBody(modes,torch.tensor([.4,-.3],dtype=torch.double))
    torch.manual_seed(6);rows=[]
    for _ in range(5):
        R=torch.randn(5,3,dtype=torch.double,requires_grad=True);cell=[6.,7.,8.]
        e=ref(R,cell);f=-torch.autograd.grad(e,R)[0]
        rows.append(dict(R=R.detach(),cell=cell,energy=float(e.detach()),forces=f.detach()))
    m,h=fit_reciprocal_modes(modes,rows[:3],rows[3:],rank_caps=(1,2),energy_tol=1e-7,force_tol=1e-7)
    assert h[-1]["accepted"] and h[-1]["rank"]==2
