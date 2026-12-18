import torch
import time
from tope.quantum.perc.correlated import molecular_terms, sector_dmrg


def test_multisite_restart():
    n = 4
    h = torch.diag(torch.tensor([-1.,-.7,-1.],dtype=torch.double),1)
    h = h + h.T
    g = torch.zeros([n]*4,dtype=torch.double)
    for i in range(n):
        g[i,i,i,i] = 2.
    cache = {}
    occ = [1,0,0,1]*2
    def solve(state):
        t = time.perf_counter()
        e, _, hist = sector_dmrg(molecular_terms(h,g),occ,restart=state)
        assert abs(hist[-1]-hist[-2]) < 1e-9
        print(float(e), len(hist), time.perf_counter()-t)
        return e
    solve(cache)
    assert len(cache["sites"]) == n
    h[0,0] += .01
    warm = solve(cache)
    cold = solve({})
    torch.testing.assert_close(warm,cold,atol=1e-9,rtol=0)


def test_water_force_and_exchange():
    from tope.quantum.perc.water import water_model
    model = water_model()
    z = torch.tensor([8,1,1])
    x = torch.tensor([[0.,0,0],[.99,0,0],[-.19,.97,0]],dtype=torch.double)
    e,f = model.evaluate(z,x)
    assert abs(float(e)+2039.95844085)<.001
    dx = torch.zeros_like(x)
    dx[1,0] = 1e-5
    fd = (model.evaluate(z,x-dx)[0]-model.evaluate(z,x+dx)[0])/2e-5
    torch.testing.assert_close(f[1,0],fd,atol=1e-6,rtol=0)
    p = [2,0,1]
    torch.testing.assert_close(model.evaluate(z[p],x[p]),(e,f[p]))
    assert model.reference.cold == 0


def test_active_hydrogen():
    from tope.quantum.perc.active_mlip import ActiveDMRG
    ref = ActiveDMRG()
    z = torch.tensor([1,1])
    x = torch.tensor([[0.,0,0],[.74,0,0]],dtype=torch.double)
    assert abs(ref.energy(z,x)+30.9471)<.001
    x[1,0] += .001
    assert abs(ref.energy(z,x)-ActiveDMRG().energy(z,x))<1e-8
    assert ref.warm == 1
