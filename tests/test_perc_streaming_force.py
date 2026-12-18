import pytest
import torch
from tope.quantum.perc.correlated import reduced_density_matrices
from tope.quantum.perc.streaming_force import stationary_force
from tope.quantum.perc.train_hhe import SYSTEMS, geometry, load_hhe
from tope.quantum.perc.memory_dmrg import MemoryDMRG


def test_zero_coefficients_still_have_derivatives():
    # All coefficients vanish at this point but their derivatives need not.
    gen = torch.Generator().manual_seed(131)
    def draw(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.double)
    state = [draw(a,2,b) for a,b in [(1,2),(2,3),(3,2),(2,1)]]
    x = torch.zeros(3, dtype=torch.double, requires_grad=True)
    h = torch.einsum('ijk,k->ij', draw(2,2,3),x)
    v = torch.einsum('ijkla,a->ijkl', draw(2,2,2,2,3),x)
    nuclei = x.sum()+1
    one,two = reduced_density_matrices(state)
    d = torch.einsum('paqa->pq',one.reshape(2,2,2,2))
    g = torch.einsum('parbqasb->pqrs',two.reshape(*([2]*8)))
    dense = nuclei+(d*h).sum()+.5*(g*v).sum()
    expected = -torch.autograd.grad(dense,x,retain_graph=True)[0]
    for block in (1,7,64):
        e,f = stationary_force(state,h,v,nuclei,x,block=block)
        torch.testing.assert_close(e,dense)
        torch.testing.assert_close(f,expected)


def test_checkpoint_and_order():
    model = load_hhe()
    for atoms, ms in SYSTEMS.values():
        z = torch.tensor(atoms)
        r = geometry(.925)
        a,b = model.predict(z,r)
        e,f = MemoryDMRG(model.memory,ms)(z,r)
        assert abs(float(a.detach()-e)) < .01
        assert (b-f).abs().max() < .1
        c,d = model.predict(z.flip(0), r.flip(0))
        torch.testing.assert_close(a,c)
        torch.testing.assert_close(b,d.flip(0))
    with pytest.raises(ValueError):
        model.predict(torch.tensor([1,3]), r)


def test_retrieval_in_solver():
    m = load_hhe(learned_retrieval=True).memory
    assert not torch.allclose(m.reference.controller.weight, torch.eye(9,dtype=torch.double))
    solver = MemoryDMRG(m,ms=1)
    z = torch.tensor([1,2])
    for distance in (.55,.75,.95,1.15,1.35,1.55):
        solver(z,geometry(distance))
    x = geometry(.825)
    key = m.features(m.physical(x))
    query = solver.keys.ball.expmap0(m.reference.controller(key))
    best = solver.keys.read_weights(query,1.)[:6].argmax()
    a,b = solver(z,x)
    assert solver.last_slot == int(best)
    e,f = MemoryDMRG(m,ms=1)(z,x)
    torch.testing.assert_close(a,e)
    torch.testing.assert_close(b,f)
