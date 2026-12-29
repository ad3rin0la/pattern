import math
import pytest
import torch
from tope.quantum.perc.spinor import SpinorBundle, SpinorHamiltonian, clifford, spin_rotation


def test_clifford():
    a, b, _ = clifford(torch.eye(3))
    torch.testing.assert_close(a @ b + b @ a, torch.zeros_like(a))
    torch.testing.assert_close(spin_rotation(torch.tensor([0., 0., 2*math.pi], dtype=torch.double)), -a @ a)
    v = torch.zeros(3, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(spin_rotation, (v,))


def test_connection():
    g = spin_rotation(torch.eye(3))
    bundle = SpinorBundle(g)
    flat = SpinorBundle.identity(3)
    x = torch.arange(6).reshape(3, 2).to(g.dtype)
    edges = [[0, 1], [1, 2], [2, 0]]
    def rotate(v):
        return (bundle.temporal(flat) @ v[..., None]).squeeze(-1)
    torch.testing.assert_close(bundle.laplacian(rotate(x), edges), rotate(flat.laplacian(x, edges)))
    torch.testing.assert_close(bundle.link(0, 1) @ bundle.link(1, 2), bundle.link(0, 2))
    with pytest.raises(ValueError):
        SpinorBundle(1j*g)


@pytest.mark.parametrize("rotated", [False, True])
@pytest.mark.parametrize("spin,energy", [(0, 2-math.sqrt(8)), (2, 0.)])
def test_hubbard_dimer(rotated, spin, energy):
    v = torch.zeros((2,)*4)
    v[0,0,0,0] = v[1,1,1,1] = 4
    bundle = SpinorBundle(spin_rotation(torch.eye(3)[:2])) if rotated else None
    ham = SpinorHamiltonian.from_spatial([[0., -1.], [-1., 0.]], v, bundle)
    result = ham.solve([1,0,0,1], [[0,0,0], [1,0,0]], twoS=spin)
    assert result.energy == pytest.approx(energy, abs=1e-9)


def test_incompatible():
    bundle = SpinorBundle.identity(2)
    blocks = bundle.local_blocks(torch.eye(2))
    blocks[0,0,0,0] += .1
    with pytest.raises(ValueError, match="spin-free"):
        bundle.spatial(blocks)


def test_reconstruct_and_reject_curvature():
    b = SpinorBundle(spin_rotation(torch.eye(3)))
    links = {(i, j): b.link(i, j) for i, j in [(0, 1), (1, 2), (2, 0)]}
    other = SpinorBundle.from_links(3, links)
    for edge, u in links.items():
        torch.testing.assert_close(other.link(*edge), u)
    links[2, 0] = -links[2, 0]
    with pytest.raises(ValueError, match="holonomy"):
        SpinorBundle.from_links(3, links)
