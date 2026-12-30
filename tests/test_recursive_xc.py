import pytest
import torch
from tope.quantum.perc.dft import RecursiveXC, molecular_rks


def test_local_reuse_and_derivatives():
    a = torch.eye(2, dtype=torch.double).repeat_interleave(3, dim=0)
    w = torch.ones(6, dtype=a.dtype)
    p = torch.eye(2, dtype=a.dtype)
    grid = RecursiveXC(a, w, 3)
    grid(p)
    p[0, 0] = 0.6
    e, v = grid(p)
    assert grid.reused_points == 3
    q = p.clone().requires_grad_()
    fresh, potential = grid(q)
    assert grid.reused_points == 0
    torch.testing.assert_close(e, fresh)
    torch.testing.assert_close(v, potential)
    torch.testing.assert_close(torch.autograd.grad(fresh, q)[0], v)
    with pytest.raises(ValueError):
        RecursiveXC(a, w, 0)


def test_fixed_grid_xc_force():
    x = torch.linspace(-2, 2, 17, dtype=torch.double)
    def energy(r):
        a = torch.exp(-(x-r).square())[:, None]
        return RecursiveXC(a, torch.ones_like(x), 4)(x.new_ones(1, 1))[0]
    r = x.new_tensor(.35, requires_grad=True)
    force = -torch.autograd.grad(energy(r), r)[0]
    fd = (energy(r.detach()-1e-5)-energy(r.detach()+1e-5))/2e-5
    torch.testing.assert_close(force, fd, atol=1e-8, rtol=1e-6)


@pytest.mark.parametrize("correlation", [False, True])
def test_h2_rks(correlation):
    def solve(size):
        return molecular_rks([1, 1], [[0., 0., -.7], [0., 0., .7]],
                             spacing=.55, padding=4.,
                             scf_options=dict(correlation=correlation, xc_block_size=size))
    reference, recursive = solve(None), solve(257)
    for name in ("energy", "density"):
        torch.testing.assert_close(getattr(reference, name), getattr(recursive, name),
                                   atol=1e-11, rtol=0)
