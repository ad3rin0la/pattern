import torch
from tope.quantum.perc.electronic import _grassmann_step, rhf
from tope.quantum.perc.integrals import molecular_integrals


def test_metric_and_gauge():
    eye = torch.eye(4, dtype=torch.double)
    root = torch.diag(torch.arange(1., 5., dtype=torch.double))
    metric = root @ root
    basis = root.inverse()
    a = basis[:, :2]
    b = .8 * a + .6 * basis[:, 2:]
    step = _grassmann_step(a, b, metric, .4)
    rotated = _grassmann_step(a.flip(1), -b, metric, .4)
    torch.testing.assert_close(step.T @ metric @ step, eye[:2, :2])
    torch.testing.assert_close(step @ step.T, rotated @ rotated.T)
    assert not torch.allclose(step, a)
    assert not torch.allclose(step, b)


def test_lih_reference_and_warm_start():
    from tope.quantum.perc import ManyBodyInteraction
    op = ManyBodyInteraction(6, [((0,1,2),(0,1,2),.01)])
    ints = molecular_integrals([3, 1], [[0., 0., 0.], [0., 0., 3.]], eri_format=op)
    args = ints.core, ints.eri, ints.overlap, ints.electrons
    reference = rhf(*args, update="density")
    for initial in (None, .9 * reference.density):
        result = rhf(*args, initial_density=initial)
        torch.testing.assert_close(result.energy, reference.energy, atol=1e-9, rtol=0)
        p = result.density
        torch.testing.assert_close(p @ ints.overlap @ p, 2 * p)
        assert result.residual < 1e-9
