"""Public package integration against the interacting two-site Hubbard model."""
import math
import numpy as np
import pytest
import torch

from tope.quantum import perc
from tope.quantum.perc.compression.spin_tree import orbital_site

OCC = [1, 0, 0, 1]
XYZ = [[0., 0., 0.], [1., 0., 0.]]
GROUND = 2 - math.sqrt(8)


@pytest.fixture
def ham():
    frames = perc.SpinorBundle(perc.spin_rotation(torch.eye(3)[:2]))
    v = torch.zeros((2,)*4, dtype=torch.double)
    v[0,0,0,0] = v[1,1,1,1] = 4.
    return perc.SpinorHamiltonian.from_spatial([[0., -1.], [-1., 0.]], v, frames)


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    from tope.quantum.perc.compression.complementary import GroupedWigner
    return GroupedWigner(perc.build_weighted(tmp_path_factory.mktemp("spinor")/"native.so"), allow_fallback=True)


@pytest.mark.parametrize("engine", ["reference", "reduced", "compiled", "native"])
def test_molecular_and_tree(ham, engine, request):
    options = {}
    if engine == "native":
        options["native_kernel"] = request.getfixturevalue("kernel")
    r = ham.solve(OCC, XYZ, twoS=0, engine=engine, **options)
    assert r.energy == pytest.approx(GROUND)
    r = perc.su2_dmrg(ham, [orbital_site()]*2, XYZ, target=(2,0,0), engine=engine, **options)
    assert r.energy == pytest.approx(GROUND)


@pytest.mark.parametrize("name", ["integral_direct_dmrg", "native_integral_dmrg",
                                  "adaptive_complementary_dmrg", "adaptive_weighted_dmrg"])
def test_packed(ham, name, request):
    options = {}
    if name != "integral_direct_dmrg":
        options["native_kernel"] = request.getfixturevalue("kernel")
    r = getattr(perc, name)(ham, XYZ, target=(2,0,0), **options)
    assert r.energy == pytest.approx(GROUND)


@pytest.mark.parametrize("backend", [perc.sector_dmrg, perc.two_site_dmrg])
def test_mps(ham, backend):
    e = backend(ham, OCC)[0]
    assert float(e) == pytest.approx(float(backend(ham.terms(), OCC)[0]))


def test_charge_and_active(ham):
    r, _ = perc.PERCSolver().solve_electronic_field(ham, [1, 2])
    assert r.certificate.energy == pytest.approx(GROUND)
    a = ham.active(2)
    np.testing.assert_allclose(a.h, np.kron([[0., -1.], [-1., 0.]], np.eye(2)), atol=1e-12)
    assert a.v[0,1,0,1] == 4.


def test_scf(ham):
    assert float(ham.scf(2).energy) == pytest.approx(0., abs=1e-8)
    grid = (torch.eye(2, dtype=torch.double), torch.ones(2, dtype=torch.double))
    h, v = ham.integrals()
    torch.testing.assert_close(ham.scf(2, grid=grid).energy,
                               perc.rks(h, v, grid[0], 2, *grid).energy)


def test_fail_closed(ham):
    ham.blocks[0,0,0,0] += 0.2
    for convert in (ham.terms, ham.columns, ham.charge_mpo, lambda: ham.active(2), lambda: ham.scf(2)):
        with pytest.raises(ValueError, match="spin-free"):
            convert()


def test_packed_factors(ham):
    from tope.quantum.perc.compression.cholesky import ERIFactors
    factors = ERIFactors(2, torch.tensor([[2.,0.], [0.,0.], [0.,2.]], dtype=torch.double))
    fact = perc.SpinorHamiltonian(ham.bundle, ham.blocks, factors)
    torch.testing.assert_close(fact.scf(2).energy, ham.scf(2).energy)
    packed, dense = fact.columns(), ham.columns()
    for i in range(3):
        torch.testing.assert_close(packed.column(i), dense.column(i))
    mpo, audit = fact.factor_mpo()
    assert audit["ranks"]
    assert float(perc.sector_dmrg(mpo, OCC)[0]) == pytest.approx(GROUND)
    result, _ = perc.PERCSolver().solve_electronic_field(fact, [1,2])
    assert result.certificate.energy == pytest.approx(GROUND)


def test_molecular_field(ham):
    solver = perc.PERCSolver()
    r = solver.solve_spinor(ham, OCC, XYZ, twoS=0)
    assert r.energy == pytest.approx(GROUND)
    xyz = torch.tensor([[0., 0., 0.], [0., 0., 1.4]], dtype=torch.double)
    def solve(bundle):
        result, _ = solver.solve_molecular_field([1,1], xyz, spinor_bundle=bundle)
        return result.certificate.energy
    assert solve(ham.bundle) == pytest.approx(solve(None), abs=1e-10)


def test_active_projection_and_schmidt(ham, kernel):
    projected = perc.project_active_space(ham, 2, [0, 1], [])
    torch.testing.assert_close(projected.source.h, ham.columns().h)
    sector = perc.SpinSectorEmbedding(ham, (2, 0, 0))
    assert float(torch.linalg.eigvalsh(sector.H0)[0]) == pytest.approx(GROUND)
    for adaptive in [False, True]:
        _, _, row, _, _ = perc.PERCSolver().solve_active_space(
            ham, XYZ, target=(2,0,0), native_kernel=kernel, adaptive_topology=adaptive,
            caps=(2,), operator_budgets=(), state_budgets=(), audit_reference={"energy": GROUND})
        assert row["feasible"] and row["energy"] == pytest.approx(GROUND)


def test_malformed_input(ham):
    with pytest.raises(ValueError, match="count mismatch"):
        perc.sector_dmrg(ham, [1,0])
    with pytest.raises(ValueError, match="dimensions"):
        perc.SpinorHamiltonian(ham.bundle, ham.blocks, torch.zeros(2)).charge_mpo()
    ham.eri[0,1,1,1] = 1
    with pytest.raises(ValueError, match="symmetry"):
        ham.columns()


def test_native_geometric_reference(ham):
    from tope.quantum.perc.compression.reference_extensions import native_correlated
    xyz = torch.tensor([[0.,0.,0.], [0.,0.,1.4]], dtype=torch.double)
    ref = native_correlated([1,1], xyz, engine="sector")
    result = native_correlated([1,1], xyz, spinor_bundle=ham.bundle)
    torch.testing.assert_close(result.energy, ref.energy, atol=1e-8, rtol=0)
    torch.testing.assert_close(result.natural_occupations, ref.natural_occupations, atol=1e-7, rtol=0)
