from unittest.mock import patch

import pytest
import torch

from tope.quantum.perc.compression.direct_integrals import IntegralColumns
from tope.quantum.perc.matrix_free import ElectronicOperator
from tope.quantum.perc.solver import PERCSolver
from tope.quantum.perc.tensor_continuation import TensorPurification, compress


def dense_density(a):
    # Independent Jordan-Wigner reference for two spatial orbitals.
    eye = torch.eye(2, dtype=a.dtype)
    parity = torch.diag(eye.new_tensor([1., -1.]))
    ops = []
    for j in range(4):
        x = eye.new_ones(1,1)
        for k in range(4):
            local = parity if k < j else (eye if k > j else eye.new_tensor([[0.,1.],[0.,0.]]))
            x = torch.kron(x, local)
        ops.append(x)
    return sum(a[i,j]*(ops[2*i+s].T @ ops[2*j+s])
               for i in range(2) for j in range(2) for s in range(2))


def test_complex_mixed_action():
    torch.manual_seed(31)
    h = torch.tensor([[1.,-.3],[-.3,.7]], dtype=torch.double)
    l = h.flip(0,1)
    g = torch.einsum('ij,kl->ijkl', l, l)
    source = IntegralColumns.dense(h, g, 1.25)
    with pytest.raises(ValueError):
        ElectronicOperator(source, max_rank=0)
    op = ElectronicOperator(source)
    dense = dense_density(h-l@l/2) + dense_density(l).matrix_power(2)/2
    dense = dense.to(torch.cdouble) + 1.25*torch.eye(16)
    x = torch.randn(16, 3, dtype=torch.cdouble)
    x /= x.norm()
    state = compress(x, (4,4), 4)
    apply = PERCSolver().apply_electronic
    with patch.object(TensorPurification, 'factor', side_effect=AssertionError):
        r = apply(op, state, bond=1, max_bond=4, atol=1e-12, shift=.25)
        low = apply(op, state, bond=1, shift=.25)
    expected = dense @ x
    e = (x.conj()*expected).sum().real
    torch.testing.assert_close(r.energy, e)
    torch.testing.assert_close(r.residual, (expected-e*x).norm())
    def error(out):
        return (TensorPurification(out.cores, out.rounding_bound).factor()-expected+.25*x).norm()
    assert error(r) < 1e-12
    assert 1e-4 < error(low) <= low.rounding_bound+1e-12
    with pytest.raises(RuntimeError):
        apply(op, state, bond=1, atol=1e-12)


def test_long_chain():
    n = 32
    h = torch.eye(n, dtype=torch.double)
    def forbidden(_):
        raise AssertionError('Zero pair diagonal needs no integral columns')
    source = IntegralColumns(h, h.new_zeros(n*(n+1)//2), forbidden)
    core = h.new_zeros(1,4,1)
    core[0,2,0] = 1.
    state = TensorPurification((core,)*n, h.new_zeros(()))
    r = ElectronicOperator(source).apply(state, bond=2, shift=n)
    assert abs(r.energy-n) < 1e-10
    assert r.residual < 1e-10
    assert r.cores[0].norm() < 1e-10


def test_single_site():
    h = torch.tensor([[.5]], dtype=torch.double)
    op = ElectronicOperator(IntegralColumns.dense(h, h.new_ones(1,1,1,1)))
    state = compress(torch.eye(4,dtype=h.dtype), (4,), 1)
    out = op.apply(state, bond=1)
    torch.testing.assert_close(out.cores[0][0], torch.diag(h.new_tensor([0.,.25,.25,1.])))
