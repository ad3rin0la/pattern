import unittest
import torch

from tope.quantum.perc.solver import PERCSolver
from tope.quantum.perc.tensor_continuation import (
    TensorPurification, ReferenceController, compress, train_controller,
)


class TensorTests(unittest.TestCase):
    def test_mixed(self):
        x = torch.randn(12, 3, dtype=torch.cdouble)
        x /= x.norm()
        tt = compress(x, (2,3,2), 12).rounded(12)
        torch.testing.assert_close(tt.factor(), x)
        y = x.view(2,3,2,3).transpose(0,1).reshape(3,-1)
        torch.testing.assert_close(tt.local(1), y @ y.mH)

    def test_long_train(self):
        # Redundant representation of a GHZ state with 2**48 physical entries.
        a = torch.zeros(4,2,4,dtype=torch.double)
        a[0,0,0] = a[1,1,1] = 1
        cores = (a.sum(0,keepdim=True),) + (a,)*46 + (a.sum(2,keepdim=True),)
        state = TensorPurification(cores, torch.tensor(0.)).rounded(2)
        self.assertEqual(max(t.size(-1) for t in state.cores), 2)
        torch.testing.assert_close(state.local(24), torch.eye(2,dtype=torch.double)/2)
        self.assertLess(float(state.discarded), 1e-14)

    def test_residual_gate(self):
        h = torch.diag(torch.tensor([0.,1.,1.,0.],dtype=torch.double))
        h[3,0] = h[0,3] = -1.
        solve = PERCSolver().solve_tensor_continuation
        self.assertFalse(solve(h,(2,2),k=2,bond=1)['accepted'])
        r = solve(h,(2,2),k=2,bond=1,max_bond=2)
        self.assertTrue(r['accepted'])
        self.assertEqual(len(r['attempts']), 2)
        self.assertAlmostEqual(float(r['energy']), -1.)

    def check_device(self, device):
        torch.manual_seed(7)
        m = ReferenceController(8).double().to(device)
        a = torch.randn(8,8,dtype=torch.double,device=device)
        h = a + a.T
        e, v = torch.linalg.eigh(h)
        loss = train_controller(m, [(h,v[:,0])], epochs=5)
        self.assertTrue(torch.isfinite(loss).all())
        self.assertGreater(float(m.cell.weight_ih.grad.norm()), 0.)
        r = PERCSolver().solve_tensor_continuation(h,(2,2,2),controller=m,k=3)
        self.assertTrue(r['accepted'])
        torch.testing.assert_close(r['energy'], e[0])
        self.assertEqual(r['state'].local(0).device.type,device)

    def test_cpu(self):
        self.check_device('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_cuda(self):
        self.check_device('cuda')
