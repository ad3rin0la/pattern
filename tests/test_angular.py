import unittest
import torch
from tope.quantum.perc.angular import AngularCCANN,Committee
from tope.quantum.perc.mlip import PERCMLIP


class AngularTests(unittest.TestCase):
    def test_symmetries_and_derivatives(self):
        model=AngularCCANN().double()
        x=torch.tensor([[0.,0,0],[.77,.13,0],[.12,.9,-.1]],dtype=torch.double)
        z=torch.tensor([1,2,1])
        e,f=model.predict(z,x,training=True)
        f.square().sum().backward()
        for layer in (model.compete,model.electronic):
            self.assertGreater(layer.weight.grad.norm().item(),0)
        p=[1,0,2]
        a,b=model.predict(z[p],x[p].roll(1,1)+3)
        torch.testing.assert_close(a,e)
        torch.testing.assert_close(b,f[p].roll(1,1))
        torch.testing.assert_close(f.sum(0),torch.zeros_like(x[0]),atol=1e-9,rtol=0)
        d=torch.zeros_like(x)
        d[2,1]=1e-5
        fd=(model.predict(z,x-d)[0]-model.predict(z,x+d)[0])/2e-5
        torch.testing.assert_close(fd,f[2,1])
        ensemble=Committee([model,model])
        torch.testing.assert_close(PERCMLIP(ensemble).evaluate(z,x)[1],f)
        with self.assertRaises(KeyError):
            ensemble.interval(z,x)
