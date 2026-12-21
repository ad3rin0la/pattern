"""Run with the native Gaussian library built."""
import json
import numpy as np
import torch
from tope.quantum.perc.active_mlip import active_integrals, EV_PER_HARTREE


def energy(q):
    a,b,t = q
    x = torch.tensor([[0.,0,0],[a,0,0],[b*np.cos(t),b*np.sin(t),0]], dtype=torch.double)
    h,g,c = active_integrals([8,1,1], x, backend='cpp')
    eye = torch.eye(2, dtype=h.dtype)
    mat = torch.kron(h.contiguous(), eye) + torch.kron(eye,h.contiguous())
    mat += g.permute(0,2,1,3).reshape(4,4)
    return float((torch.linalg.eigvalsh(mat)[0]+c)*EV_PER_HARTREE)


if __name__ == '__main__':
    torch.set_num_threads(1)
    rng = np.random.default_rng(153)
    for i in range(48):
        q = np.array([.99,.99,1.76]) + rng.uniform(-1,1,3)*[.07,.07,.16]
        gradient = [(energy(q+d)-energy(q-d))/2e-4 for d in np.eye(3)*1e-4]
        print(json.dumps([q.tolist(),energy(q),gradient]),flush=True)
