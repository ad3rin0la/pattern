"""Synthetic barrier crossing in reduced units. Run as a Python module."""
import torch
from tope.quantum.perc.quantum_attention import QuantumAttention


def run():
    torch.manual_seed(3)
    torch.set_num_threads(1)
    model = QuantumAttention([[1.], [2.]], [(0, 1), (1, 0)], ((0,), (1,)), 8).double()
    axis = torch.tensor([[0., 0., 0.], [1., 0., 0.]], dtype=torch.double)

    def data(x):
        # Reference double well plus a smooth MM discrepancy.
        d = .04*torch.exp(-x)
        return axis*(2+x), torch.stack((d/.04, d/.05, d/.08))[None]

    grid = torch.linspace(-1.5, 1.5, 51, dtype=torch.double)
    train = [data(x) for x in grid[::2]]
    opt = torch.optim.Adam(model.parameters(), lr=.01)
    for step in range(180):
        r, y = train[(step*7) % len(train)]
        loss = (model(r)-y).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    validation = [data(x) for x in grid[1::2]]
    model.calibrate(torch.stack([model(r) for r, _ in validation]),
                    torch.stack([y for _, y in validation]))

    def evaluate(x):
        x = x.detach().requires_grad_()
        g = model.gates(data(x)[0])[0]
        e = (x.square()-1).square() + (1-g)*.04*torch.exp(-x)
        return float(e.detach()), -float(torch.autograd.grad(e, x)[0]), float(g.detach())

    def trajectory(dt):
        x = torch.tensor(-1., dtype=torch.double)
        v = 1.6
        e, f, g = evaluate(x)
        start = e + .5*v*v
        drift = 0.
        gates = [g]
        for _ in range(round(3/dt)):
            v += .5*dt*f
            x += dt*v
            e, f, g = evaluate(x)
            v += .5*dt*f
            gates.append(g)
            drift = max(drift, abs(e + .5*v*v - start))
        print(dict(dt=dt, max_drift=drift, minimum=min(gates), maximum=max(gates)))
        if min(gates) >= .5 or max(gates) <= .5:
            raise RuntimeError("no gate crossing")
        return drift

    coarse = trajectory(.01)
    fine = trajectory(.005)
    if fine > .4*coarse or fine > .001:
        raise RuntimeError("energy convergence failed")


if __name__ == "__main__":
    run()
