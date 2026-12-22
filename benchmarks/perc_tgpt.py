"""Run from repo root with python -m benchmarks.perc_tgpt."""
import json
import time
from statistics import median

import torch
from tope.quantum.perc.mlip import PERCEN


def samples():
    teacher = PERCEN()
    for n in (2, 4):
        for k in range(13):
            t = torch.arange(n, dtype=torch.double)
            x = torch.stack((t*(.65+.045*k), (t % 2)*(.04*(k % 4)),
                             (t == 3)*(.03*k)), 1)
            z = torch.ones(n, dtype=torch.long)
            yield k % 3 == 1, z, x, *teacher(z, x)


def design(model, z, x):
    def basis(r):
        base, features, _ = model.describe(z, r)
        return torch.cat((base[None], features))
    return basis(x), -torch.autograd.functional.jacobian(basis, x).flatten(1).T


def benchmark(data):
    from tope.quantum.perc.tgpt import TGPT
    for radial, channels in ((True, 10), (True, 20), (False, 10)):
        torch.manual_seed(17)
        model = TGPT({1: -12.696}, radial_only=radial, channels=channels)
        rows = []
        for test, z, x, e, f in data:
            if not test:
                a, b = design(model, z, x)
                rows.append(torch.cat(((a[:1]-e), a[1:])) / len(z))
                rows.extend(torch.cat((b[:, :1]-f.reshape(-1, 1), b[:, 1:]), 1)
                            / f.numel()**.5)
        matrix = torch.stack(rows).detach()
        X, y = matrix[:, 1:], -matrix[:, 0]
        with torch.no_grad():
            model.readout.copy_(torch.linalg.solve(
                X.T@X+1e-9*torch.eye(X.size(1), dtype=X.dtype), X.T@y))
        for n in (2, 4):
            errors, forces = [], []
            for test, z, x, e, f in data:
                if test and len(z) == n:
                    pred, force = model.predict(z, x)
                    errors.append(float((pred.detach()-e).abs())/n)
                    forces.extend((force-f).abs().flatten().tolist())
            print(json.dumps(dict(channels=channels, radial=radial, n=n, count=len(errors),
                                  energy_mae=sum(errors)/len(errors),
                                  force_mae=sum(forces)/len(forces))))
        for n in (4, 16, 64, 128):
            z = torch.ones(n, dtype=torch.long)
            x = torch.arange(n, dtype=torch.double)[:, None]*torch.tensor([[.8, 0, 0]])
            times = []
            for _ in range(13):
                start = time.perf_counter()
                model.predict(z, x)
                times.append(1000*(time.perf_counter()-start))
            print(json.dumps(dict(channels=channels, radial=radial, n=n, ms=median(times[3:]))))


if __name__ == '__main__':
    torch.set_num_threads(1)
    benchmark(list(samples()))
