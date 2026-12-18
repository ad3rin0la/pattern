"""Run python -m tope.quantum.perc.calibrate_memory to regenerate H2 labels and fit."""
import json
from pathlib import Path
import torch
from .memory_ccann import MemoryCCANN
from .memory_dmrg import MemoryDMRG
from .operator_memory import OperatorMemory


def fit_readout(model, samples, *, force_weight=1., ridge=1e-10):
    """Regularized least squares on the linear residual map and atomic bias."""
    if ridge <= 0 or force_weight <= 0:
        raise ValueError("Expected positive ridge and force weight")
    params = (model.memory.tensor.right.weight, model.atomic.bias)
    rows, targets = [], []
    for z, x, energy, forces in samples:
        e, f = model.predict(z, x, training=True)
        for pred, ref, scale in ((e, energy, 1.), (f, forces, force_weight**.5)):
            for value, label in zip(pred.flatten(), ref.flatten(), strict=True):
                grad = torch.autograd.grad(value, params, retain_graph=True,
                                           allow_unused=True)
                row = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten()
                                 for g, p in zip(grad, params)])
                rows.append(scale*row)
                targets.append(scale*(label-value.detach()))
    a, b = torch.stack(rows), torch.stack(targets)
    u, s, vh = torch.linalg.svd(a, full_matrices=False)
    delta = vh.T @ ((u.T @ b)*s/(s.square()+ridge))
    if not torch.isfinite(delta).all():
        raise ValueError("Invalid readout update")
    with torch.no_grad():
        for param, change in zip(params, delta.split([p.numel() for p in params])):
            param.add_(change.reshape_as(param))


def build():
    with torch.random.fork_rng():
        torch.manual_seed(71)
        return MemoryCCANN(OperatorMemory([.25,.5,.8,1.2,1.7,2.3], 1.4, 2, rank=3),
                           width=4, experts=2)


def _h2_domain(module, args):
    z, r = args[:2]
    if z.shape != (2,) or not (z == 1).all() or not .55 <= (r[0]-r[1]).norm() <= 1.55:
        raise ValueError("H2 checkpoint requires two H atoms at 0.55 to 1.55 angstrom")


def load_h2(path=None):
    data = json.loads(Path(path or Path(__file__).with_name('h2_memory.json')).read_text())
    model = build()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.startswith('memory.reference.'):
                continue
            if name in ('atoms.weight', 'species.weight'):
                p = p[1]
            p.copy_(torch.tensor(data['weights'][name], dtype=p.dtype))
    model.register_forward_pre_hook(_h2_domain)
    return model.eval()


def calibrate():
    model = build()
    teacher = MemoryDMRG(model.memory)
    z = torch.tensor([1, 1])
    def sample(d):
        r = torch.tensor([[0.,0.,0.],[d,0.,0.]], dtype=torch.double)
        return z, r, *teacher(z, r)
    train = [sample(i/100) for i in range(55, 156, 5)]
    fit_readout(model, train)
    # Holdout energies and forces come from fresh cold solves.
    hits = teacher.hits
    records = []
    for i in range(55, 155, 5):
        teacher = MemoryDMRG(model.memory)
        d = (i+2.5)/100
        z, r, e, f = sample(d)
        a, b = model.predict(z, r)
        records.append([d, e.item(), f[1,0].item(), a.item(), b[1,0].item()])
    t = torch.tensor(records, dtype=torch.double)
    errors = (t[:,1:3]-t[:,3:]).abs()
    data = dict(scope='Neutral H2, ms=0, STO-3G, 0.55 to 1.55 angstrom only',
                train_count=len(train), warm_starts=hits,
                holdout_columns=['angstrom','reference_eV','reference_F2x_eV_A',
                                 'prediction_eV','prediction_F2x_eV_A'],
                mae=errors.mean(0).tolist(), max_error=errors.amax(0).tolist())
    print(data)
    data['holdout'] = records
    data['weights'] = {k: (p[1] if k in ('atoms.weight','species.weight') else p).tolist()
                       for k,p in model.named_parameters()
                       if not k.startswith('memory.reference.')}
    Path('h2_memory.json').write_text(json.dumps(data, allow_nan=False)+'\n')


if __name__ == '__main__':
    torch.set_num_threads(1)
    calibrate()
