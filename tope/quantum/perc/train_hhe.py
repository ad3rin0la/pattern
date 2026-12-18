"""CPU double H/He diatomic interpolation and MPS retrieval benchmark."""
import json
from pathlib import Path
import torch
from .calibrate_memory import fit_readout
from .memory_ccann import MemoryCCANN
from .memory_dmrg import MemoryDMRG
from .operator_memory import OperatorMemory

SYSTEMS = {'H2': ([1,1],0), 'HHe': ([1,2],1), 'He2': ([2,2],0)}


def build():
    with torch.random.fork_rng():
        torch.manual_seed(36)
        memory = OperatorMemory([.2,.4,.6,.85,1.15,1.5,1.9,2.3,2.65], 1.3, 2, rank=6)
        return MemoryCCANN(memory, width=4, experts=2)


def _domain(module, args):
    z, x = args[:2]
    if (z.shape != (2,) or not ((z==1)|(z==2)).all()
            or not .55 <= (x[0]-x[1]).norm() <= 1.55):
        raise ValueError("Checkpoint limited to H/He pairs, 0.55–1.55 angstrom")


def _weights(model):
    for name, param in model.named_parameters():
        yield name, param[1:3] if name in ('atoms.weight','species.weight') else param


def load_hhe(path=None, *, learned_retrieval=False):
    data = json.loads(Path(path or Path(__file__).with_name('hhe_memory.json')).read_text())
    model = build()
    with torch.no_grad():
        for name, p in _weights(model):
            if name == "memory.reference.controller.weight" and not learned_retrieval:
                continue
            p.copy_(p.new_tensor(data['weights'][name]))
    model.register_forward_pre_hook(_domain)
    return model.eval()


def fidelity(a, b):
    """Squared overlap of normalized spatial MPS in a common orbital index frame."""
    env = a[0].new_ones(1,1)
    for u,v in zip(a,b,strict=True):
        env = torch.einsum('ij,ipa,jpb->ab',env,u.conj(),v)
    return env.squeeze().abs().square()


def retrieval_set(rows, anchors):
    features, labels = [], []
    for b, state in rows:
        overlaps = torch.stack([fidelity(state, ref) for _, ref in anchors])
        if float(overlaps.max()-overlaps.min()) > 1e-10:
            features.append(b)
            labels.append(overlaps)
    return torch.stack(features), torch.stack(labels)


def fit_controller(memory, train, test, steps=300):
    # The production reader stores expmap0(features), one key per spatial MPS.
    controller = memory.reference.controller
    ball = memory.reference.memory.ball
    def scores(batch):
        b, keys, labels = batch
        query = ball.expmap0(controller(b))
        return -ball.dist(query[:,None], keys).square()

    @torch.no_grad()
    def evaluate(batch):
        _, _, labels = batch
        best, target = labels.max(1)
        chosen = scores(batch).argmax(1)
        return dict(queries=len(target), correct=int((chosen==target).sum()),
                    mean_regret=float((best-labels.gather(1,chosen[:,None]).flatten()).mean()))

    baseline = evaluate(test)
    opt = torch.optim.Adam(controller.parameters(), lr=.008)
    identity = torch.eye(controller.in_features, dtype=torch.double)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(scores(train), train[2].argmax(1))
        loss = loss + .002*(controller.weight-identity).square().sum()
        loss.backward()
        opt.step()
    return dict(identity=baseline, learned=evaluate(test))


def geometry(d):
    return torch.tensor([[0.,0.,0.],[d,0.,0.]], dtype=torch.double)


def train():
    m = build()
    samples, validation = [], {}
    retrieval = [[], []]
    for name, (atoms, ms) in SYSTEMS.items():
        z = torch.tensor(atoms)
        validation[name] = []
        rows = []
        for i in range(41):
            x = geometry((22+i)/40)
            # Cold labels for both the training and independent midpoint sets.
            solver = MemoryDMRG(m.memory, ms)
            e,f = solver(z,x)
            item = (z,x,e,f)
            if i%2:
                validation[name].append(item)
            else:
                samples.append(item)
            rows.append((m.memory.features(m.memory.physical(x)), solver.slots[0][1]['sites']))
        if name == 'He2':
            continue  # Filled active space has identical restart states.
        anchors = rows[::8]
        keys = m.memory.reference.memory.ball.expmap0(torch.stack([b for b,_ in anchors]))
        for group, queries in zip(retrieval, ([r for i,r in enumerate(rows) if i%2==0 and i%8], rows[1::2])):
            b, labels = retrieval_set(queries, anchors)
            group.append((b, keys.expand(len(b),-1,-1), labels))
    fit_readout(m, samples, ridge=1e-13)
    batches = [tuple(torch.cat(t) for t in zip(*g)) for g in retrieval]
    data = dict(train_count=len(samples), retrieval=fit_controller(m.memory,*batches), errors={})
    for name, group in validation.items():
        errors = []
        for z,x,e,f in group:
            a,b = m.predict(z,x)
            errors.append([abs(float(a.detach()-e)), abs(float(b[1,0]-f[1,0]))])
        t = torch.tensor(errors, dtype=torch.double)
        data['errors'][name] = dict(count=len(group), mae=t.mean(0).tolist(),
                                    maximum=t.amax(0).tolist())
    print(data)
    data['weights'] = {k:p.tolist() for k,p in _weights(m)}
    Path('hhe_memory.json').write_text(json.dumps(data,allow_nan=False)+'\n')


if __name__ == '__main__':
    torch.set_num_threads(1)
    train()
