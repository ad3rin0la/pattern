"""CAS(6,6) solver validation. Relay fragment and external FCIDUMPs are distinct."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from pyscf import ao2mo, fci, gto, lib, mcscf, scf
from pyscf.tools import fcidump


def relay(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != 'be40b3a602c6ed2856eadd543d1ebdb500ae7d76b557b2b0003f26d99b246bf6':
        raise ValueError('Expected original capped SI 002 trajectory')
    lines = raw.decode().splitlines()
    for j in range(10):
        atoms = [lines[180*j+1+i] for i in (142,144,141,159,160,161,147,148,149)]
        mol = gto.M(atom='\n'.join(atoms), basis='6-31g', verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1e-11)
        if not mf.converged:
            raise RuntimeError(f'SCF failed on frame {j}')
        cas = mcscf.CASCI(mf, 6, 6)
        h, core = cas.get_h1eff()
        yield j, h, cas.get_h2eff(), core


def external(paths):
    for path in paths:
        data = fcidump.read(path, verbose=False)
        if (data['NORB'], data['NELEC'], data.get('MS2', 0)) != (6, 6, 0):
            raise ValueError('Expected six orbitals and three alpha, three beta')
        yield path, data['H1'], data['H2'], data.get('ECORE', 0.)


def cases(source):
    for name, h, eri, core in source:
        eri = ao2mo.restore(1, eri, 6)
        addr, block = fci.direct_spin1.pspace(h, eri, 6, (3,3), np=400)
        order = np.argsort(addr)
        matrix = block[np.ix_(order, order)]
        # Force iterative FCI for the comparator, bypass full pspace diagonalization.
        e, ci = fci.direct_spin1.kernel(h, eri, 6, (3,3), pspace_size=0,
                                       davidson_only=True, tol=1e-13, max_cycle=200)
        if np.linalg.norm(matrix @ ci.ravel()-e*ci.ravel()) > 1e-6:
            raise RuntimeError('FCI comparator or determinant ordering failed')
        yield name, matrix, core, e, ci.ravel()


def main():
    import json
    import torch
    from tope.quantum.perc.solver import PERCSolver
    from tope.quantum.perc.tensor_continuation import ReferenceController, train_controller

    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--relay')
    group.add_argument('--fcidump', nargs='+')
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    parser.add_argument('--train', type=int, default=None)
    parser.add_argument('--save')
    parser.add_argument('--load')
    args = parser.parse_args()
    torch.manual_seed(7)
    lib.num_threads(2)
    torch.set_num_threads(1)
    source = relay(args.relay) if args.relay else external(args.fcidump)
    rows = list(cases(source))
    split = (6 if args.relay else 0) if args.train is None else args.train
    if args.load:
        if args.train or args.save:
            parser.error('Use --load separately from training')
        split = 0
    if not 0 <= split < len(rows) or (args.save and not split):
        parser.error('Training requires a nonempty holdout and saving requires training')
    pairs = [(torch.as_tensor(h, device=args.device), torch.as_tensor(c, device=args.device))
             for _, h, _, _, c in rows]
    solver = PERCSolver()
    models = {'diagonal': None}
    report = dict(source='isolated relay RHF/6-31G' if args.relay else 'external FCIDUMP',
                  device=args.device, seed=7, training_frames=split, results=[])
    if split:
        model = ReferenceController(400).double().to(args.device)
        loss = train_controller(model, pairs[:split])
        report['cross_entropy'] = [float(loss[0]), float(loss[-1])]
        models['dnc'] = model
        if args.save:
            payload = dict(weights={k:v.tolist() for k,v in model.state_dict().items()},
                           source=report['source'], training_frames=split, seed=7)
            Path(args.save).write_text(json.dumps(payload, allow_nan=False))
    elif args.load:
        payload = json.loads(Path(args.load).read_text())
        model = ReferenceController(400).double().to(args.device)
        model.load_state_dict({k:torch.tensor(v, dtype=torch.double)
                               for k,v in payload['weights'].items()})
        models['dnc'] = model.eval()
        report['checkpoint_source'] = payload['source']
        if args.relay and payload['source'] == report['source']:
            split = payload['training_frames']
            report['training_frames'] = split
    failed = False
    for i, ((name, _, core, ref, _), (h, ci)) in enumerate(zip(rows, pairs)):
        for method, controller in models.items():
            r = solver.solve_tensor_continuation(h, (20,20), controller=controller,
                                                bond=8, max_bond=20, tol=1e-7)
            fidelity = abs(torch.vdot(ci, r['state'].factor().flatten()))**2
            error = abs(float(r['energy'])-ref)
            failed |= not r['accepted'] or error > 1e-8
            report['results'].append(dict(frame=name, held_out=(i>=split if split else None), method=method,
                reference_Ha=core+ref, error_Ha=error, fidelity=float(fidelity),
                fallback=r['fallback'], iterations=r['iterations'], accepted=r['accepted'],
                ranks=[dict(cap=b, error_Ha=abs(float(e)-ref), residual_Ha=float(res))
                       for b,e,res in r['attempts']]))
    print(json.dumps(report, indent=2, allow_nan=False))
    if failed:
        raise SystemExit('Energy or residual tolerance exceeded')


if __name__ == '__main__':
    main()
