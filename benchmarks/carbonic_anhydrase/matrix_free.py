"""Independent spin-string comparison. Dense arrays only in validation code."""
import argparse
import json
import numpy as np
import torch
from pyscf import fci, ao2mo

from .continuation import relay, external
from tope.quantum.perc.compression.direct_integrals import IntegralColumns
from tope.quantum.perc.matrix_free import ElectronicOperator
from tope.quantum.perc.solver import PERCSolver
from tope.quantum.perc.tensor_continuation import compress, TensorPurification


def spatial(ci):
    """Permute alpha-first determinants to interleaved fermionic site order."""
    out = np.zeros(4**6)
    strings = list(map(int, fci.cistring.make_strings(range(6), 3)))
    for i, a in enumerate(strings):
        for j, b in enumerate(strings):
            index = swaps = 0
            for k in range(6):
                index = 4*index + 2*((a >> k)&1) + ((b >> k)&1)
                swaps += ((b >> k)&1) * (a >> (k+1)).bit_count()
            out[index] = (-1)**swaps * ci[i,j]
    return torch.from_numpy(out[:, None])


def validate(row, device, bond, max_bond=None):
    name, h, eri, core = row
    g = ao2mo.restore(1, eri, 6)
    ref, ci = fci.direct_spin1.kernel(h, g, 6, (3,3), pspace_size=0,
                                     davidson_only=True, tol=1e-13, max_cycle=200)
    op = ElectronicOperator(IntegralColumns.dense(h, g, core))
    state = compress(spatial(ci).to(device), (4,)*6, 64)
    options = {} if max_bond is None else dict(max_bond=max_bond, atol=1e-9)
    action = PERCSolver().apply_electronic(op, state, bond=bond, shift=core, **options)
    h2 = fci.direct_spin1.absorb_h1e(h, g, 6, (3,3), .5)
    target = spatial(fci.direct_spin1.contract_2e(h2, ci, 6, (3,3)))
    actual = TensorPurification(action.cores, action.rounding_bound).factor().cpu()
    return dict(frame=name, initial_cap=bond, final_cap=action.bond, energy_error=abs(float(action.energy)-core-ref),
                action_error=float((actual-target).norm()), residual=float(action.residual),
                rounding_bound=float(action.rounding_bound), pair_remainder=action.pair_remainder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--relay')
    group.add_argument('--fcidump', nargs='+')
    parser.add_argument('--bond', type=int, default=64)
    parser.add_argument('--max-bond', type=int)
    parser.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    args = parser.parse_args()
    source = relay(args.relay) if args.relay else external(args.fcidump)
    for row in source:
        result = validate(row, args.device, args.bond, args.max_bond)
        print(json.dumps(result, allow_nan=False), flush=True)
        if max(result['action_error'], result['energy_error']) > 1e-8 or result['residual'] > 1e-6:
            raise SystemExit('Failed action or eigenstate comparison')
