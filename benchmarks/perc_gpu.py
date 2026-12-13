"""H2/STO-3G two-site DMRG versus dense two-electron diagonalization."""
import argparse
import json
from itertools import product
from time import perf_counter

import torch

from tope.quantum.perc.execution import Execution, available_devices
from tope.quantum.perc.integrals import molecular_integrals
from tope.quantum.perc.mps_solver import ProductTerm, fermion_string, two_site_dmrg


def hamiltonian(distance, run=None):
    options = {}
    if run is not None:
        options = dict(eri_format="cholesky", execution=run,
                       cholesky_tolerance=1e-6 if run.dtype == torch.float32 else 1e-12)
    mol = molecular_integrals([1, 1], [[0, 0, 0], [0, 0, distance]], **options)
    d, u = torch.linalg.eigh(mol.overlap)
    x = (u * d.rsqrt()) @ u.T
    h = x.T @ mol.core @ x
    if run is None:
        g = torch.einsum("abcd,ap,bq,cr,ds->pqrs", mol.eri, x, x, x, x)
    else:
        h = run.tensor(h)
        factors = mol.eri.transform(run.tensor(x)).matrices()
        # Only the tiny H2 fixture expands the transformed interaction.
        g = torch.einsum("xpq,xrs->pqrs", factors, factors)
    terms = []

    def add(weight, *ops):
        terms.append(ProductTerm(weight, fermion_string(4, ops)))

    add(h.new_tensor(float(mol.constant)))
    for p, q, spin in product(range(2), repeat=3):
        add(h[p,q], (2*p+spin, True), (2*q+spin, False))
    for p, q, r, s, a, b in product(range(2), repeat=6):
        add(g[p,q,r,s] * .5, (2*p+a, True), (2*r+b, True),
            (2*s+b, False), (2*q+a, False))
    if run is not None:
        # 2 (N-2)^2, zero in the target sector.
        add(h.new_tensor(8.))
        for i in range(4):
            add(h.new_tensor(-6.), (i, True), (i, False))
            for j in range(i):
                add(h.new_tensor(4.), (i, True), (i, False), (j, True), (j, False))
    return terms


def energy(distance, run):
    terms = hamiltonian(distance, run)
    if run is None:
        h = torch.zeros(16, 16, dtype=torch.double)
        for term in terms:
            op = torch.ones(1, 1, dtype=torch.double)
            for local in term.operators:
                op = torch.kron(op, local.contiguous())
            h += term.coefficient * op
        sector = [i for i in range(16) if i.bit_count() == 2]
        return float(torch.linalg.eigvalsh(h[sector][:, sector])[0])
    e, _, history = two_site_dmrg(terms, [1, 1, 0, 0], bond_dim=4, sweeps=6,
                                  tolerance=5e-6 if run.dtype == torch.float32 else 1e-11,
                                  execution=run)
    run.synchronize()
    return float(e)


def measure(run, distance=1.4, step=.005):
    start = perf_counter()
    e, plus, minus = [energy(distance + delta, run) for delta in (0, step, -step)]
    return dict(energy_Ha=e, force_z_atom2_Ha_bohr=(minus-plus)/(2*step),
                seconds_three_geometries=perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", default=["cpu", "mps", "cuda"])
    args = parser.parse_args()
    result = {"torch": torch.__version__, "distance_bohr": 1.4, "step_bohr": .005,
              "dense_cpu": measure(None)}
    for device in args.devices:
        if device not in available_devices():
            result[device] = "unavailable"
            continue
        row = measure(Execution(device))
        for key in ("energy_Ha", "force_z_atom2_Ha_bohr"):
            row["abs_error_"+key] = abs(row[key]-result["dense_cpu"][key])
        result[device] = row
    print(json.dumps(result, indent=2, allow_nan=False))
