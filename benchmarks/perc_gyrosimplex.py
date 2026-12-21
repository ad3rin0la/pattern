"""CPU float64 logical readout, mixture checks, and matched reduction timings.

Run from the repository root with python -m benchmarks.perc_gyrosimplex.
"""
import json
import platform
import statistics
import time

import numpy as np
import torch
from scipy.sparse.linalg import expm_multiply

from benchmarks.perc_en.molecular import pyrazine
from tope.quantum.perc import (
    boost, fit_chart, gyro_sum, invariant_mass, kraus_transport, logical_bloch, lorentz_lift,
    project, refine_chart, spin_density,
)
from tope.quantum.perc.electron_nuclear import HBAR, Controls, TensorTrain
from tope.quantum.perc.electron_nuclear_mpo import MPOHamiltonian, ReuseAdaptiveEN

D = torch.float64


def median_ms(fn, repeats=11):
    for _ in range(3):
        fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(1000 * (time.perf_counter() - start))
    return statistics.median(samples)


def tree(messages):
    # One vectorized reduction per level. Input count is a power of two.
    while len(messages) > 1:
        messages = messages[::2] + messages[1::2]
    return messages[0]


def reductions(rng, count, dim):
    r = torch.randn((count, dim), generator=rng, dtype=D)
    r *= torch.rand((count, 1), generator=rng, dtype=D) / r.norm(dim=-1, keepdim=True)
    m = torch.rand(count, generator=rng, dtype=D)
    leaves = m[:, None] * lorentz_lift(r)
    flat = project(leaves.sum(0))
    grouped = leaves.reshape(16, -1, dim + 1).sum(1)
    rebuilt = project(gyro_sum(project(grouped), invariant_mass(grouped)))
    diff = float((flat - project(tree(leaves))).abs().max())
    error = float((flat - rebuilt).abs().max())
    if max(diff, error) > 1e-12:
        raise AssertionError("hierarchy disagreement")
    return dict(count=count, dim=dim, tree_max_abs=diff, mass_max_abs=error,
                flat_ms=median_ms(lambda: project(leaves.sum(0))),
                tree_ms=median_ms(lambda: project(tree(leaves))),
                full_flat_ms=median_ms(lambda: project(gyro_sum(r, m))))


def logical(n):
    # (|0...0> + i |1...1>)/sqrt(2) with a relative phase of pi/2.
    e = torch.eye(2, dtype=torch.complex128)
    state = TensorTrain.product([e[0]] * n).add(TensorTrain.product([e[1]] * n, 1j))
    words = ("X" * n, "Y" + "X" * (n - 1), "Z" + "I" * (n - 1))
    r = logical_bloch(state, words)
    err = float((r - r.new_tensor([0, 1, 0])).abs().max())
    if err > 1e-12:
        raise AssertionError("lost logical phase")
    return dict(qubits=n, dimension=2**n, tt_parameters=state.parameters,
                max_abs=err, readout_ms=median_ms(lambda: logical_bloch(state, words), 5))


def mixtures(rng):
    r = torch.randn(128, 32, 3, generator=rng, dtype=D)
    r /= .05 + r.norm(dim=-1, keepdim=True)
    m = torch.rand(128, 32, generator=rng, dtype=D)
    total = gyro_sum(r, m)
    rho = spin_density(project(total))
    w = m / (1 - r.square().sum(-1)).sqrt()
    ref = (spin_density(r) * (w / w.sum(-1, keepdim=True))[..., None, None]).sum(1)
    u = torch.tensor([.31, -.25, .5], dtype=D)
    values, vectors = torch.linalg.eigh(spin_density(u))
    root = (vectors * values.sqrt()) @ vectors.mH
    filtered = root @ ref @ root
    filtered /= filtered.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None]
    result = dict(batch=128, vertices=32, min_eigenvalue=float(torch.linalg.eigvalsh(rho).min()),
                  trace_error=float((rho.diagonal(dim1=-2, dim2=-1).sum(-1) - 1).abs().max()),
                  mixture_max_abs=float((ref - rho).abs().max()),
                  filter_max_abs=float((filtered - spin_density(project(boost(total, u)))).abs().max()))
    if result["min_eigenvalue"] < 0 or max(result[k] for k in
            ("trace_error", "mixture_max_abs", "filter_max_abs")) > 1e-12:
        raise AssertionError(result)
    return result


def interpolate(vertices, rows, i, h0, *, rotating, equal_mass):
    """Predict a midpoint from neighbors alone, optionally evolving each to its time.

    Equal m gives geometric weights. Equal m*gamma gives the affine control.
    The bare electronic term is fixed before either trajectory runs.
    """
    operators = []
    for j in (i - 1, i + 1):
        r = vertices[j]
        weight = lorentz_lift(r)[0] if equal_mass else 1.
        x = weight * spin_density(r)
        if rotating:
            dt = rows[i]["fs"] - rows[j]["fs"]
            u = torch.matrix_exp((-1j * dt / HBAR) * h0)
            x = kraus_transport(x, u[None])
        operators.append(x)
    total = sum(operators)
    return total / total.trace().real


def molecular(*, coherent=False):
    """Read out the electronic qubit at every accepted time of a small LVC run."""
    m, end, step = 4, 4., .5
    terms, initial, obs = pyrazine.fixture(m)
    if coherent:
        # Retain both parity sectors for a phase-sensitive initial state.
        electronic = torch.tensor([1., 1j], dtype=torch.complex128) / np.sqrt(2)
        initial = TensorTrain((electronic.reshape(1, 2, 1), *initial.cores[1:]))
    controls = Controls(state_tolerance=.002, schmidt_tolerance=.002, energy_tolerance=.002,
                        order=8, max_rank=32)
    solver = ReuseAdaptiveEN(MPOHamiltonian(terms, 1), obs, controls)
    states = []
    solver.run(initial, end, step, callback=lambda x, rec: states.append((x, rec)))
    times = np.linspace(0, end, 1 + round(end / step))
    generator = (-1j / HBAR) * pyrazine.matrix(terms)
    ref = expm_multiply(generator, pyrazine.dense(initial), start=0, stop=end, num=len(times))
    rows, vertices = [], []
    for x, rec in states:
        t = rec["t"]
        i = int(np.argmin(abs(times - t)))
        if abs(times[i] - t) > 1e-10:
            raise AssertionError("trajectory left the reference grid")
        r = logical_bloch(x, ("XIIII", "YIIII", "ZIIII"))
        rho = spin_density(r)
        dense = pyrazine.dense(x).reshape(2, -1)
        direct = dense @ dense.conj().T / np.linalg.norm(dense)**2
        exact = ref[i].reshape(2, -1)
        reduced = exact @ exact.conj().T
        error = float(np.abs(np.linalg.eigvalsh(rho.numpy() - reduced)).sum() / 2)
        readout = float(np.max(np.abs(rho.numpy() - direct)))
        if readout > 1e-12 or error > rec["bound"] + 1e-10:
            raise AssertionError("readout or propagation disagreement")
        rows.append(dict(fs=t, bloch=r.tolist(), population_s2=float(rho[1, 1].real), tt_readout_max_abs=readout,
                         sparse_trace_distance=error, state_bound=rec["bound"]))
        vertices.append(r)
    if len(vertices) != len(times) - 1:
        raise AssertionError("incomplete trajectory")
    # Fit the interior samples between two TT endpoint references.
    # This is a retrospective interpolation.
    chart = torch.stack([vertices[0], vertices[-1]])
    fits = [fit_chart(chart, r) for r in vertices[1:-1]]
    # Alternating samples for discovery, always including both endpoints.
    training = sorted(set(range(0, len(vertices), 2)) | {len(vertices) - 1})
    held_out = [i for i in range(len(vertices)) if i not in training]
    pool = torch.stack([vertices[i] for i in training])
    selected = refine_chart(pool, (0, len(pool) - 1), tolerance=1e-7, max_vertices=len(pool))
    refined = pool[list(selected)]
    refined_fits = [fit_chart(refined, r) for r in vertices]
    errors = [f.trace_distance for f in refined_fits]
    for i, row in enumerate(rows):
        row["refined_distance"] = errors[i]
        row["dephased_distance"] = float(vertices[i][:2].norm() / 2)
        row["held_out"] = i in held_out
    # The fixture's first term acts on the electronic qubit alone.
    h0 = terms[0].coefficient * terms[0].operators[0]
    midpoint = {}
    for rotating in (False, True):
        for equal_mass in (False, True):
            label = ("rotating" if rotating else "fixed") + ("_gyro" if equal_mass else "_affine")
            distances = []
            for i in held_out:
                estimate = interpolate(vertices, rows, i, h0, rotating=rotating, equal_mass=equal_mass)
                target = spin_density(vertices[i])
                distances.append(float(torch.linalg.eigvalsh(estimate - target).abs().sum() / 2))
            midpoint[label] = dict(distances=distances, maximum=max(distances))
    return dict(modes=4, levels=m, dimension=2*m**4, steps=rows, midpoint=midpoint,
                selected_fs=[rows[training[i]]["fs"] for i in selected],
                held_out_fs=[rows[i]["fs"] for i in held_out],
                initial_held_out_max=max(fits[i-1].trace_distance for i in held_out),
                refined_training_max=max(errors[i] for i in training),
                refined_held_out_max=max(errors[i] for i in held_out),
                max_interior_chart_trace_distance=max(f.trace_distance for f in fits),
                dephased_held_out_max=max(rows[i]["dephased_distance"] for i in held_out),
                max_dual_gap=max(f.dual_gap for f in fits + refined_fits))


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(456)
    return dict(torch=torch.__version__, python=platform.python_version(), arch=platform.machine(),
                threads=torch.get_num_threads(), seed=456, mixtures=mixtures(rng),
                pyrazine=molecular(), pyrazine_phase=molecular(coherent=True),
                logical=[logical(n) for n in (4, 16, 64)],
                reductions=[reductions(rng, n, d) for d in (3, 32) for n in (256, 4096, 65536)])


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
