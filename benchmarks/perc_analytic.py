"""H2 analytical force checks against independently displaced CPU energies."""
import argparse
import json
from time import perf_counter

import torch

from benchmarks.perc_gpu import energy
from tope.quantum.perc.execution import Execution, available_devices
from tope.quantum.perc.gradients import device_rhf_forces, device_tree_forces
from tope.quantum.perc.integrals import molecular_rhf


def coordinates(distance):
    return [[0., 0., 0.], [0., 0., distance]]


def benchmark(devices, distance=1.4, step=1e-4):
    results = {"torch": torch.__version__, "distance_bohr": distance, "step_bohr": step}
    for name, solver, reference in (
        ("tree", device_tree_forces, lambda d: energy(d, None)),
        ("rhf", device_rhf_forces, lambda d: float(molecular_rhf([1, 1], coordinates(d)).energy)),
    ):
        e = reference(distance)
        f = (reference(distance-step) - reference(distance+step))/(2*step)
        rows = results[name] = {"cpu_reference_Ha": e, "cpu_fd_Ha_bohr": f}
        for device in devices:
            if device not in available_devices():
                rows[device] = "unavailable"
                continue
            run = Execution(device)
            run.synchronize()
            start = perf_counter()
            value, forces = solver([1, 1], coordinates(distance), run)
            run.synchronize()
            elapsed = perf_counter()-start
            computed = float(value if name == "tree" else value.energy)
            force = float(forces[1, 2])
            rows[device] = dict(energy_Ha=computed, force_z2_Ha_bohr=force,
                                energy_error_Ha=abs(computed-e), force_error_Ha_bohr=abs(force-f),
                                net_force_Ha_bohr=float(forces.sum(0).norm()), seconds=elapsed)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", choices=["cpu", "mps", "cuda"],
                        default=["cpu", "mps", "cuda"])
    print(json.dumps(benchmark(parser.parse_args().devices), indent=2, allow_nan=False))
