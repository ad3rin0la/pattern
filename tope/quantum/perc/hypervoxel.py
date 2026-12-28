"""Adaptive playback codec and native PERC closed-shell density sampling."""
import base64

import numpy as np

from .animation import _array
from .volume import density, export_volume

BOHR = 0.529177210903  # angstrom


def encode(grid, tolerance):
    """Encode a uint8 xyz grid. Split longest axis, ties favor x then y."""
    if not isinstance(tolerance, (int, np.integer)) or not 0 <= tolerance <= 127:
        raise ValueError("tolerance must be an integer in [0, 127]")
    if grid.dtype != np.uint8 or grid.ndim != 3 or not grid.size:
        raise ValueError("expected a nonempty 3D byte grid")

    def block(a):
        low, high = int(a.min()), int(a.max())
        if high - low <= 2 * int(tolerance):
            return bytes((0, (low + high) // 2))
        if a.size > 16:
            axis = int(np.argmax(a.shape))
            left, right = np.split(a, [a.shape[axis] // 2], axis)
            pair = block(left) + block(right)
            if len(pair) < a.size:
                return b'\x01' + pair
        return b'\x02' + a.tobytes(order='F')

    tree = block(grid)
    raw = grid.tobytes(order='F')
    payload = tree if len(tree) < len(raw) else raw
    return base64.b64encode(payload).decode('ascii')


def sample_density(points, centers, aos, matrix):
    """Use native Cartesian GaussianAO weights, coordinates in bohr."""
    values = []
    for ao in aos:
        delta = points - centers[ao.atom]
        radius2 = np.sum(delta**2, axis=-1)
        radial = sum(w * np.exp(-a * radius2)
                     for a, w in zip(ao.exponents, ao.weights))
        values.append(np.prod(delta ** ao.angular, axis=-1) * radial)
    return density(np.stack(values, axis=-1), matrix) / BOHR**3


def rhf_grid(z, positions, *, origin, spacing, shape, charge=0, scf_options=None):
    """Solve one native RHF frame. Input angstroms, output electrons/Å³."""
    from .integrals import molecular_integrals
    from .electronic import rhf

    centers = _array(positions) / BOHR
    ints = molecular_integrals(z, centers, charge=charge)
    result = rhf(ints.core, ints.eri, ints.overlap, ints.electrons,
                 constant=ints.constant, **(scf_options or {}))
    matrix = _array(result.density)
    axes = [(o + h * np.arange(n)) / BOHR
            for o, h, n in zip(origin, spacing, shape, strict=True)]
    out = np.empty(shape)
    if out.ndim != 3 or min(shape) < 2:
        raise ValueError("expected three grid sizes >= 2")
    y, z_grid = np.meshgrid(*axes[1:], indexing='ij')
    for i, x in enumerate(axes[0]):
        points = np.stack((np.full_like(y, x), y, z_grid), axis=-1)
        out[i] = sample_density(points, centers, ints.aos, matrix)
    return out


def export_rhf(path, z, trajectory, *, origin, spacing, shape, dt_fs,
               charge=0, scf_options=None, fps=24, tolerance=0):
    """Compute a density per PERCMLIP geometry and export a WebGL clip."""
    numbers = _array(z)
    if numbers.ndim != 1 or not np.all((numbers >= 1) & (numbers <= 118)
                                       & (numbers == numbers.round())):
        raise ValueError("invalid atomic numbers")
    frames, fields = [], []
    for positions, _, _, _ in trajectory:
        r = _array(positions)
        fields.append(rhf_grid(numbers.astype(int), r, origin=origin,
                               spacing=spacing, shape=shape, charge=charge,
                               scf_options=scf_options))
        frames.append((r, None, None, None))
    export_volume(path, numbers, frames, fields, origin=origin, spacing=spacing,
                  dt_fs=dt_fs, fps=fps, tolerance=tolerance)
