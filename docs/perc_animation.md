# PERC molecular playback

Install matplotlib and Pillow. With a configured PERCMLIP model and its usual
trajectory inputs, run the following in a Python session with a GUI backend.

```python
from tope.quantum.perc.animation import animate
import matplotlib.pyplot as plt

frames = model.trajectory(z, positions, velocities, masses, dt=0.5, steps=100)
movie = animate(z, frames, dt_fs=0.5, forces=True, fps=24)
movie.save("trajectory.gif", writer="pillow", fps=24)
plt.show()
```

Drag to rotate during playback. For water ordered O,H,H pass
`bonds=[(0, 1), (0, 2)]`. Fixed bonds are display guides and do not track reactions.
Green arrows scale relative to the largest force in the clip. Coordinates are
in angstroms and potential energies in eV. The viewer buffers all supplied
frames and uses a fixed cubic viewport. For every tenth step use
`itertools.islice(frames, 0, None, 10)` and multiply dt_fs by ten.
Playback displays calculated Cartesian frames without interpolation or
electronic field reconstruction.

## Electronic density playback in WebGL 2

Use the separate volume viewer for finite clips on a common Cartesian grid.
This runnable synthetic example illustrates the input convention.

```python
import numpy as np
from tope.quantum.perc.volume import density, export_volume

xyz = np.moveaxis(np.indices((32, 32, 32)), 0, -1) * .2 - 3.1
frames, fields = [], []
for x in np.linspace(-1, 1, 12):
    center = np.array([x, 0., 0.])
    frames.append((center[None], None, None, None))
    phi = np.exp(-np.sum((xyz-center)**2, axis=-1, keepdims=True)/2) / np.pi**.75
    fields.append(density(phi, np.eye(1)))
export_volume("density.html", [1], frames, fields, origin=[-3.1]*3,
              spacing=[.2]*3, dt_fs=.5, fps=8)
```

Open the HTML locally. Drag to rotate, pause to scrub, and adjust opacity.
The fragment shader ray marches through a 3D texture. Canvas draws atoms
on top regardless of density occlusion. The viewer buffers time × x × y × z
samples, quantizes to 8 bits against the clip maximum and embeds every frame.
Use the original arrays for quantitative analysis. Grids must contain all
atoms, with origin at the first sample and spacing in angstroms.

For real data provide matching PERCMLIP frames and orbital samples plus
spin-summed one-particle matrices in the same basis. MLIP alone supplies
no density. Convert tensor inputs to host NumPy arrays before contraction.
For precomputed orthonormal scalar modes pass
`spectral_fields(history, (nx, ny, nz))` as fields. Each history entry holds
a (grid points, rank) matrix in C flattening order and rank amplitudes.
SVD alignment carries the preceding frame's basis forward and transforms
amplitudes inversely, preserving the field. Restart with a new history
after rank changes or lost overlap. This is basis transport for visualization,
not electronic time propagation.

## Native electronic solver and adaptive compression

With PERC's PyTorch and SciPy dependencies installed, this example solves
two H₂ geometries and writes a standalone density animation.

```python
from tope.quantum.perc.hypervoxel import export_rhf

frames = [([[-d/2, 0, 0], [d/2, 0, 0]], None, None, None)
          for d in (.74, .82)]
export_rhf("h2.html", [1, 1], frames, origin=[-4]*3, spacing=[.125]*3,
           shape=(65, 65, 65), dt_fs=.5, fps=2, tolerance=0)
```

Substitute a fresh model.trajectory iterator for frames. Only Cartesian
positions are used. Each frame gets an independent native closed-shell
RHF/STO-3G solve using the whole supplied molecule (default 24 AO limit).
No MM embedding or force feedback is applied. SCF failures propagate.
Use rhf_grid for floating-point samples in electrons per cubic angstrom.
Check electron count by integrating over a sufficiently large fine grid.

Both export_volume and export_rhf adaptively bisect the longest spatial
axis per time slice. A block is constant if its byte range is at most
twice the integer tolerance (0–127). Otherwise it subdivides or uses raw
samples when cheaper. Zero preserves the existing 8-bit samples exactly.
For peak density P the maximum sample error including quantization is
(tolerance + 0.5) P / 255 up to floating-point roundoff. This excludes
solver, grid and rendering errors. The codec reduces exported payload size.
The exporter still buffers dense fields and the browser expands the current
frame for GPU upload. No temporal compression is applied.
