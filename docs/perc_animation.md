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
