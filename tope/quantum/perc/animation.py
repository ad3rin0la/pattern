"""Interactive Cartesian playback for finite PERCMLIP trajectories.

Install matplotlib and Pillow for playback and GIF export. Frames are buffered
in host memory. Use itertools.islice for long trajectories.
"""
import numpy as np


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().double().numpy()
    return np.array(value, dtype=float, copy=True)


def animate(z, trajectory, *, dt_fs, bonds=(), fps=24, forces=False):
    """Return a Matplotlib FuncAnimation. Keep it alive until show() returns.

    dt_fs is the interval between supplied frames starting at time zero.
    Bonds are fixed zero-based pairs. Force arrows share a global visual scale.
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    if not (np.isfinite([dt_fs, fps]).all() and dt_fs > 0 and fps > 0):
        raise ValueError("dt_fs and fps must be finite and positive")
    z = _array(z)
    if (z.ndim != 1 or not z.size or not np.all((z >= 1) & (z <= 118))
            or np.any(z != np.floor(z))):
        raise ValueError("expected a vector of atomic numbers")
    edges = list(bonds)
    for i, j in edges:
        if i == j or any(isinstance(k, bool) or not isinstance(k, (int, np.integer))
                         or not 0 <= k < len(z) for k in (i, j)):
            raise ValueError("invalid bond indices")

    frames = []
    for pos, _, energy, force in trajectory:
        r = _array(pos)
        f = _array(force) if forces else None
        e = _array(energy).item()
        for a in (r, f):
            if a is not None and (a.shape != (len(z), 3) or not np.isfinite(a).all()):
                raise ValueError("expected finite (atoms, 3) coordinates or forces")
        if not np.isfinite(e):
            raise ValueError("nonfinite potential energy")
        frames.append((r, e, f))
    if not frames:
        raise ValueError("empty trajectory")

    lo = np.min([r.min(0) for r, _, _ in frames], axis=0)
    hi = np.max([r.max(0) for r, _, _ in frames], axis=0)
    span = max(1., (hi - lo).max())
    scale = 0.
    if forces:
        peak = max(np.linalg.norm(f, axis=1).max() for _, _, f in frames)
        if peak:
            scale = 0.15 * span / peak

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(projection="3d")
    ax.set_box_aspect((1, 1, 1))
    for axis, mid in zip("xyz", (hi + lo) / 2):
        getattr(ax, f"set_{axis}lim")(mid - .8 * span, mid + .8 * span)
        getattr(ax, f"set_{axis}label")(axis + " (Å)")
    palette = {1: "white", 6: "#394659", 7: "#3978db", 8: "#e34b42",
               15: "orange", 16: "gold", 26: "sienna", 30: "#9288cc"}
    colors = [palette.get(n, "teal") for n in z]
    artists = []

    def draw(index):
        for artist in artists:
            artist.remove()
        artists.clear()
        r, e, f = frames[index]
        for i, j in edges:
            artists.extend(ax.plot(*r[[i, j]].T, color="slategray", lw=3))
        artists.append(ax.scatter(*r.T, c=colors, edgecolors="#29374a",
                                  s=np.where(z == 1, 90, 230)))
        if scale:
            artists.append(ax.quiver(*r.T, *f.T, length=scale, color="#008779"))
        ax.set_title(f"PERC   ·   {index * dt_fs:.3f} fs   ·   V = {e:.6f} eV")
        return artists

    return FuncAnimation(fig, draw, frames=len(frames), interval=1000 / fps,
                         cache_frame_data=False)
