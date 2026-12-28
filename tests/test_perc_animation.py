import unittest

try:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from PIL import Image
except ImportError:
    raise unittest.SkipTest("requires matplotlib and Pillow")

from tempfile import TemporaryDirectory
from pathlib import Path

from tope.quantum.perc.animation import animate


class Playback(unittest.TestCase):
    def test_export(self):
        def trajectory():
            r = [[0, 0, 0], [1, 0, 0]]
            for step in range(3):
                r[1][2] = step
                yield r, None, -1., [[0, 0, 1], [0, 0, -1]]

        movie = animate([1, 1], trajectory(), dt_fs=.5, bonds=[(0, 1)], forces=True)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.gif"
            movie.save(str(path), writer="pillow", fps=10)
            with Image.open(path) as gif:
                self.assertEqual(gif.n_frames, 3)
        plt.close("all")

    def test_invalid(self):
        frame = ([[0, 0, 0]], None, 1., None)
        for frames, bonds in [([], []), ([frame], [(0, 1)]),
                              ([([[0, 0, float("nan")]], None, 1., None)], [])]:
            with self.assertRaises(ValueError):
                animate([1], frames, dt_fs=1, bonds=bonds)
