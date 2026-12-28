from pathlib import Path
import tempfile
import unittest

import numpy as np

from tope.quantum.perc.volume import density, export_volume, spectral_fields, transport


class Volumes(unittest.TestCase):
    def test_density(self):
        self.assertAlmostEqual(density(np.array([1, 1j]), [[1, 1j], [-1j, 1]]), 0)
        with self.assertRaises(ValueError):
            density(np.ones(2), [[1, 2], [0, 1]])

    def test_transport(self):
        a = np.eye(8, 2)
        b = a @ np.array([[0, 1j], [1, 0]])
        c = np.array([1., 2.])
        aligned, weights = transport(a, b, b.T.conj() @ a @ c)
        np.testing.assert_allclose(aligned, a)
        np.testing.assert_allclose(weights, c)
        fields = list(spectral_fields([(a, c), (b, b.T.conj() @ a @ c)], (2, 2, 2)))
        np.testing.assert_allclose(*fields)
        with self.assertRaises(ValueError):
            transport(a, np.roll(a, 2, axis=0), c)

    def test_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'clip.html'
            args = dict(origin=[0]*3, spacing=[1]*3, dt_fs=.5)
            frames = [([[0, 0, 0]], None, 0, None)] * 2
            grids = np.ones((2, 5, 4, 3))
            export_volume(path, [1], frames, grids, **args)
            self.assertIn('"size": [5, 4, 3]', path.read_text())
            with self.assertRaises(ValueError):
                export_volume(path, [1], frames, grids[:1], **args)
