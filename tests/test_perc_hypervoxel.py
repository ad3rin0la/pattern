import base64
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from tope.quantum.perc.hypervoxel import BOHR, encode, export_rhf, rhf_grid, sample_density
from tope.quantum.perc.volume import _HTML


class Hypervoxels(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'), 'requires Node for viewer decoder')
    def test_decoder(self):
        decoder = _HTML[_HTML.index('function unpack'): _HTML.index('function draw')]
        rng = np.random.default_rng(17)
        a = rng.integers(0, 256, (17, 21, 9), dtype=np.uint8)
        sparse = a.copy()
        sparse[:14] %= 5
        for g, tol in [(a, 0), (sparse, 0), (sparse, 2), (a*0, 0)]:
            payload = encode(g, tol)
            size = len(base64.b64decode(payload))
            self.assertLessEqual(size, g.size)
            if tol:
                self.assertLess(size, g.size // 2)
            js = decoder + f"process.stdout.write(unpack(Buffer.from('{payload}', 'base64'), {json.dumps(g.shape)}))"
            raw = subprocess.check_output(['node', '-e', js])
            recovered = np.frombuffer(raw, dtype=np.uint8).reshape(g.shape, order='F')
            self.assertLessEqual(np.abs(g.astype(int)-recovered).max(), tol)

    def test_p_orbital(self):
        ao = SimpleNamespace(atom=0, angular=(1, 0, 0), weights=(2.,), exponents=(.5,))
        points = np.array([[1., 0., 0.], [0., 1., 0.]])
        rho = sample_density(points, np.zeros((1, 3)), [ao], [[2.]])
        np.testing.assert_allclose(rho, [8 / np.e / BOHR**3, 0.])

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'requires native PyTorch solver')
    def test_hydrogen(self):
        grid = dict(origin=[-4.]*3, spacing=[.125]*3, shape=(65,)*3)
        r = np.array([[-.37, 0., 0.], [.37, 0., 0.]])
        rho = rhf_grid([1, 1], r, **grid)
        self.assertAlmostEqual(rho.sum() * .125**3, 2., delta=.005)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'h2.html'
            frames = [(p, None, None, None) for p in (r, 1.1*r)]
            export_rhf(path, [1, 1], frames, dt_fs=.5, **grid)
            clip = json.loads(path.read_text().split('const d=')[1].split(', canvas=')[0])
            self.assertNotEqual(*clip['data'])
