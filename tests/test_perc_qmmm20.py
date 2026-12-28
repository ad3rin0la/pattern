import runpy
import unittest
from pathlib import Path

suite = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmarks/qmmm20/score.py"))
score = suite["score"]


class TestQMMM20(unittest.TestCase):
    def test_catalog(self):
        cases = suite["catalog"]()
        self.assertEqual([c["id"] for c in cases], [f"{i:02}" for i in range(1, 21)])
        self.assertEqual([c["id"] for c in cases if c["flagship"] == "yes"],
                         ["07", "08", "13", "14", "18"])
        for c in cases:
            unit = suite["GOALS"][c["metric"]][0]
            self.assertTrue(score(dict(id=c["id"], unit=unit, prediction=[0]*3,
                                       reference=[0]*3))["advanced"])

    def test_switch(self):
        row = dict(id="07", unit="kcal/mol/A", prediction=[.03, .04, 0], reference=[0]*3)
        result = score(row)
        self.assertAlmostEqual(result["error"], .05)
        self.assertTrue(result["initial"])
        self.assertFalse(result["advanced"])
        for change in (dict(unit="A"), dict(reference=[0]), dict(id="21"),
                       dict(reference=[0, 0, float("nan")]), dict(seconds=[1, 0])):
            with self.assertRaises(ValueError):
                score({**row, **change})

    def test_diagnostics(self):
        result = score(dict(id="18", unit="kcal/mol", prediction=[1, 3], reference=[1, 1],
                            residuals=[4, 1], seconds=[8, 2], qm_atoms=[60, 20],
                            spectrum=[1, 3, 2], rank=1, innovation=[1, .1], epsilon=.1))
        for key, expected in dict(error=1, contraction=.25, compression=3,
                                  time_ratio=4, tail_squared=5, new_rank=1).items():
            self.assertEqual(result[key], expected)
