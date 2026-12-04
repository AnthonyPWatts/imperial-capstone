"""Check published reference points and the fixed/held-out identity decisions."""
import unittest

import numpy as np

from benchmark_screen import audit, branin, catalog, goldstein_price, mapped_points, powell, shekel


class BenchmarkTests(unittest.TestCase):
    def test_reference_landmarks(self):
        self.assertAlmostEqual(branin(np.array([[np.pi, 2.275]]))[0], .39788735772973816)
        self.assertAlmostEqual(goldstein_price(np.array([[0., -1.]]))[0], 3.)
        self.assertAlmostEqual(powell(np.zeros((1, 4)))[0], 0.)
        self.assertAlmostEqual(shekel(np.full((1, 4), 4.), 5)[0], -10.153195850979039)

    def test_mapped_signed_match_and_calibration_require_every_weekly_row(self):
        x = np.random.default_rng(21).random((18, 2))
        rounds = np.r_[np.zeros(8, dtype=int), np.arange(1, 11)]
        benchmark = next(b for b in catalog(2) if b.name == "Branin")
        fields = [(benchmark.name, mapping, benchmark.evaluate(points))
                  for mapping, points in mapped_points(x, benchmark, 2)]
        v = branin(np.column_stack((15*x[:, 1]-5, 15*x[:, 0])))
        recovered = audit(fields, -v, rounds)
        self.assertEqual([(hit["mapping"], hit["output"]) for hit in recovered["fixed_matches"]],
                         [("reference box axes 21", "-f")])
        target = 1.5 - .75*v
        calibrated = audit(fields, target, rounds)
        self.assertFalse(calibrated["fixed_matches"])
        self.assertAlmostEqual(calibrated["affine_matches"][0]["slope"], -.75)
        target[-1] += 1e-5
        self.assertFalse(audit(fields, target, rounds)["affine_matches"])


if __name__ == "__main__":
    unittest.main()

