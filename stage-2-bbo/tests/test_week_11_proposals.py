"""Regression checks for the frozen Week 11 batch and its probability semantics."""
import json
from pathlib import Path
import unittest


STAGE = Path(__file__).resolve().parents[1]
FOLDER = STAGE / "submissions/Week_11"


class Week11ProposalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads((FOLDER/"proposals.json").read_bytes())["proposals"]
        cls.latest = json.loads((STAGE/"submissions/round-10-results.json").read_bytes())["results"]

    def test_eight_portal_lines_match_inputs_weights_and_round_10_records(self):
        lines = (FOLDER/"submissions.txt").read_text(encoding="ascii").splitlines()
        dimensions = (2, 2, 3, 4, 4, 5, 6, 8)
        self.assertEqual([r["function"] for r in self.rows], list(range(1, 9)))
        self.assertEqual(lines, [r["portal_input"] for r in self.rows])
        for line, row, last, dimension in zip(lines, self.rows, self.latest, dimensions, strict=True):
            self.assertEqual(line, "-".join(f"{v:.6f}" for v in row["point"]))
            self.assertEqual(len(row["point"]), dimension)
            self.assertTrue(all(0 <= v < 1 for v in row["point"]))
            self.assertEqual(row["incumbent_score"], last["best_after"])
            self.assertEqual(row["official_observations"], last["observations"])
            self.assertEqual(row["round_6_replay"]["returns"], 4)
            weights = row["weights"]
            self.assertAlmostEqual(sum(weights.values()), 1.)
            self.assertEqual(weights.keys(), row["component_values"].keys())
            self.assertAlmostEqual(row["weighted_value"], sum(w*row["component_values"][k] for k,w in weights.items()))

    def test_empirical_repeat_and_unseen_query_have_distinct_probability_evidence(self):
        for row in self.rows[1:3]:
            prior = row["gp_prior_count"]
            expected = (prior*row["weighted_value"] + row["repeats_above_record"])/(prior+row["pooled_repeats"])
            self.assertAlmostEqual(row["record_probability"], expected)
            low, median, high = row["predictive_q10_median_q90"]
            self.assertLessEqual(low, median)
            self.assertLessEqual(median, high)
        self.assertEqual([row["function"] for row in self.rows if row["official_matching_rounds"]], [2])
        self.assertEqual(self.rows[1]["official_matching_rounds"], [10])
        self.assertEqual(self.rows[1]["pooled_repeats"], 8)

    def test_validation_queries_stay_near_proven_peaks(self):
        for row, margin in [(self.rows[4], 100.), (self.rows[7], .01)]:
            loss = row["incumbent_score"] - row["weighted_value"]
            self.assertGreater(loss, 0.)
            self.assertLess(loss, .51*margin)

    def test_f7_uses_the_verified_hartmann_formula_and_revised_grid_input(self):
        f7 = self.rows[6]
        self.assertEqual(f7["weights"], {"Sign-reversed Hartmann-6": 1.0})
        self.assertEqual(f7["portal_input"], "0.201689-0.150011-0.476874-0.275332-0.311652-0.657301")
        self.assertAlmostEqual(f7["weighted_value"], 3.322368011393155, places=13)
        self.assertGreater(f7["weighted_value"], f7["alternatives"]["Earlier four-source proposal"]["weighted_value"])
        check = f7["formula_check"]
        self.assertEqual(check["starters"]["count"], 30)
        self.assertLessEqual(check["starters"]["max_abs_error"], 1e-14)
        self.assertEqual(check["weekly"]["count"], 10)
        self.assertLessEqual(check["weekly"]["max_abs_error"], 1e-14)


if __name__ == "__main__":
    unittest.main()
