"""Check the final batch without access to the private course or peer files."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

STAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE / "notebooks/Shared"))
from week_13_review import FOLDER, local_fit, separate


class Week13Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads((FOLDER / "proposals.json").read_bytes())["proposals"]
        cls.results = json.loads((STAGE / "submissions/round-12-results.json").read_bytes())["results"]

    def test_portal_lines_and_official_baselines_match(self):
        lines = (FOLDER / "submissions.txt").read_text(encoding="ascii").splitlines()
        self.assertEqual([r["function"] for r in self.rows], list(range(1, 9)))
        self.assertEqual(lines, [r["portal_input"] for r in self.rows])
        for line, row, actual in zip(lines, self.rows, self.results, strict=True):
            self.assertEqual(len(row["point"]), len(actual["point"]))
            self.assertEqual(line, "-".join(f"{v:.6f}" for v in row["point"]))
            self.assertTrue(all(0 <= v < 1 for v in row["point"]))
            self.assertEqual(row["incumbent_score"], actual["best_after"])
            self.assertEqual(row["official_observations"], actual["observations"])
        self.assertEqual(sum(r["official_observations"] for r in self.rows), 271)

    def test_confirmed_submission_matches_the_final_batch(self):
        confirmation = json.loads((FOLDER / "submission-confirmation.json").read_bytes())
        submitted = confirmation["submission_file"]
        path = STAGE.parent / submitted["path"]
        self.assertEqual(path, FOLDER / "submissions.txt")
        self.assertEqual(sha256(path.read_bytes()).hexdigest(), submitted["sha256"])
        self.assertEqual(confirmation["week"], 13)
        self.assertEqual(confirmation["latest_confirmed_feedback_round"], 12)
        self.assertEqual(confirmation["official_observations"], sum(r["observations"] for r in self.results))
        self.assertEqual(confirmation["remaining_queries_per_function_after_submission"], 0)

    def test_only_noisy_centre_repeats_and_four_peaks_move_one_tick(self):
        self.assertEqual([r["function"] for r in self.rows if r["official_rounds"]], [2])
        self.assertEqual(self.rows[1]["official_rounds"], [10, 11])
        changes = {1: (0, -1), 5: (0, -1), 7: (0, 1), 8: (7, 1)}
        for f, (axis, step) in changes.items():
            row = self.rows[f-1]
            peak = row["alternatives"]["Official best"]
            expected = np.rint(np.array(peak["point"]) * 1_000_000).astype(int)
            expected[axis] += step
            np.testing.assert_array_equal(row["point"], expected / 1_000_000)
            self.assertAlmostEqual(peak["scores"]["Fitted score"], row["incumbent_score"], places=8)
            self.assertLess(row["scores"]["Fitted score"], peak["scores"]["Fitted score"])

    def test_local_improvements_and_record_probabilities(self):
        for row in self.rows:
            f = row["function"]
            benchmark = row["alternatives"]["Official best"]
            if f == 4:
                self.assertLessEqual(np.max(np.abs(np.subtract(row["point"], benchmark["point"]))), .005)
                for model in row["leave_one_out"]:
                    self.assertGreater(row["scores"][model], benchmark["scores"][model])
            elif f == 6:
                self.assertGreater(row["scores"]["Mean score"], benchmark["scores"]["Mean score"])
            elif f in (2, 3):
                scores = row["scores"]
                base = sum(w*scores[k] for k, w in row["decision_weights"].items())
                expected = (4*base + row["above_record"]) / (4 + row["external_draws"])
                self.assertAlmostEqual(expected, scores["Record chance"])
                self.assertGreaterEqual(expected, benchmark["scores"]["Record chance"])

    def test_overlap_is_never_fitted_twice_and_replicates_are_preserved(self):
        own = pd.DataFrame({"x1": [.5, .5], "y": [.7, .8]})
        peer = pd.DataFrame({"x1": [.5, .6, .6], "y": [.9, .1, .5]})
        history = pd.DataFrame({"x1": [.50000001, .7], "y": [.75, .2]})
        samples, draws = separate(own, peer, history, ["x1"])
        self.assertEqual(draws, {(.5,): [.9, .75]})
        np.testing.assert_array_equal(samples["Official"][1], [.7, .8])
        np.testing.assert_allclose(samples["Current cohort"][1], [.3])
        np.testing.assert_array_equal(samples["2024"][0], [[.7]])

    def test_permutation_invariance_and_held_out_error_match_refit(self):
        x = np.random.default_rng(13).uniform(.34, .44, (8, 4))
        y = x.sum(axis=1)
        for gaussian in (True, False):
            model, errors = local_fit(x, y, .035, gaussian)
            other, _ = local_fit(x[1:], y[1:], .035, gaussian)
            np.testing.assert_allclose(model(x), model(x[:, ::-1]), atol=1e-9)
            self.assertAlmostEqual(errors[0], other(x[:1])[0] - y[0], places=8)


if __name__ == "__main__":
    unittest.main()
