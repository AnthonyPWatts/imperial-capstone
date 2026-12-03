
import json
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
sys.path[:0] = [str(NOTEBOOKS / "Shared"), str(NOTEBOOKS / "Function_1/FunctionSpecificShared")]

from cohort_advisory_bo import WEIGHTS, advisory_groups, load_data, rerank, residuals


class CohortAdvisoryTests(unittest.TestCase):
    def test_week_10_advice_still_loads_its_snapshot_after_a_later_return(self):
        with TemporaryDirectory() as directory:
            stage = Path(directory)
            for function, dimensions in ((1, 2), (5, 4)):
                with self.subTest(function=function):
                    week = stage / f"notebooks/Function_{function}/Week_10"
                    official = week / "official" if function == 1 else week
                    accumulated = stage / f"data/accumulated/function_{function}"
                    pool = stage / "data/cohort/2026-11-25"
                    archive = stage / "data/historical-cohort/2024"
                    for folder in (official, accumulated, pool / f"function_{function}", archive):
                        folder.mkdir(parents=True, exist_ok=True)

                    axes = ",".join(f"x{i + 1}" for i in range(dimensions))
                    point = ",".join(["0.5"] * dimensions)
                    snapshot = f"observation_id,source_round,{axes},y\nround-09,9,{point},1\n".encode()
                    later = f"round-10,10,{point},2\n".encode()
                    (official / "observations.csv").write_bytes(snapshot)
                    (accumulated / "observations.csv").write_bytes(snapshot + later)
                    (pool / f"function_{function}/observations.csv").write_bytes(snapshot)
                    (archive / f"function_{function}.csv").write_bytes(snapshot)
                    digest = sha256(snapshot).hexdigest()
                    (pool / "dataset-audit.json").write_text(json.dumps({
                        "summary": [{"function": function, "official_sha256": digest, "sha256": digest}],
                        "intake_date": "2026-11-25",
                    }))
                    (archive / "intake-audit.json").write_text(json.dumps({
                        "functions": {str(function): {"sha256": digest}}, "commit": "test",
                    }))

                    owner, *_ = load_data(stage, function)
                    self.assertEqual(owner.observation_id.tolist(), ["round-09"])

    def test_external_views_exclude_all_official_coordinates_and_each_other(self):
        owner = pd.DataFrame({"x1": [.1, .2], "y": [8., 9.]})
        current = pd.DataFrame({"x1": [.1000001, .3, .3], "y": [50., 2., 6.]})
        archive = pd.DataFrame({"x1": [.2, .3, .4], "y": [99., -100., 7.]})
        current_used, archive_used = advisory_groups(owner, current, archive, ["x1"])
        self.assertEqual(current_used.x1.tolist(), [.3])
        self.assertEqual(current_used.y.tolist(), [4.])
        self.assertEqual(current_used.repeat_variance.tolist(), [8.])
        self.assertEqual(current_used.evaluations.tolist(), [2])
        self.assertEqual(archive_used.x1.tolist(), [.4])

    def test_advisory_limits_keep_weak_owner_candidate_from_leapfrogging(self):
        ei = np.array([1., .98, .49])
        changes = np.array([[-100., -100.], [100., 100.], [1e12, 1e12]])
        advisory = rerank(ei, changes, WEIGHTS["10% each"])
        np.testing.assert_allclose(advisory, [.6, .984, .592])
        self.assertEqual(np.argmax(advisory), 1)
        np.testing.assert_allclose(rerank(ei, changes, WEIGHTS["Official only"]), ei)

    def test_unsupported_layers_supply_zero_residual(self):
        points = np.array([[.1, .2], [.3, .4]])
        np.testing.assert_array_equal(residuals([None, None], points), np.zeros((2, 2)))


if __name__ == "__main__":
    unittest.main()
