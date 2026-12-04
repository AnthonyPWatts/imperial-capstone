"""Frozen official Round 10 observations and common search locations."""
from hashlib import sha256
import json
from itertools import product
from pathlib import Path
import sys

import numpy as np
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[1]
RUNTIME = STAGE.parent / ".runtime/round-10-shape-study"
SHARED = STAGE / "notebooks/Shared"
F1_SHARED = STAGE / "notebooks/Function_1/FunctionSpecificShared"
sys.path[:0] = [str(SHARED), str(F1_SHARED)]

from weekly_peak_review import PORTAL_MAX

FUNCTIONS = (5, 1, 7, 4, 2, 3, 6, 8)
DIMENSIONS = (2, 2, 3, 4, 4, 5, 6, 8)
TOLERANCES = (.005, .03, .004, .03, 100., .035, .08, .01)


def official(function):
    records = [json.loads((STAGE / f"submissions/round-{r:02d}-results.json").read_bytes())
               for r in range(1, 11)]
    hashes = {key.replace(chr(92), "/"): value for key, value in records[-1]["source_sha256"].items()}
    directory = STAGE / f"data/initial_data/function_{function}"
    xp, yp = directory / "initial_inputs.npy", directory / "initial_outputs.npy"
    for path in (xp, yp):
        if sha256(path.read_bytes()).hexdigest() != hashes[path.relative_to(STAGE).as_posix()]:
            raise ValueError(f"Starter hash mismatch: {path.name}")
    x0, y0 = np.load(xp, allow_pickle=False), np.load(yp, allow_pickle=False)
    rows = []
    best = float(np.max(y0))
    for round_id, record in enumerate(records, 1):
        by_function = {row["function"]: row for row in record["results"]}
        if (record["round"] != round_id or len(record["results"]) != 8
                or set(by_function) != set(range(1, 9))):
            raise ValueError(f"Incomplete or duplicated function returns in round {round_id}")
        row = by_function[function]
        expected = max(best, row["output"])
        if (row["initial_observations"] != len(y0) or row["observations"] != len(y0)+round_id
                or row["best_before"] != best or row["best_after"] != expected):
            raise ValueError(f"Inconsistent history for F{function}, round {round_id}")
        rows.append(row)
        best = expected
    x, y = np.vstack([x0, [row["point"] for row in rows]]), np.r_[y0, [row["output"] for row in rows]]
    rounds = np.r_[np.zeros(len(y0), dtype=int), np.arange(1, 11)]
    if (x.shape != (len(y), DIMENSIONS[function - 1]) or not np.isfinite(x).all()
            or not np.isfinite(y).all() or (x < 0).any() or (x >= 1).any()
            or len(y) != rows[-1]["observations"] or y.max() != rows[-1]["best_after"]):
        raise ValueError(f"Invalid Round 10 data for F{function}")
    return x, y, rounds


def challengers(function, x, y):
    """Shared points for final surfaces only. Held-out scores never enter a fit."""
    d, best = x.shape[1], x[np.argmax(y)]
    sampler = qmc.Sobol(d, scramble=True, seed=6010 + function)
    broad = sampler.random_base2(12)
    directions = 2 * broad[:512] - 1
    near = [best + radius * directions for radius in (.01, .05, .2)]
    axes = np.vstack([np.eye(d), -np.eye(d)])
    local_axes = [best + step * axes for step in (.001, .01, .03, .1, .3)]
    corners = list(product((0., PORTAL_MAX), repeat=d))
    points = np.vstack([x, broad, corners, *near, *local_axes])
    return np.unique(np.clip(points, 0, PORTAL_MAX).round(6), axis=0)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
