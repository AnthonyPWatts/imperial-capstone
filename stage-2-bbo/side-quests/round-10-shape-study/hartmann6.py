"""Fixed, sign-reversed Hartmann-6 benchmark used for the F7 score."""
from itertools import product

import numpy as np


# Unscaled hart6 coefficients from the scikit-optimize benchmark reference.
REFERENCE = "https://scikit-optimize.readthedocs.io/en/stable/_modules/skopt/benchmarks.html#hart6"
WEIGHTS = np.array([1.0, 1.2, 3.0, 3.2])
PRECISIONS = np.array([
    [10, 3, 17, 3.5, 1.7, 8],
    [0.05, 10, 17, 0.1, 8, 14],
    [3, 3.5, 1.7, 10, 17, 8],
    [17, 8, 0.05, 10, 0.1, 14],
])
CENTRES = 1e-4 * np.array([
    [1312, 1696, 5569, 124, 8283, 5886],
    [2329, 4135, 8307, 3736, 1004, 9991],
    [2348, 1451, 3522, 2883, 3047, 6650],
    [4047, 8828, 8732, 5743, 1091, 381],
])


def score(points):
    """Evaluate the positive four-term sum at one or more six-dimensional inputs."""
    x = np.asarray(points, dtype=float)
    if x.shape[-1:] != (6,):
        raise ValueError("Hartmann-6 inputs must have six coordinates")
    distance = (PRECISIONS * (x[..., None, :] - CENTRES)**2).sum(axis=-1)
    return (WEIGHTS * np.exp(-distance)).sum(axis=-1)


def portal_peak():
    """Compare adjacent portal ticks around the published continuous optimum."""
    published_ticks = np.array([201690, 150010, 476874, 275332, 311652, 657300])
    offsets = np.array(list(product(range(-2, 3), repeat=6)))
    candidates = (published_ticks + offsets) / 1_000_000
    return candidates[np.argmax(score(candidates))]


def check_official(x, y, rounds):
    errors = np.abs(score(x) - y)
    if not np.all(errors <= 1e-12):
        raise ValueError("The fixed Hartmann-6 formula disagrees with an official F7 score")
    groups = {}
    for name, mask in (("starters", rounds == 0), ("weekly", rounds > 0)):
        subset = errors[mask]
        groups[name] = dict(count=len(subset), identical=int(np.count_nonzero(subset == 0)),
                            max_abs_error=float(subset.max()), mean_abs_error=float(subset.mean()))
    return groups
