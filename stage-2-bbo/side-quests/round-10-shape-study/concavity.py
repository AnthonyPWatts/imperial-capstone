"""Find the smallest uniform score corrections consistent with a concave response at sampled points."""
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from threadpoolctl import threadpool_limits

from study_data import RUNTIME, official, write_json
from transfer_check import external


def testable_inputs(x):
    """Count rows that can be written as a convex combination of other input rows."""
    points, counts = np.unique(x, axis=0, return_counts=True)
    centred = points - points.mean(axis=0)
    rank = np.linalg.matrix_rank(centred)
    if rank == 0:
        return len(x) if len(x) > 1 else 0
    _, _, directions = np.linalg.svd(centred, full_matrices=False)
    projected = centred @ directions[:rank].T
    if rank == 1:
        vertices = [projected.argmin(), projected.argmax()]
    else:
        vertices = ConvexHull(projected).vertices
    return int(len(x) - np.sum(counts[vertices] == 1))


def concavity_allowance(x, y):
    """Maximise the height of convex combinations vertically above each measured input."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    design = np.vstack([np.ones(len(x)), x.T])
    # Normalise the objective so the solver uses comparable tolerances across functions.
    scale = max(float(np.ptp(y)), 1e-12)
    centred = (y - np.mean(y))/scale
    deficits = np.zeros(len(x))
    max_position_error = max_duality_gap = 0.
    for i in range(len(x)):
        target = design[:, i]
        fit = linprog(-centred, A_eq=design, b_eq=target, bounds=(0, None),
                      method="highs", options={"primal_feasibility_tolerance": 1e-9,
                                               "dual_feasibility_tolerance": 1e-9})
        if not fit.success:
            raise ValueError(f"Concave envelope failed at observation {i}: {fit.message}")
        weights = fit.x
        residual = np.max(np.abs(design@weights - target))
        # A shifted dual plane dominates every normalised input height, even with rounding.
        plane = -fit.eqlin.marginals
        intercept_slack = max(0., float(np.max(centred - plane@design)))
        upper = float(plane@target + intercept_slack)
        chord = float(weights@centred)
        max_position_error = max(max_position_error, residual)
        max_duality_gap = max(max_duality_gap, max(0., upper-chord)*scale)
        deficits[i] = max(0., chord-centred[i])*scale
    if max_position_error > 1e-8 or max_duality_gap > 5e-8*scale:
        raise ValueError("Concavity witness or dual bound exceeded the numerical tolerance")
    i = int(np.argmax(deficits))
    return dict(n=len(y), testable_inputs=testable_inputs(x), correction=deficits[i]/2,
                largest_deficit=deficits[i], position_residual=float(max_position_error),
                score_duality_gap=float(max_duality_gap))


def main():
    results = []
    for f in range(1, 9):
        x, y, _ = official(f)
        _, by_source, archive, columns = external(f)
        xa, ya = archive[columns].to_numpy(), archive.y.to_numpy()
        scopes = [("official", x, y), ("archive", xa, ya),
                  ("combined", np.vstack([x, xa]), np.r_[y, ya])]
        if f in (4, 6):
            for source, group in by_source.groupby("source"):
                separate = group.groupby("coordinate_key")[columns + ["y"]].median()
                coords, scores = separate[columns].to_numpy(), separate.y.to_numpy()
                scopes.extend([(source, coords, scores),
                               (f"official + {source}", np.vstack([x, coords]), np.r_[y, scores])])
        for scope, xx, yy in scopes:
            results.append(dict(function=f, scope=scope, **concavity_allowance(xx, yy)))
        print(f"F{f} complete", flush=True)
    write_json(RUNTIME/"uncertainty/concavity.json", results)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
