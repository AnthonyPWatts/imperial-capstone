"""Compare fixed surface hypotheses on chronological and spatially blocked holdouts."""
import argparse
from collections import Counter
import os
from time import perf_counter
import warnings

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from shape_models import model_bank
from study_data import FUNCTIONS, RUNTIME, challengers, official, write_json


def benchmark(function, bank=model_bank, output="classical"):
    start = perf_counter()
    x, y, rounds = official(function)
    directory = RUNTIME / output / f"f{function}"
    directory.mkdir(parents=True, exist_ok=True)
    points = challengers(function, x, y)
    predictions, fits, failures = [], [], []
    names, families, surfaces = [], [], []
    # Cluster geometry at portal precision so identical inputs stay together.
    blocks = KMeans(n_clusters=4, n_init=20, random_state=281).fit_predict(x.round(6))
    splits = [("replay", cutoff, rounds <= cutoff, rounds > cutoff) for cutoff in range(10)]
    splits.extend(("spatial", block, blocks != block, blocks == block) for block in range(4))
    splits.append(("full", 10, np.ones(len(y), dtype=bool), None))
    for protocol, fold, train, test in splits:
        query = points if test is None else x[test]
        for name, (family, model) in bank(function).items():
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model.fit(x[train], y[train])
                    values = np.asarray(model.predict(query), dtype=float).ravel()
                if len(values) != len(query) or not np.isfinite(values).all():
                    raise ValueError("Incomplete or non-finite predictions")
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
                failures.append(dict(model=name, protocol=protocol, fold=fold, error=str(error)))
                continue
            warning_counts = Counter(w.category.__name__ for w in caught)
            if not getattr(model, "converged", True):
                warning_counts["optimiser did not report convergence"] += 1
            fits.append(dict(model=name, family=family, protocol=protocol, fold=fold,
                             rows=int(train.sum()), warnings=dict(warning_counts)))
            if test is None:
                names.append(name)
                families.append(family)
                surfaces.append(values)
            else:
                for idx, value in zip(np.flatnonzero(test), values):
                    predictions.append((function, name, family, protocol, fold, int(idx),
                                        int(rounds[idx]), y[idx], value))
    table = pd.DataFrame(predictions, columns=[
        "function","model","family","protocol","cutoff","row","round","actual","predicted"])
    table.to_csv(directory / "predictions.csv", index=False)
    np.savez_compressed(directory / "surfaces.npz", points=points, models=names,
                        families=families, scores=np.stack(surfaces))
    write_json(directory / "audit.json", dict(function=function, fits=fits, failures=failures,
                                               seconds=perf_counter()-start))
    print(f"F{function}: {len(fits)} fits, {len(failures)} unavailable, {len(names)} full surfaces, "
          f"{perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--functions", type=int, nargs="+", choices=range(1,9), default=FUNCTIONS)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for function in args.functions:
            benchmark(function)
