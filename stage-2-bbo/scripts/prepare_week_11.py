"""Prepare eight Week 11 inputs from the frozen Round 10 shape study."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from typing import Callable

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

STAGE = Path(__file__).resolve().parents[1]
STUDY = STAGE / "side-quests/round-10-shape-study"
sys.path.insert(0, str(STUDY))

from f1_sources import SignedSources, grid_maximum
from f4_radial import RippleBowl
from f5_power_sums import certificate, fit, matrix
from f6_slopes import AxisPeak
import hartmann6
from peak_uncertainty import ResidualGP
from regional_shapes import Bowl
from return_noise import ResponseGP
from shape_models import Basis
from study_data import DIMENSIONS, PORTAL_MAX, TOLERANCES, challengers, official, write_json
from transfer_check import external


@dataclass
class Component:
    name: str
    weight: float
    evaluate: Callable[[np.ndarray], np.ndarray]


def weighted(parts, points):
    if not np.isclose(sum(p.weight for p in parts), 1) or any(p.weight <= 0 for p in parts):
        raise ValueError("Decision weights must be positive and sum to one")
    values = sum(p.weight * p.evaluate(points) for p in parts)
    if not np.isfinite(values).all():
        raise ValueError("A candidate received a non-finite forecast")
    return values


def legal(points):
    return np.clip(points, 0, PORTAL_MAX).round(6)


def search(parts, pool):
    """Score legal challengers, refine spread-out starts, then rescore on the portal grid."""
    points = np.unique(legal(pool), axis=0)
    scores = np.concatenate([weighted(parts, z) for z in np.array_split(points, (len(points)+511)//512)])
    starts, refined = [], []
    bounds = [(0., PORTAL_MAX)] * points.shape[1]
    for i in np.argsort(-scores, kind="stable"):
        point = points[i]
        if any(np.linalg.norm(point - other) < .025 for other in starts):
            continue
        starts.append(point)
        sol = minimize(lambda z: -weighted(parts, z[None])[0], point, method="L-BFGS-B", bounds=bounds)
        if np.isfinite(sol.x).all():
            refined.append(legal(sol.x))
        if len(starts) == 12:
            break
    finalists = np.vstack([points[scores.argmax()], *refined])
    return finalists[weighted(parts, finalists).argmax()]


def noisy_models(f, evidence, xx, yy, best):
    shortlist = evidence["return_noise"][f-2]["shortlist"]
    if f == 2:
        axis_block = evidence["return_noise"][0]["axis_block"]["models"]
        specs = [(next(m for m in shortlist if m["geometry"] == "x1"), .50),
                 (next(m for m in axis_block if m["geometry"] == "additive"), .40),
                 (next(m for m in shortlist if m["geometry"] == "joint"), .10)]
    else:
        specs = [(next(m for m in shortlist if (m["geometry"], m["link"]) == key), weight)
                 for key, weight in [(("additive", "raw"), .50), (("additive", "negative square"), .40),
                                      (("joint", "negative square"), .10)]]
    models, parts = [], []
    for spec, weight in specs:
        model = ResponseGP(spec["geometry"], spec.get("link", "raw"), spec["length"], spec["noise"]).fit(xx, yy)
        name = f"{model.geometry} {model.response_link} GP"
        models.append((model, weight))
        parts.append(Component(name, weight, lambda z, m=model: m.exceed(z, best)))
    return models, parts


def return_quantiles(models, point, repeats, prior_count):
    """Invert the same predictive mixture used for the record probability."""
    def above(value):
        tail = sum(w * (0. if value >= 0 and m.response_link == "negative square"
                        else float(m.exceed(point[None], value)[0])) for m, w in models)
        return (prior_count * tail + np.sum(repeats > value)) / (prior_count + len(repeats))
    quantiles = []
    for q in (.1, .5, .9):
        lo, hi = -1., 1.
        while above(lo) < 1-q:
            lo *= 2
        while above(hi) > 1-q:
            hi *= 2
        for _ in range(60):
            mid = (lo+hi)/2
            if above(mid) > 1-q:
                lo = mid
            else:
                hi = mid
        quantiles.append(float((lo+hi)/2))
    return quantiles


def f4_models(evidence, x, y, xa, ya):
    xx, yy = np.vstack([x, xa]), np.r_[y, ya]
    both = RippleBowl("both").fit(xx, yy)
    axis = RippleBowl("axis").fit(x, y)
    spec = next(m for m in evidence["uncertainty"]["f4"]["probabilities"]
                if m["selected"] and m["scope"] == "combined" and m["mean"] == "flat")
    gp = ResidualGP(spec["length"], spec["noise"]).fit(xx, yy)
    return [Component("Pooled radial and axis waves", .65, both.predict),
            Component("Official axis waves", .25, axis.predict), Component("Pooled Matérn GP", .10, gp.predict)]


def f6_models(x, y, xa, ya):
    xx, yy = np.vstack([x, xa]), np.r_[y, ya]
    pooled = Bowl(1).fit(xx, yy)
    owner = Bowl(1).fit(x, y)
    split = AxisPeak(x.shape[1], True, False).fit(xx, yy, pooled)
    parts = [Component("Pooled symmetric pyramid", .65, pooled.predict),
             Component("Official symmetric pyramid", .20, owner.predict),
             Component("Pooled asymmetric pyramid", .15, split.predict)]
    return parts, np.stack([m.params[1:1+x.shape[1]] for m in (pooled, owner, split)])


def replay_scores(parts, points, scores, incumbent):
    forecast = weighted(parts, points)
    return dict(returns=len(scores), weighted_mae=float(np.mean(abs(forecast-scores))),
                previous_best_as_forecast_mae=float(np.mean(abs(incumbent-scores))),
                component_mae={p.name: float(np.mean(abs(p.evaluate(points)-scores))) for p in parts})


def prepare(f, evidence):
    x, y, rounds = official(f)
    incumbent, best = x[y.argmax()], float(y.max())
    archive, _, distinct, cols = external(f)
    xa, ya = distinct[cols].to_numpy(), distinct.y.to_numpy()
    xx, yy = np.vstack([x, xa]), np.r_[y, ya]
    pool = np.vstack([challengers(f, x, y), xa])
    audit = {}
    alternatives = {"Official incumbent": incumbent}
    metric = "predicted score"
    train = rounds <= 6
    holdout = ~train
    x6, y6 = x[train], y[train]
    if f == 1:
        model = SignedSources(2, "product wave").fit(x, y)
        proof = grid_maximum(model, incumbent)
        if not proof["certified"]:
            raise ValueError("Two-source grid maximum was not certified")
        point = np.array(proof["point"])
        parts = [Component("Two oscillating Gaussian sources", 1., model.predict)]
        audit["outside_patch_upper"] = proof["outside_upper"]
        replay = [Component(parts[0].name, 1., SignedSources(2, "product wave").fit(x6, y6).predict)]
    elif f in (2, 3):
        metric = "probability next return exceeds official record"
        models, parts = noisy_models(f, evidence, xx, yy, best)
        smooth = search(parts, pool)
        alternatives["Best GP-mixture challenger"] = smooth
        # These archived repeats were excluded from the GP fitting pool at official coordinates.
        # Four GP-equivalent observations shrink the empirical frequency at replicated locations.
        prior_count = 4
        observed = {tuple(z) for z in legal(x)}
        reps = {tuple(np.array(key)/1e6): g.y.to_numpy() for key, g in archive.groupby("coordinate_key")
                if tuple(np.array(key)/1e6) in observed and len(g) >= 2}
        def predictive_chance(z):
            draws = reps.get(tuple(z), np.empty(0))
            return float((prior_count*weighted(parts, z[None])[0] + sum(draws > best))/(prior_count+len(draws)))
        candidates = [smooth, legal(incumbent), *(np.array(k) for k in reps)]
        point = max(candidates, key=predictive_chance)
        draws = reps.get(tuple(point), np.empty(0))
        audit.update(record_probability=predictive_chance(point), pooled_repeats=len(draws),
                     repeats_above_record=int(sum(draws > best)), gp_prior_count=prior_count,
                     predictive_q10_median_q90=return_quantiles(models, point, draws, prior_count),
                     calibration={m.name: {"length": g.length, "relative_noise": g.noise}
                                  for m, (g, _) in zip(parts, models)})
        for key, z in alternatives.items():
            audit.setdefault("alternative_record_probabilities", {})[key] = predictive_chance(legal(z))
        # Test the GP forecast of beating the record as it stood at the frozen cutoff.
        _, replay = noisy_models(f, evidence, np.vstack([x6, xa]), np.r_[y6, ya], y6.max())
        probabilities = weighted(replay, x[holdout])
        events = y[holdout] > y6.max()
        audit["round_6_replay"] = dict(returns=len(events), threshold=float(y6.max()), records_above=int(sum(events)),
                                       gp_probabilities=probabilities.tolist(),
                                       gp_brier_score=float(np.mean((probabilities-events)**2)))
    elif f == 4:
        parts = f4_models(evidence, x, y, xa, ya)
        replay = f4_models(evidence, x6, y6, xa, ya)
        quarter = next(m["point"] for m in evidence["probes"]["locations"] if m["function"] == 4)
        alternatives["Round 10 slice quarter-point"] = np.array(quarter)
        point = search(parts, np.vstack([pool, quarter]))
    elif f == 5:
        terms = [tuple(v) for v in evidence["diagnostics"]["f5_exact"]["selected_terms"]]
        beta = fit(x, y, terms)
        if not certificate(terms, beta)["certified_upper_corner"] or not np.all(incumbent == PORTAL_MAX):
            raise ValueError("Expected the measured F5 corner to maximise the fitted four-square law")
        parts = [Component("Four squared power sums", 1., lambda z: matrix(z, terms) @ beta)]
        beta6 = fit(x6, y6, terms)
        replay = [Component(parts[0].name, 1., lambda z: matrix(z, terms) @ beta6)]
        # A joint retreat challenges the coordinate interactions at half the practical margin.
        lo, hi = 900000, 999999
        while hi-lo > 1:
            mid = (lo+hi)//2
            loss = weighted(parts, incumbent[None])[0] - weighted(parts, np.full((1, 4), mid/1e6))[0]
            if loss <= TOLERANCES[4]/2:
                hi = mid
            else:
                lo = mid
        point = np.full(4, hi/1e6)
    elif f == 6:
        parts, knots = f6_models(x, y, xa, ya)
        replay, _ = f6_models(x6, y6, xa, ya)
        # Each axis of the mixture is piecewise linear. Its legal optimum is next to a knot or at an endpoint.
        point = incumbent.copy()
        for j in range(len(point)):
            ticks = np.unique(legal(np.r_[0., PORTAL_MAX, np.floor(knots[:,j]*1e6)/1e6, np.ceil(knots[:,j]*1e6)/1e6]))
            probes = np.repeat(point[None], len(ticks), axis=0)
            probes[:,j] = ticks
            point[j] = ticks[weighted(parts, probes).argmax()]
    elif f == 7:
        parts = [Component("Sign-reversed Hartmann-6", 1., hartmann6.score)]
        replay = parts  # The published coefficients are independent of the training cutoff.
        audit["formula_check"] = hartmann6.check_official(x, y, rounds)
        audit["formula_reference"] = hartmann6.REFERENCE
        point = hartmann6.portal_peak()
        alternatives["Earlier four-source proposal"] = np.array(evidence["f7"]["multistart"]["peak"]["point"])
        alternatives["Competing remote peak"] = np.array(next(m["point"] for m in evidence["probes"]["locations"]
                                                              if m["function"] == 7))
    else:
        model = Basis("additive quadratic").fit(x, y)
        n = len(incumbent)
        curvature = model.beta[1+n:]
        vertex = legal(-model.beta[1:1+n]/(2*curvature))
        if not np.all(curvature < 0.) or not np.array_equal(vertex, incumbent):
            raise ValueError("Expected the measured F8 point to be the quadratic's legal maximum")
        parts = [Component("Separable quadratic", 1., model.predict)]
        replay = [Component(parts[0].name, 1., Basis("additive quadratic").fit(x6, y6).predict)]
        # A crossed move on the steepest and shallowest axes, with half a practical margin in total.
        axes = [np.argmax(abs(curvature)), np.argmin(abs(curvature))]
        probes = np.tile(vertex, (4, 1))
        probes[:, axes] += np.array(list(product((-1., 1.), repeat=2))) * np.sqrt(TOLERANCES[7]/(4*abs(curvature[axes])))
        probes = legal(probes)
        distances = np.linalg.norm(probes[:,None]-xx, axis=2).min(axis=1)
        point = probes[distances.argmax()]

    if f not in (2, 3):
        audit["round_6_replay"] = replay_scores(replay, x[holdout], y[holdout], y6.max())
    point = legal(point)
    names = {p.name: p.weight for p in parts}
    def summary(z):
        z = legal(z)
        return {"point": z.tolist(), "component_values": {p.name: float(p.evaluate(z[None])[0]) for p in parts},
                "weighted_value": float(weighted(parts, z[None])[0])}
    distances = np.linalg.norm(legal(x) - point, axis=1)
    same = np.flatnonzero(distances == 0)
    repeats = np.all(legal(archive[cols].to_numpy()) == point, axis=1)
    return dict(function=f, official_observations=len(y), distinct_archive_coordinates=len(xa),
                incumbent_score=best, metric=metric, weights=names, **summary(point),
                portal_input="-".join(f"{v:.6f}" for v in point), nearest_official_distance=float(min(distances)),
                official_matching_rounds=rounds[same].tolist(), archived_matching_rows=int(repeats.sum()),
                alternatives={name: summary(z) for name,z in alternatives.items()}, **audit)


def main(output):
    study_path = STUDY / "results.json"
    last_return = STAGE / "submissions/round-10-results.json"
    evidence = json.loads(study_path.read_bytes())
    rows = [prepare(f, evidence) for f in range(1, 9)]
    if [len(row["point"]) for row in rows] != list(DIMENSIONS) or sum(row["official_observations"] for row in rows) != 255:
        raise ValueError("Unexpected Week 11 inputs or training history")
    if (output/"submission-confirmation.json").exists() or (STAGE/"submissions/round-11-results.json").exists():
        raise ValueError("A confirmed or evaluated batch must retain its original forecasts")
    lines = "".join(row["portal_input"]+"\n" for row in rows)
    output.mkdir(parents=True, exist_ok=True)
    source_commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", last_return.name],
                                            cwd=last_return.parent, text=True).strip()
    write_json(output/"proposals.json", dict(round=11, based_on_round=10, status="prepared_unsubmitted",
                                            round_10_source_commit=source_commit,
                                            round_10_sha256=sha256(last_return.read_bytes()).hexdigest(),
                                            generator_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                                            shape_study_sha256=sha256(study_path.read_bytes()).hexdigest(), proposals=rows))
    temp = output/"submissions.txt.tmp"
    temp.write_bytes(lines.encode("ascii"))
    temp.replace(output/"submissions.txt")
    for row in rows:
        print(f"F{row['function']} {row['portal_input']}  {row.get('record_probability',row['weighted_value']):.8g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STAGE/"submissions/Week_11")
    with threadpool_limits(limits=1):
        main(parser.parse_args().output)
