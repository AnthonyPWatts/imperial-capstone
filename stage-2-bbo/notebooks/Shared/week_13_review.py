"""Final-round exploitation using the official history and two dated advisory samples."""
from hashlib import sha256
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares, minimize
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from query_budget import remaining_queries
from week_12_review import STAGE, portal, previous as bo, read_json

COHORT = STAGE / "data/cohort/2026-12-21/standings-audit.json"
HISTORY = STAGE / "data/historical-cohort/2024"
FOLDER = STAGE / "submissions/Week_13"
WEIGHTS = {"Official": .5, "Current cohort": .25, "2024": .25}
STUDY = read_json(bo.STUDY / "results.json")


def evidence(f):
    """Reconstruct the cut-off even after the accumulated arrays advance to Round 13."""
    x, y, rounds = bo.official(f)
    for n in (11, 12):
        record = read_json(STAGE / f"submissions/round-{n}-results.json")
        row = record["results"][f-1]
        if (record["round"] != n or row["function"] != f or row["observations"] != len(y)+1
                or row["best_before"] != y.max() or row["best_after"] != max(y.max(), row["output"])):
            raise ValueError(f"Inconsistent F{f} record for round {n}")
        x, y, rounds = np.vstack([x, row["point"]]), np.r_[y, row["output"]], np.r_[rounds, n]
    cols = [f"x{j+1}" for j in range(x.shape[1])]
    own = pd.DataFrame(x, columns=cols).assign(y=y, round=rounds)
    audit = read_json(COHORT)
    peer = pd.DataFrame(r for r in audit["accepted"] if r["function"] == f
                        and r["source"] not in audit["excluded_from_models"])
    peer[cols] = pd.DataFrame(peer.point.tolist(), columns=cols)
    peer = peer.rename(columns={"week": "round", "output": "y"})
    if peer.duplicated(["source", "round"]).any():
        raise ValueError("Duplicate entrant and round")
    path = HISTORY / f"function_{f}.csv"
    expected = read_json(HISTORY / "intake-audit.json")["functions"][str(f)]["sha256"]
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("2024 checksum mismatch")
    archive = pd.read_csv(path, float_precision="round_trip")
    for frame in (own, peer, archive):
        if (not np.isfinite(frame[cols + ["y"]]).all().all() or
                not (frame[cols].ge(0) & frame[cols].lt(1)).all().all()):
            raise ValueError("Invalid observation")
    return own, peer, archive, cols


def last_forecast(f):
    """Use the reviewed Week 12 figures where the accepted point changed."""
    old = STAGE / "submissions/Week_12"
    item = read_json(old / "provisional-shortlist.json")["functions"][f-1]
    actual = read_json(STAGE / "submissions/round-12-results.json")["results"][f-1]
    if actual["portal_input"] != (old/"submissions.txt").read_text().splitlines()[f-1]:
        raise ValueError("Check the submitted Week 12 batch before assigning forecasts")
    if item["candidate"]["portal_input"] != actual["portal_input"]:
        return {2: "27% chance of a record", 4: "0.729 and 0.736 (local fits)",
                6: "−0.02173 (ensemble)"}[f]
    if f == 3:
        return f"{item['candidate']['value']:.1%} chance of a record"
    return f"{item['candidate']['value']:.13g}"


def separate(own, peer, archive, cols):
    """Preserve official repeats. Keep external replicates at those points out of training."""
    keys = set(map(tuple, bo.legal(own[cols].to_numpy())))
    frames = {"Official": own}
    draws = {}
    for label, frame in (("Current cohort", peer), ("2024", archive)):
        keyed = frame[cols + ["y"]].copy()
        keyed["key"] = list(map(tuple, bo.legal(keyed[cols].to_numpy())))
        overlap = keyed.key.isin(keys)
        for key, group in keyed[overlap].groupby("key"):
            draws.setdefault(key, []).extend(group.y)
        frames[label] = keyed[~overlap].groupby("key", as_index=False)[cols + ["y"]].median()
    return {k: (t[cols].to_numpy(), t.y.to_numpy()) for k, t in frames.items()}, draws


def peak_neighbour(f, samples, rounds):
    """Choose a fresh one-tick neighbour of a peak that already holds the record."""
    x, y = samples["Official"]
    incumbent = x[y.argmax()]
    if f == 1:
        model = bo.SignedSources(2, "product wave").fit(x, y)
        proof = bo.grid_maximum(model, incumbent)
        if not proof["certified"]:
            raise ValueError("Uncertified two-source peak")
        point, predict = np.array(proof["point"]), model.predict
    elif f == 5:
        terms = [tuple(t) for t in STUDY["diagnostics"]["f5_exact"]["selected_terms"]]
        beta = bo.fit(x, y, terms)
        if not bo.certificate(terms, beta)["certified_upper_corner"]:
            raise ValueError("Uncertified upper corner")
        point = np.full(4, bo.PORTAL_MAX)

        def predict(z):
            return bo.matrix(z, terms) @ beta
    elif f == 7:
        bo.hartmann6.check_official(x, y, rounds)
        point, predict = bo.hartmann6.portal_peak(), bo.hartmann6.score
    else:
        model = bo.Basis("additive quadratic").fit(x, y)
        curvature = model.beta[9:]
        if not np.all(curvature < 0):
            raise ValueError("Expected a concave quadratic")
        point, predict = bo.legal(-model.beta[1:9] / (2*curvature)), model.predict
    errors = {name: float(max(abs(predict(a)-b))) for name, (a, b) in samples.items()}
    # Check the peak against official measurements before taking a local step.
    if not np.array_equal(point, incumbent) or errors["Official"] > 1e-8:
        raise ValueError(f"Reconsider the fitted peak for F{f}")
    # A deterministic repeat cannot improve the best score across rounds.
    # Generate integer ticks so upper-bound moves cannot clip back to the peak.
    axes = np.eye(len(point), dtype=int)
    ticks = np.rint(point * 1_000_000).astype(int) + np.vstack([axes, -axes])
    valid = ((ticks >= 0) & (ticks < 1_000_000)).all(axis=1)
    seen = {tuple(z) for a, _ in samples.values() for z in bo.legal(a)}
    neighbours = np.array([z for z in ticks[valid] / 1_000_000 if tuple(z) not in seen])
    if not len(neighbours):
        raise ValueError(f"No untried adjacent input for F{f}")
    values = predict(neighbours)
    # Break numerical ties in the original axis order, positive moves first.
    best = values.max()
    choice = neighbours[np.flatnonzero(best - values <= 4*np.spacing(best))[0]]
    return choice, {}, lambda z: {"Fitted score": float(predict(z[None])[0])}, {
        "untried_neighbours": len(neighbours),
        "max_absolute_error": errors,
        "external_mismatches_over_1e_8": {k: int(sum(abs(predict(a)-b) > 1e-8))
                                        for k, (a, b) in samples.items() if k != "Official"}}


def noisy_choice(f, samples, draws):
    """Rank local Gaussian-process candidates by chance of a new personal best."""
    x, y = samples["Official"]
    best, centre = y.max(), x[y.argmax()]
    models, parts = [], []
    for name, (a, b) in samples.items():
        group, components = bo.noisy_models(f, STUDY, a, b, best)
        models.extend((m, w*WEIGHTS[name]) for m, w in group)
        parts.append(bo.Component(name, WEIGHTS[name],
                                  lambda z, c=components: bo.weighted(c, z)))

    def repeats(z):
        values = draws.get(tuple(z), [])
        return np.asarray(values if len(values) >= 2 else [])

    def scores(z):
        values = repeats(z)
        raw = bo.weighted(parts, z[None])[0]
        chance = (4*raw + np.sum(values > best)) / (4+len(values))
        return {"Record chance": float(chance),
                **{p.name: float(p.evaluate(z[None])[0]) for p in parts}}

    # Local refinement is intentional. The unconstrained F3 fit extrapolates beyond
    # the high-scoring cluster. The incumbent and the latest input remain alternatives.
    radius = .1 if f == 2 else .05
    bounds = np.column_stack([np.maximum(0, centre-radius), np.minimum(bo.PORTAL_MAX, centre+radius)])
    starts = np.vstack([centre, centre + radius*(2*bo.challengers(f, x, y)[::43]-1)])
    options = {}
    for label, bank in [("Official local optimum", [bo.Component("Official", 1., parts[0].evaluate)]),
                        ("Joint local choice", parts)]:
        seeds = starts[np.argsort(-bo.weighted(bank, starts))[:4]]
        fits = [minimize(lambda z: -bo.weighted(bank, z[None])[0], seed,
                         method="L-BFGS-B", bounds=bounds) for seed in seeds]
        successful = [fit for fit in fits if fit.success]
        if not successful:
            raise ValueError(f"No converged F{f} solution for {label}")
        options[label] = bo.legal(min(successful, key=lambda fit: fit.fun).x)
    candidates = [*options.values(), centre, x[-1], *(np.array(k) for k in draws if len(draws[k]) >= 2)]
    point = max(candidates, key=lambda z: scores(z)["Record chance"])
    values = repeats(point)
    return point, options, scores, dict(
        decision_weights=WEIGHTS, external_draws=len(values), above_record=int(sum(values > best)),
        predictive_q10_median_q90=bo.return_quantiles(models, point, values, 4))


def local_fit(x, y, length, gaussian):
    """F4 ordinary kriging. Average the kernel across permutations of the four dials."""
    orders = np.array(list(permutations(range(4))))
    permuted = x[:, orders].reshape(-1, 4)

    def kernel(z):
        distance = cdist(z, permuted).reshape(len(z), len(x), -1) / length
        if gaussian:
            return np.exp(-.5*distance**2).mean(axis=2)
        t = np.sqrt(5)*distance
        return ((1+t+t*t/3)*np.exp(-t)).mean(axis=2)

    precision = cho_solve(cho_factor(kernel(x) + 1e-10*np.eye(len(x))), np.eye(len(x)))
    w = precision.sum(axis=1)
    mean = w @ y / w.sum()
    alpha = precision @ (y-mean)
    # Leave-one-location-out errors with the constant mean re-estimated in each fold.
    errors = -alpha / (np.diag(precision) - w*w/w.sum())
    return lambda z: mean + kernel(z) @ alpha, errors


def local_choice(samples):
    x, y = samples["Official"]
    centre = x[y.argmax()]
    models, check = {}, {}
    # The four settings appear interchangeable locally. Keep the same branch as
    # the incumbent, with x3 low and x1, x2 and x4 high.
    for label, extra in [("Official", []), ("With current", ["Current cohort"]),
                         ("With 2024", ["2024"]), ("With both", ["Current cohort", "2024"])]:
        a = np.vstack([x, *[samples[k][0] for k in extra]])
        b = np.concatenate([y, *[samples[k][1] for k in extra]])
        keep = np.linalg.norm(a-.39, axis=1) < .13
        a, b = a[keep], b[keep]
        _, ix = np.unique(np.sort(bo.legal(a), axis=1), axis=0, return_index=True)
        a, b = a[ix], b[ix]
        smooth, err1 = local_fit(a, b, .035, True)
        rough, err2 = local_fit(a, b, .05, False)
        models[label] = lambda z, g=smooth, m=rough: float((g(z[None])[0]+m(z[None])[0])/2)
        errors = (err1+err2)/2
        nearest = np.argsort(np.linalg.norm(a-centre, axis=1))[:12]
        current = np.flatnonzero((a == centre).all(axis=1))[0]
        check[label] = dict(locations=len(a), nearest=len(nearest),
                            local_mae=float(abs(errors[nearest]).mean()),
                            incumbent_holdout_error=float(errors[current]))

    baseline = {label: m(centre) for label, m in models.items()}

    def scores(z):
        values = {label: m(z) for label, m in models.items()}
        gain = min(v-baseline[k] for k, v in values.items())
        return {"Smallest predicted gain": gain, **values}

    high = centre[[0, 1, 3]]
    bounds = [(high.max()-.005, high.min()+.005), (centre[2]-.005, centre[2]+.005)]

    def refine(key):
        def unpack(u):
            return np.array([u[0], u[0], u[1], u[0]])
        fit = minimize(lambda u: -scores(unpack(u))[key], [high.mean(), centre[2]],
                       method="Powell", bounds=bounds, options={"xtol": 1e-8})
        if not fit.success:
            raise ValueError(f"F4 optimisation failed for {key}")
        return bo.legal(unpack(fit.x))

    point = refine("Smallest predicted gain")
    if scores(point)["Smallest predicted gain"] <= 0:
        raise ValueError("No common improving F4 move")
    return point, {"Official local optimum": refine("Official")}, scores, {"leave_one_out": check}


def fit_centre(x, outputs, start):
    # Smooth only during optimisation. The maximum change per axis is
    # 0.0001, small relative to the residual spread. Rank by exact L1 loss.
    def distance(z):
        return np.sqrt((x-z)**2 + 1e-8)

    fit = least_squares(lambda z: outputs + distance(z).sum(axis=1), start,
                        jac=lambda z: (z-x)/distance(z), bounds=(0., bo.PORTAL_MAX),
                        xtol=1e-6, ftol=1e-7)
    if not fit.success:
        raise ValueError(f"F6 centre fit failed: {fit.message}")
    return fit.x


def recipe_choice(samples):
    """F6 estimates the centre of a negative absolute-distance response with noisy scores."""
    rng = np.random.default_rng(613)
    centres, diagnostics = {}, {}
    for name, (x, y) in samples.items():
        # Unit slopes and a zero noiseless maximum regularise the free pyramid.
        # Perturb the estimated scores and refit to reflect the uncertainty in each dial.
        free = bo.Bowl(1).fit(x, y)
        start = free.params[1:6]
        centre = fit_centre(x, y, start)
        fitted = -np.abs(x-centre).sum(axis=1)
        sigma = float((y-fitted).std(ddof=5))
        simulated = fitted + rng.normal(0, sigma, size=(128, len(x)))
        centres[name] = np.stack([fit_centre(x, y_sim, centre) for y_sim in simulated])
        diagnostics[name] = dict(fitted_centre=centre.tolist(), residual_sd=sigma,
                                 free_slopes=(np.exp(free.params[6:])*free.sd).tolist())

    # The coordinate median maximises average score for an absolute-distance loss.
    # Double the official sample for its 50% share of the simulated centres.
    pooled = np.vstack([centres["Official"], *centres.values()])
    point = bo.legal(np.median(pooled, axis=0))

    def scores(z):
        means = {k: -float(np.abs(a-z).sum(axis=1).mean()) for k, a in centres.items()}
        return {"Mean score": sum(WEIGHTS[k]*v for k, v in means.items()), **means}

    options = {k+" centre": bo.legal(np.median(a, axis=0)) for k, a in centres.items()}
    return point, options, scores, dict(decision_weights=WEIGHTS, diagnostics=diagnostics)


def replay(f, samples, rounds):
    """Retrospective check at the last four official locations. Freeze official fits at R8."""
    x, y = samples["Official"]
    test = rounds > 8
    train_x, train_y = x[~test], y[~test]
    holdout, truth = x[test], y[test]
    predicted = {}
    for label, (a, b) in samples.items():
        if label == "Official":
            a, b = train_x, train_y
        if f == 6:
            centre = fit_centre(a, b, bo.Bowl(1).fit(a, b).params[1:6])
            predicted[label] = -np.abs(holdout-centre).sum(axis=1)
        else:
            models, _ = bo.noisy_models(f, STUDY, a, b, train_y.max())
            predicted[label] = np.array([bo.return_quantiles(models, z, np.empty(0), 4)[1]
                                         for z in holdout])
    predicted["Round 8 best"] = np.full(len(truth), train_y.max())
    return {k: float(np.mean(np.abs(v-truth))) for k, v in predicted.items()}


def recommend(f):
    own, peer, archive, cols = evidence(f)
    samples, draws = separate(own, peer, archive, cols)
    x, y = samples["Official"]
    rounds = own["round"].to_numpy()
    with threadpool_limits(limits=1):
        if f in (1, 5, 7, 8):
            result = peak_neighbour(f, samples, rounds)
        elif f in (2, 3):
            result = noisy_choice(f, samples, draws)
        elif f == 4:
            result = local_choice(samples)
        else:
            result = recipe_choice(samples)
        point, options, scores, details = result
        if f in (2, 3, 6):
            details["retrospective_mae"] = replay(f, samples, rounds)
        options.update({"Official best": x[y.argmax()], "Round 12": x[-1]})

        def describe(z):
            z = bo.legal(z)
            return dict(point=z.tolist(), portal_input=portal(z), scores=scores(z),
                        official_rounds=rounds[(bo.legal(x) == z).all(axis=1)].tolist())

        return dict(function=f, incumbent_score=float(y.max()), official_observations=len(y),
                    peer_rows=len(peer), archive_rows=len(archive),
                    model_rows={k: len(a) for k, (a, _) in samples.items()},
                    **describe(point), alternatives={k: describe(z) for k, z in options.items()}, **details)


def prepare():
    if remaining_queries(FOLDER) != 1:
        raise ValueError("This strategy assumes one remaining return")
    inputs = [STAGE / f"submissions/round-{n:02d}-results.json" for n in range(1, 13)]
    inputs += [COHORT, HISTORY / "intake-audit.json", bo.STUDY / "results.json",
               Path(__file__).resolve(), STAGE / "submissions/Week_12/submissions.txt",
               STAGE / "submissions/Week_12/initial-proposal.md",
               STAGE / "submissions/Week_12/provisional-shortlist.json"]
    proposals = [recommend(f) for f in range(1, 9)]
    return dict(round=13, status="recommended_not_submitted", based_on_round=12,
                cohort_snapshot=COHORT.parent.name, proposals=proposals,
                source_sha256={p.relative_to(STAGE).as_posix(): sha256(p.read_bytes()).hexdigest()
                               for p in inputs})
