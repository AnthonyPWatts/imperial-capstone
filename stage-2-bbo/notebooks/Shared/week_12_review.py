"""Frozen input data and first-pass query policies for the Week 12 notebook pairs."""
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

STAGE = Path(__file__).resolve().parents[2]
SNAPSHOT = STAGE / "data/cohort/2026-12-10"
sys.path.insert(0, str(STAGE / "scripts"))
import prepare_week_11 as previous
from study_data import official, TOLERANCES
from hartmann6 import check_official, portal_peak, score as hartmann_score


def read_json(path):
    return json.loads(path.read_bytes())


def evidence(f):
    x, y, r = official(f)  # The shape study's verified, frozen round-ten history.
    row = read_json(STAGE/"submissions/round-11-results.json")["results"][f-1]
    if row["function"] != f or row["best_before"] != max(y) or row["observations"] != len(y)+1:
        raise ValueError(f"Inconsistent Round 11 record for F{f}")
    cols = [f"x{i+1}" for i in range(x.shape[1])]
    observed = pd.DataFrame(np.vstack([x, row["point"]]), columns=cols)
    observed["y"], observed["round"] = np.r_[y, row["output"]], np.r_[r, 11]
    assert observed.y.max() == row["best_after"]
    peer = pd.DataFrame(a for a in read_json(SNAPSHOT/"standings-audit.json")["accepted"] if a["function"] == f)
    peer[cols] = pd.DataFrame(peer.point.to_list(), columns=cols)
    peer = peer.rename(columns={"week":"round", "output":"y"})
    history_dir = STAGE/"data/historical-cohort/2024"
    path = history_dir/f"function_{f}.csv"
    if sha256(path.read_bytes()).hexdigest() != read_json(history_dir/"intake-audit.json")["functions"][str(f)]["sha256"]:
        raise ValueError("Historical archive checksum mismatch")
    archive = pd.read_csv(path, float_precision="round_trip")
    archive = archive.loc[archive[cols].ge(0).all(axis=1) & archive[cols].lt(1).all(axis=1)].copy()
    return observed, peer, archive, cols


def frozen_forecast(f, evaluated_point):
    row = read_json(STAGE/"submissions/Week_11/proposals.json")["proposals"][f-1]
    if row["point"] == list(evaluated_point):
        if "predictive_q10_median_q90" in row:
            return row["predictive_q10_median_q90"][1]
        return row["weighted_value"]
    matches = [v["weighted_value"] for v in row["alternatives"].values() if v["point"] == list(evaluated_point)]
    if len(matches) != 1:
        raise ValueError("No unique frozen forecast at the evaluated input")
    return matches[0]


def portal(z):
    return "-".join(f"{v:.6f}" for v in z)


def near_peak_probe(f, centre, predict, seen):
    """Choose the near-peak contrast furthest from any previously observed input."""
    dim = len(centre)
    # F1 contrasts axial and diagonal moves. F5 and F8 test paired-coordinate changes.
    axes = list(combinations(range(dim), 2))
    if f == 1:
        axes += [(j,) for j in range(dim)]
    directions = []
    for active in axes:
        for signs in product((-1., 1.), repeat=len(active)):
            direction = np.zeros(dim)
            direction[list(active)] = signs
            directions.append(direction)
    steps = np.geomspace(1e-6, .25, 145)
    trial = previous.legal(centre + np.asarray(directions)[:,None,:] * steps[None,:,None])
    trial = np.unique(trial.reshape(-1,dim), axis=0)
    if f in (5,8):
        trial = trial[(trial != centre).sum(axis=1)==2]
    loss = predict(centre[None])[0] - predict(trial)
    tolerance = TOLERANCES[f-1]
    options = trial[(loss >= .25*tolerance) & (loss <= .5*tolerance)]
    if not len(options):
        raise ValueError("No near-peak contrast in the specified loss band")
    distances = cKDTree(seen).query(options)[0]
    if max(distances) <= 1e-6:
        raise ValueError("All near-peak contrasts were already observed")
    return options[np.argmax(distances)]


def shortlist(f):
    with threadpool_limits(limits=1):
        return _shortlist(f)


def _shortlist(f):
    own, peer, historic, cols = evidence(f)
    x, y, rounds = own[cols].to_numpy(), own.y.to_numpy(), own["round"].to_numpy()
    best_i = y.argmax()
    incumbent, best = x[best_i], float(y[best_i])
    study = read_json(previous.STUDY/"results.json")
    external = pd.concat([peer[cols+["y"]], historic[cols+["y"]]],ignore_index=True)
    external["key"] = list(map(tuple, previous.legal(external[cols].to_numpy())))
    official_keys = set(map(tuple,previous.legal(x)))
    # Merge coincident external coordinates once and keep official measurements at full precision.
    distinct = external[~external.key.isin(official_keys)].groupby("key",sort=True)[cols+["y"]].median()
    xa, ya = distinct[cols].to_numpy(), distinct.y.to_numpy()
    xx, yy = np.vstack([x, xa]), np.r_[y, ya]
    comparison = {"Official best": incumbent, "Week 11 input": x[-1]}
    metric = "predicted score"
    details = {}
    if f in (1,5,8):
        if f == 1:
            model = previous.SignedSources(2, "product wave").fit(x, y)
            proof = previous.grid_maximum(model, incumbent)
            assert proof["certified"]
            centre, predict = np.array(proof["point"]), model.predict
            name = "Two oscillating Gaussian sources"
        elif f == 5:
            terms = [tuple(t) for t in study["diagnostics"]["f5_exact"]["selected_terms"]]
            beta = previous.fit(x,y,terms)
            assert previous.certificate(terms,beta)["certified_upper_corner"]
            centre = np.full(len(cols), previous.PORTAL_MAX)
            def predict(z):
                return previous.matrix(z,terms) @ beta
            name = "Four squared power sums"
        else:
            model = previous.Basis("additive quadratic").fit(x,y)
            curvature = model.beta[1+len(cols):]
            assert np.all(curvature < 0)
            centre = previous.legal(-model.beta[1:1+len(cols)] / (2*curvature))
            predict, name = model.predict, "Separable quadratic"
        if not np.array_equal(centre, incumbent):
            raise ValueError("Expected this fitted maximum to have an official evaluation")
        parts = [previous.Component(name,1.,predict)]
        point = near_peak_probe(f, centre, predict, xx)
        reason = "Test a fresh near-peak input. The model maximum already has an official score."
        details["model_maximum"] = centre.tolist()
        details["modelled_probe_cost"] = float(predict(centre[None])[0]-predict(point[None])[0])
        details["practical_margin"] = TOLERANCES[f-1]
    elif f in (2,3):
        metric = "chance of exceeding official best"
        models, parts = previous.noisy_models(f, study, xx, yy, best)
        smooth = previous.search(parts, np.vstack([previous.challengers(f,x,y),xa]))
        # As in Week 11, empirical repeats are independent of external GP training coordinates.
        repeats = {key:g.y.to_numpy() for key,g in external.groupby("key")
                   if key in official_keys and len(g)>=2}
        def probability(z):
            draws = repeats.get(tuple(z),np.empty(0))
            return float((4*previous.weighted(parts,z[None])[0] + sum(draws>best))/(4+len(draws)))
        comparison["Best GP challenger"] = smooth
        for key in repeats:
            comparison["Repeat at "+portal(key)] = np.array(key)
        point = max([smooth,previous.legal(incumbent),*(np.array(k) for k in repeats)],key=probability)
        draws = repeats.get(tuple(point),np.empty(0))
        details.update(repeat_observations=len(draws),
                       predictive_q10_median_q90=previous.return_quantiles(models,point,draws,4))
        reason = "Compare a fresh GP challenger with repeat locations on the chance that a single draw beats the official record."
    elif f == 4:
        parts = previous.f4_models(study,x,y,xa,ya)
        pool = np.vstack([previous.challengers(f,x,y),xa])
        point = previous.search(parts,pool)
        for part in parts:
            comparison[part.name+" favourite"] = previous.search([previous.Component(part.name,1.,part.evaluate)],pool)
        reason = "Recheck the inherited wave and GP ensemble after its Week 11 miss. The components can favour different peaks."
    elif f == 6:
        parts, knots = previous.f6_models(x,y,xa,ya)
        point = incumbent.copy()
        for j in range(len(cols)):
            ticks = np.unique(previous.legal(np.r_[0.,previous.PORTAL_MAX,np.floor(knots[:,j]*1e6)/1e6,np.ceil(knots[:,j]*1e6)/1e6]))
            probes = np.repeat(point[None],len(ticks),axis=0)
            probes[:,j] = ticks
            point[j] = ticks[previous.weighted(parts,probes).argmax()]
        for part, knot in zip(parts,knots):
            comparison[part.name+" centre"] = previous.legal(knot)
        reason = "Compare the component centres with the best point of the refitted piecewise-linear ensemble."
    else:
        assert f == 7
        details["formula_check"] = check_official(x,y,rounds)
        parts = [previous.Component("Sign-reversed Hartmann-6",1.,hartmann_score)]
        point = portal_peak()
        reason = "Use the formula peak that was proposed for Week 11. The portal evaluated the earlier four-source point."
    def result(z):
        z = previous.legal(z)
        vals = {p.name:float(p.evaluate(z[None])[0]) for p in parts}
        score = probability(z) if f in (2,3) else float(previous.weighted(parts,z[None])[0])
        return dict(point=z.tolist(),portal_input=portal(z),value=score,components=vals,
                    previous_official_rounds=rounds[(previous.legal(x)==z).all(axis=1)].tolist())
    return dict(function=f,status="provisional",based_on_round=11,official_rows=len(own),
                peer_rows=len(peer),historical_rows=len(historic),distinct_external_training_locations=len(xa)
                if f in (2,3,4,6) else 0,incumbent_score=best,metric=metric,reason=reason,
                weights={p.name:p.weight for p in parts},candidate=result(point),
                alternatives={label:result(z) for label,z in comparison.items()},**details)
