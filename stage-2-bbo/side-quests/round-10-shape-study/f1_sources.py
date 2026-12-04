"""Test signed and oscillatory point sources against F1's measured tails and later returns."""
import itertools
import os
import warnings

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from study_data import RUNTIME, official, write_json

CARRIERS = ("plain", "difference wave", "diagonal wave", "radial wave", "product wave", "sum wave")


def initialise(x, y, k):
    """Split along the diagonal and fit log-magnitude envelopes using only this fold."""
    log_abs = np.log10(np.abs(y))
    coordinate = x.mean(axis=1)
    order = np.argsort(coordinate)
    cuts = [()] if k == 1 else [(i,) for i in range(3, len(x)-2)]
    best_score = np.inf
    for cut in cuts:
        groups = np.split(order, cut)
        # Diagonal sources with a shared curvature; each gets its own centre and height.
        design = np.zeros((len(y), 2*k + 1))
        for j, group in enumerate(groups):
            design[group, j] = 1
            design[group, k+j] = x[group].sum(1)
        design[:, -1] = -(x**2).sum(1)
        coeff = np.linalg.lstsq(design, log_abs, rcond=None)[0]
        curvature = np.clip(coeff[-1], 5., 5000.)
        centres = np.clip(coeff[k:2*k] / (2*curvature), 0, 1)
        peak = np.clip(coeff[:k] + 2*curvature*centres**2, -5, 3)
        dist2 = ((x[:, None] - centres[None, :, None])**2).sum(-1)
        envelope = np.max(peak - curvature * dist2, axis=1)
        score = np.mean((envelope-log_abs)**2)
        if score < best_score:
            best_score = score
            chosen = centres, curvature, envelope
    return chosen


def carrier(locations, centres, omega, kind):
    delta = locations[:, None, :] - centres[None, :, None]
    if kind == "plain":
        return np.ones(delta.shape[:2])
    if kind == "difference wave":
        return np.cos(omega * (delta[...,0] - delta[...,1]))
    if kind == "diagonal wave":
        return np.cos(omega * delta.sum(-1))
    if kind == "radial wave":
        return np.cos(omega * np.linalg.norm(delta,axis=-1))
    waves = np.cos(omega * delta)
    return waves.prod(-1) if kind == "product wave" else waves.mean(-1)


class SignedSources:
    def __init__(self, count, kind):
        self.count, self.kind = count, kind

    def basis(self, x, shape, log_weight):
        k = self.count
        centres, curvature, omega = shape[:k], np.exp(shape[k]), shape[-1]
        dist2 = ((x[:,None] - centres[None,:,None])**2).sum(-1)
        # Normalise each training row by its estimated envelope to retain tail information.
        envelope = 10.0**np.clip(-curvature*dist2 - log_weight[:,None], -300, 18)
        return envelope * carrier(x, centres, omega, self.kind)

    def fit(self, x, y):
        centres, curvature, envelope = initialise(x, y, self.count)
        log_y = np.log10(np.abs(y))
        # Avoid one erroneous initial envelope assigning a vastly larger weight to one datum.
        log_weight = np.maximum(envelope, log_y - 1)
        target = np.sign(y) * 10.**(log_y - log_weight)
        def coefficients(matrix):
            beta = np.linalg.lstsq(matrix, target, rcond=1e-10)[0]
            return np.clip(beta, -1000., 1000.)
        def residual(shape):
            basis = self.basis(x, shape, log_weight)
            return basis @ coefficients(basis) - target

        frequencies = [0.] if self.kind == "plain" else np.linspace(2., 180., 90)
        initial = [np.r_[centres,np.log(curvature),freq] for freq in frequencies]
        initial.sort(key=lambda shape: np.linalg.norm(residual(shape)))
        starts = []
        for shape in initial:
            if not starts or all(abs(shape[-1]-old[-1]) >= 8 for old in starts):
                starts.append(shape)
            if len(starts) == 4:
                break
        lower = np.r_[np.maximum(0,centres-.15),np.log(curvature/3),0.]
        upper = np.r_[np.minimum(1,centres+.15),np.log(curvature*3),200.]
        best = None
        for start in starts:
            fit = least_squares(residual, start, bounds=(lower,upper), max_nfev=250,
                                x_scale="jac", ftol=1e-9, xtol=1e-9, gtol=1e-9)
            if best is None or fit.cost < best.cost:
                best = fit
        self.shape = best.x
        self.amplitude = coefficients(self.basis(x, self.shape, log_weight))
        self.converged = bool(best.success)
        return self

    def predict(self, x):
        return self.basis(x, self.shape, np.zeros(len(x))) @ self.amplitude


def grid_maximum(fit, observed_best):
    """Certify the two-source fitted surface using envelopes outside a small grid patch."""
    centres = fit.shape[:2]
    amplitudes = np.abs(fit.amplitude)
    primary = int(amplitudes.argmax())
    secondary = 1 - primary
    decay = np.log(10) * np.exp(fit.shape[2])
    distance = np.sqrt(2) * abs(centres[0] - centres[1])
    overlap = np.exp(-decay * (distance/2)**2)
    radius = 5e-6
    centre = centres[primary]
    ticks = np.arange(np.floor((centre-radius)*1e6), np.ceil((centre+radius)*1e6)+1)
    axis = ticks[(ticks >= 0) & (ticks < 1e6)] / 1e6
    candidates = np.array(list(itertools.product(axis, repeat=2)))
    scores = fit.predict(candidates)
    order = np.argsort(scores)
    # In the secondary Voronoi region the primary is at least D/2 away.
    # In the primary region outside this patch the primary is at least radius away.
    outside = max(amplitudes[secondary] + amplitudes[primary]*overlap,
                  amplitudes[primary]*np.exp(-decay * radius**2) + amplitudes[secondary]*overlap)
    return dict(point=candidates[order[-1]].tolist(), score=float(scores[order[-1]]),
                current_fitted_score=float(fit.predict(observed_best[None])[0]),
                fitted_gain=float(scores[order[-1]]-fit.predict(observed_best[None])[0]),
                outside_upper=float(outside), runner_up=float(scores[order[-2]]), enumerated=len(scores),
                certified=bool(scores[order[-1]] > outside + 1e-12))


def main():
    x, y, rounds = official(1)
    folder = RUNTIME / "f1-sources"
    folder.mkdir(exist_ok=True, parents=True)
    grid = np.linspace(0, .999999, 257)
    a,b = np.meshgrid(grid,grid,indexing="xy")
    points = np.column_stack([a.ravel(),b.ravel()])
    rows, fits, names, surfaces = [], [], [], []
    splits = [("replay",cut,rounds<=cut,rounds>cut) for cut in range(10)]
    splits += [("leave-one-out",i,np.arange(len(x))!=i,np.arange(len(x))==i) for i in range(len(x))]
    splits.append(("full",10,np.ones(len(y),bool),None))
    for k, kind in itertools.product((1,2), CARRIERS):
        name = f"{k} source / {kind}"
        for protocol, cut, train, test in splits:
            with warnings.catch_warnings(record=True) as warning_list:
                fit = SignedSources(k,kind).fit(x[train],y[train])
            details = dict(model=name,protocol=protocol,cutoff=cut,converged=fit.converged,
                           centres=fit.shape[:k].tolist(),curvature=float(np.exp(fit.shape[k])),
                           omega=float(fit.shape[-1]),amplitudes=fit.amplitude.tolist(),
                           warnings=len(warning_list))
            if test is None:
                names.append(name)
                surfaces.append(fit.predict(points))
                details["best_grid"] = points[np.argmax(surfaces[-1])].tolist()
                details["best_score"] = float(np.max(surfaces[-1]))
            else:
                pred = fit.predict(x[test])
                for i,v in zip(np.flatnonzero(test),pred):
                    rows.append((name,protocol,cut,int(i),int(rounds[i]),y[i],v))
            fits.append(details)
        print(f"Completed {name}",flush=True)
    frame=pd.DataFrame(rows,columns=["model","protocol","cutoff","row","round","actual","predicted"])
    frame.to_csv(folder/"predictions.csv",index=False)
    np.savez_compressed(folder/"surfaces.npz",models=names,scores=np.stack(surfaces),grid=grid)
    write_json(folder/"fits.json",fits)
    checks = {}
    for label, train in (("starters", rounds == 0), ("through 6", rounds <= 6), ("through 10", rounds <= 10)):
        fit = SignedSources(2, "product wave").fit(x[train], y[train])
        checks[label] = grid_maximum(fit, x[np.argmax(y)])
        checks[label]["largest_error_on_ten_returns"] = float(np.abs(fit.predict(x[rounds>0])-y[rounds>0]).max())
    write_json(folder/"grid-checks.json", checks)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
