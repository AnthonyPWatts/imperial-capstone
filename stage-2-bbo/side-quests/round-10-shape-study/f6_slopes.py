"""Challenge the F6 pyramid with separate uphill and downhill slopes and a learnt power."""
import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from archived_training import grid_folds
from regional_shapes import Bowl
from study_data import PORTAL_MAX, RUNTIME, TOLERANCES, official, write_json
from transfer_check import errors, external


class AxisPeak:
    """A separable peak with positive left and right penalties on each coordinate."""

    def __init__(self, dimension, split, free_power):
        self.d = dimension
        self.split = split
        self.free_power = free_power

    def components(self, x, params):
        d = self.d
        delta = x - params[1:1+d]
        distance = np.abs(delta)
        power = params[-1] if self.free_power else 1.
        log_left = params[1+d:1+2*d]
        log_right = params[1+2*d:1+3*d] if self.split else log_left
        rate = np.exp(np.where(delta < 0, log_left, log_right))
        return delta, distance, power, rate, rate * distance**power

    def field(self, x, params):
        return params[0] - self.components(x, params)[-1].sum(axis=1)

    def jacobian(self, x, params):
        delta, distance, power, rate, cost = self.components(x, params)
        # At an observed crease, use zero as the numerical centre derivative.
        nonzero_distance = np.maximum(distance, 1e-12)
        centre = np.sign(delta) * rate * power * nonzero_distance**(power-1.)
        slopes = [-cost*(delta < 0), -cost*(delta >= 0)] if self.split else [-cost]
        parts = [np.ones(len(x)), centre, *slopes]
        if self.free_power:
            parts.append(-(cost * np.log(nonzero_distance)).sum(axis=1))
        return np.column_stack(parts)

    def fit(self, x, y, pyramid):
        self.mean, self.sd = pyramid.mean, pyramid.sd
        if not self.split and not self.free_power:
            self.params, self.converged = pyramid.params.copy(), pyramid.converged
            return self
        d = self.d
        rates = d * (2 if self.split else 1)
        base = pyramid.params
        start = np.r_[base, base[1+d:] if self.split else [], [1.] if self.free_power else []]
        lower = np.r_[-30., np.full(d, -.5), np.full(rates, -10.), [.65] if self.free_power else []]
        upper = np.r_[30., np.full(d, 1.5), np.full(rates, 10.), [3.] if self.free_power else []]
        penalty = np.eye(len(start))[1+d:1+d+rates] * .008 / np.sqrt(rates/d)
        target = (y-self.mean)/self.sd
        def residual(params):
            return np.r_[self.field(x, params) - target, penalty @ params]
        def jac(params):
            return np.vstack([self.jacobian(x, params), penalty])
        fit = least_squares(residual, start, jac=jac, bounds=(lower, upper), max_nfev=400)
        self.params, self.converged = fit.x, bool(fit.success)
        return self

    def predict(self, x):
        return self.mean + self.sd*self.field(x, self.params)

    def grid_peak(self):
        centre = np.clip(self.params[1:1+self.d], 0, PORTAL_MAX)
        adjacent = np.clip(np.vstack([np.floor(centre*1e6), np.ceil(centre*1e6)])/1e6, 0, PORTAL_MAX)
        costs = self.components(adjacent, self.params)[-1]
        return adjacent[costs.argmin(axis=0), np.arange(self.d)]


FORMS = {
    "Symmetric pyramid": (False, False), "Asymmetric pyramid": (True, False),
    "Symmetric fitted power": (False, True), "Asymmetric fitted power": (True, True),
}


def candidates(x, y):
    pyramid = Bowl(1).fit(x, y)
    return {name: AxisPeak(x.shape[1], *options).fit(x, y, pyramid) for name, options in FORMS.items()}


def main(draws=512):
    x, y, rounds = official(6)
    _, _, archive, cols = external(6)
    xa, ya = archive[cols].to_numpy(), archive.y.to_numpy()
    fold = grid_folds(archive.index)
    incumbent = x[y.argmax()]
    validation = {name: np.empty(len(ya)) for name in FORMS}
    for group in range(4):
        train = fold != group
        for name, model in candidates(xa[train], ya[train]).items():
            validation[name][~train] = model.predict(xa[~train])
    transfer = []
    for name, model in candidates(xa, ya).items():
        transfer.append(dict(model=name, archive_cv=errors(ya, validation[name]),
                             official=errors(y, model.predict(x)),
                             weekly=errors(y[rounds>0], model.predict(x[rounds>0])),
                             power=float(model.params[-1]) if model.free_power else 1.))
    summaries = []
    for scope, xx, yy in (("official", x, y), ("combined", np.vstack([x, xa]), np.r_[y, ya])):
        rng = np.random.default_rng(6116)
        by_model = {name: [] for name in FORMS}
        for _ in range(draws):
            ids = rng.integers(len(yy), size=len(yy))
            for name, model in candidates(xx[ids], yy[ids]).items():
                peak = model.grid_peak()
                score, best = model.predict(np.vstack([peak, incumbent]))
                by_model[name].append((score-best, model.converged))
        for name, values in by_model.items():
            gaps, converged = np.array(values).T
            assert gaps.min() >= -1e-10
            near = gaps <= TOLERANCES[5]
            completed = converged.astype(bool)
            summaries.append(dict(scope=scope, model=name, draws=draws,
                                  within_margin=float(near.mean()), median_gain=float(np.median(gaps)),
                                  converged=int(completed.sum()),
                                  within_converged=float(near[completed].mean()) if completed.any() else None))
        print(f"Finished {draws} paired {scope} resamples", flush=True)
    write_json(RUNTIME/"uncertainty/f6-shapes.json", dict(transfer=transfer, resamples=summaries))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
