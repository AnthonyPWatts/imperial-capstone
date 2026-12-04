"""Fit local bowls, ripples and positive mixtures of point sources from observations."""
import argparse
from itertools import product
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.optimize import least_squares
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from compare_surfaces import benchmark


class SourceMixture:
    """Positive elliptical Gaussians with individual amplitudes, axes and centres."""

    def __init__(self, count, log_loss, shrinkage=1., starts=8, seed=311):
        self.count, self.log_loss = count, log_loss
        self.shrinkage, self.starts, self.seed = shrinkage, starts, seed

    def field(self, x, params, gradient=False):
        k, d = self.count, x.shape[1]
        centre = params[k:k+k*d].reshape(k, d)
        radius = np.exp(params[k+k*d:]).reshape(k, d)
        delta = x[:, None, :] - centre
        distance = (delta/radius)**2
        components = params[:k] - .5*distance.sum(axis=2)
        total = logsumexp(components, axis=1)
        if gradient:
            weight = np.exp(components-total[:, None]) if self.log_loss else np.exp(components)
            return np.column_stack([weight, (weight[:, :, None]*delta/radius**2).reshape(len(x), -1),
                                    (weight[:, :, None]*distance).reshape(len(x), -1)])
        return total if self.log_loss else np.exp(total)

    def fit(self, x, y):
        self.sign = np.sign(y[0])
        if not (self.sign*y > 0).all():
            raise ValueError("Mixture requires a one-sign target")
        self.scale = max(abs(y))
        positive = abs(y)/self.scale
        target = np.log(positive) if self.log_loss else positive
        k, d = self.count, x.shape[1]
        lower = np.r_[np.full(k, -16.), np.full(k*d, -.25), np.full(k*d, np.log(.025))]
        upper = np.r_[np.full(k, 3.), np.full(k*d, 1.25), np.full(k*d, np.log(2.0))]
        # Weak shrinkage makes the many widths estimable on sparse early folds.
        centre_prior = np.r_[np.full(k, -1.), np.full(k*d, .5), np.full(k*d, np.log(.35))]
        penalty = np.r_[np.full(k, .005), np.full(k*d, .015), np.full(k*d, .015)]
        penalty *= self.shrinkage
        jac_penalty = np.diag(penalty)

        def residual(params):
            return np.r_[self.field(x, params)-target, penalty*(params-centre_prior)]

        def jacobian(params):
            return np.vstack([self.field(x, params, gradient=True), jac_penalty])

        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(self.starts):
            centres = [np.argmax(positive)]
            while len(centres) < k:
                distance = ((x[:, None]-x[centres])**2).sum(2).min(1)
                probability = (.03+positive)*distance
                centres.append(rng.choice(len(x), p=probability/probability.sum()))
            locations = np.clip(x[centres] + rng.normal(0, .04, (k, d)), 0, 1)
            widths = rng.uniform(.14, .53, (k, d))
            initial = np.r_[np.log(np.maximum(.05, positive[centres])), locations.ravel(), np.log(widths).ravel()]
            fit = least_squares(residual, initial, jac=jacobian, bounds=(lower, upper),
                                max_nfev=320, ftol=2e-9, xtol=2e-9, gtol=2e-9)
            if best is None or fit.cost < best.cost:
                best = fit
        self.params = best.x
        self.converged = bool(best.success)
        return self

    def predict(self, x):
        values = self.field(x, self.params)
        return self.sign*self.scale*(np.exp(values) if self.log_loss else values)


class Bowl:
    """One centre with learnt axis weights and an Lp or Euclidean shape."""

    def __init__(self, power, cone=False):
        self.power, self.cone = power, cone

    def field(self, x, params):
        d = x.shape[1]
        z = np.abs(x-params[1:1+d])**self.power @ np.exp(params[1+d:])
        if self.cone:
            z = np.maximum(z, 0)**(1/self.power)
        return params[0]-z

    def fit(self, x, y):
        self.mean, self.sd = y.mean(), max(y.std(), 1e-12)
        target = (y-self.mean)/self.sd
        d = x.shape[1]
        lower = np.r_[-30., np.full(d, -.5), np.full(d, -10.)]
        upper = np.r_[30., np.full(d, 1.5), np.full(d, 10.)]
        def residual(params):
            return np.r_[self.field(x, params)-target, .008*params[1+d:]]
        best = None
        for centre in [x[y.argmax()], x[np.argsort(y)[-min(5,len(y)):]].mean(0), np.full(d,.5)]:
            initial = np.r_[target.max(), centre, np.zeros(d)]
            fit = least_squares(residual, initial, bounds=(lower,upper), max_nfev=400)
            if best is None or fit.cost < best.cost:
                best = fit
        self.converged, self.params = bool(best.success), best.x
        return self

    def predict(self, x):
        return self.mean + self.sd*self.field(x,self.params)


class SharedFrequency:
    """A parabolic trend and a wave with a common frequency across coordinates."""

    def __init__(self, symmetric, penalty):
        self.symmetric, self.penalty = symmetric, penalty

    def design(self, x, frequency):
        z = 2*x-1
        blocks = [z, z**2, np.cos(2*np.pi*frequency*x), np.sin(2*np.pi*frequency*x)]
        if self.symmetric:
            blocks = [b.sum(1) for b in blocks]
        return np.column_stack([np.ones(len(x)), *blocks])

    def fit(self, x, y):
        best = None
        for frequency in np.linspace(.5, 10., 77):
            a = self.design(x,frequency)
            penalty = np.eye(a.shape[1])*self.penalty
            penalty[0,0] = 0
            beta = np.linalg.solve(a.T@a + penalty, a.T@y)
            loss = ((a@beta-y)**2).sum() + beta@penalty@beta
            if best is None or loss < best[0]:
                best = loss, frequency, beta
        _, self.frequency, self.beta = best
        return self

    def predict(self, x):
        return self.design(x, self.frequency)@self.beta


def regional_bank(function):
    bank = {name: ("Centred loss",Bowl(power,cone)) for name,power,cone in (
        ("Absolute-distance pyramid",1,False),("Anisotropic Euclidean cone",2,True),
        ("Axis-aligned parabolic bowl",2,False),("Flat-top quartic bowl",4,False))}
    for symmetric,penalty in product((False, True),(.03,.5)):
        label = "Shared axis" if symmetric else "Free axes"
        bank[f"{label} wave + bowl ({penalty})"] = ("Trend and wave",SharedFrequency(symmetric,penalty))
    if function in (3,7):
        for k,log in product((1,2,3,4),(True,False)):
            label = "log" if log else "raw"
            bank[f"{k} positive sources ({label} loss)"] = ("Source mixture",SourceMixture(k,log))
    return bank


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--functions", nargs="+", type=int, choices=range(1,9), default=[7,4,3,2,6])
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for f in args.functions:
            benchmark(f, bank=regional_bank, output="regional")

