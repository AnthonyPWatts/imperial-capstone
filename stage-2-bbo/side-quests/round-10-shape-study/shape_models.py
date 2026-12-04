"""Candidate response shapes for eight small sequential regression problems."""
from itertools import combinations
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.optimize import least_squares
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from study_data import DIMENSIONS
from cohort_advisory_bo import SETTINGS, fit_owner, owner_posterior
from cohort_surrogate_study import _regression_estimators
from weekly_peak_review import _make_model


def features(x, shape):
    if shape == "linear":
        return x
    if shape == "additive quadratic":
        return np.column_stack([x, x**2])
    if shape == "additive quartic":
        return np.column_stack([x**k for k in range(1, 5)])
    if shape == "multiaffine":
        return np.column_stack([np.prod(x[:, subset], axis=1)
                                for k in range(1, min(4, x.shape[1]) + 1)
                                for subset in combinations(range(x.shape[1]), k)])
    if shape == "symmetric quartic":
        # Power-sum products span the permutation-invariant polynomials through degree four.
        z = 2 * x - 1
        s1, s2, s3, s4 = [np.mean(z**k, axis=1) for k in range(1, 5)]
        return np.column_stack([s1, s2, s1**2, s3, s1*s2, s1**3, s4,
                                s1*s3, s2**2, s1**2*s2, s1**4])
    if shape == "sum index quartic":
        z = np.mean(2*x - 1, axis=1)
        return np.column_stack([z**k for k in range(1, 5)])
    if shape == "axis Fourier":
        return np.column_stack([x, *[wave(k*np.pi*x) for k in (1, 2, 3)
                                     for wave in (np.sin, np.cos)]])
    raise ValueError(f"Unknown feature map {shape}")


class Basis:
    def __init__(self, shape, alpha=0.0, link="identity"):
        self.shape, self.alpha, self.link = shape, alpha, link

    def fit(self, x, y):
        z = features(x, self.shape)
        self.sign = 1. if np.mean(y) >= 0 else -1.
        if self.link != "identity" and np.min(self.sign*y) <= 0:
            raise ValueError("Signed root and log links require one sign in the training data")
        if self.link == "log":
            target = np.log(self.sign*y)
        elif self.link == "root":
            target = np.sqrt(self.sign*y)
        else:
            target = y
        if self.alpha:
            self.model = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha)).fit(z, target)
        else:
            self.beta = np.linalg.lstsq(np.column_stack([np.ones(len(z)), z]), target, rcond=None)[0]
        return self

    def predict(self, x):
        z = features(x, self.shape)
        values = self.model.predict(z) if self.alpha else np.column_stack([np.ones(len(z)), z]) @ self.beta
        if self.link == "log":
            return self.sign * np.exp(np.clip(values, -100, 100))
        if self.link == "root":
            return self.sign * values**2
        return values


class FoldedSquare:
    """Fit y = sign * g(x)^2 while allowing the latent polynomial to cross zero."""
    def __init__(self, shape):
        self.shape = shape

    def fit(self, x, y):
        self.sign = 1. if np.mean(y) >= 0 else -1.
        if np.any(self.sign * y <= 0):
            raise ValueError("Folded square requires one output sign")
        self.scale = StandardScaler().fit(features(x, self.shape))
        z = self.scale.transform(features(x, self.shape))
        design = np.column_stack([np.ones(len(x)), z])
        root = np.sqrt(self.sign*y)
        ridge = np.diag([0.] + [1e-4]*z.shape[1])
        projection = np.linalg.solve(design.T @ design + ridge, design.T)
        rng = np.random.default_rng(203)
        median_index = x.mean(axis=1) - np.median(x.mean(axis=1))
        starts = np.column_stack([np.ones(len(x)), np.sign(median_index),
                                  np.sign((x - x.mean(axis=0)) @ rng.normal(size=(x.shape[1], 32)))])
        signs = np.where(starts < 0, -1., 1.)
        for _ in range(24):
            beta = projection @ (root[:, None] * signs)
            new_signs = np.where(design @ beta < 0, -1., 1.)
            if np.array_equal(new_signs, signs):
                break
            signs = new_signs
        beta = projection @ (root[:, None] * signs)
        error = ((np.abs(design @ beta) - root[:, None])**2).sum(axis=0) + 1e-4*(beta[1:]**2).sum(axis=0)
        self.beta = beta[:, np.argmin(error)]
        return self

    def predict(self, x):
        z = self.scale.transform(features(x, self.shape))
        return self.sign * (self.beta[0] + z @ self.beta[1:])**2


class PointSources:
    """Offset plus one or two signed Gaussian or inverse-quadratic point sources."""
    def __init__(self, count=1, radial="gaussian", anisotropic=False):
        self.count, self.radial, self.anisotropic = count, radial, anisotropic

    def evaluate(self, params, x, derivative=False):
        k, d = self.count, x.shape[1]
        amplitudes = params[1:1+k]
        centres = params[1+k:1+k+k*d].reshape(k, d)
        widths = np.exp(params[1+k+k*d:]).reshape(k, -1)
        delta = x[:, None] - centres
        terms = (delta / widths)**2
        squared = terms.sum(axis=2)
        if self.radial == "gaussian":
            bumps = np.exp(-.5*squared)
            slope = bumps
        else:
            bumps = 1 / (1 + squared)
            slope = 2 * bumps**2
        if not derivative:
            return params[0] + bumps @ amplitudes
        weighted = (slope * amplitudes)[:, :, None]
        centre_grad = weighted * delta / widths**2
        width_grad = weighted * terms
        if not self.anisotropic:
            width_grad = width_grad.sum(axis=2, keepdims=True)
        return np.column_stack([np.ones(len(x)), bumps, centre_grad.reshape(len(x), -1),
                                width_grad.reshape(len(x), -1)])

    def fit(self, x, y):
        k, d = self.count, x.shape[1]
        self.centre, self.scale = np.mean(y), max(np.std(y), 1e-15)
        target = (y - self.centre)/self.scale
        n_widths = k * (d if self.anisotropic else 1)
        lower = np.r_[-12., np.full(k,-15.), np.zeros(k*d), np.full(n_widths,np.log(.006))]
        upper = np.r_[12., np.full(k,15.), np.ones(k*d), np.full(n_widths,np.log(2.))]
        high, low = np.argmax(y), np.argmin(y)
        starts = [([high], .12), ([low], .3), ([high], .5)] if k == 1 else [
            ([high, low], .18), ([high, low], .45), ([high, np.argsort(y)[-2]], .10)]
        best = None
        for indices, width in starts:
            initial = np.r_[0., target[indices], x[indices].ravel(), np.full(n_widths,np.log(width))]
            fit = least_squares(lambda p: self.evaluate(p, x)-target, initial,
                                jac=lambda p: self.evaluate(p, x, True), bounds=(lower, upper),
                                max_nfev=220, ftol=1e-7, xtol=1e-7, gtol=1e-7)
            if best is None or fit.cost < best.cost:
                best = fit
        self.params, self.converged = best.x, bool(best.success)
        return self

    def predict(self, x):
        return self.centre + self.scale*self.evaluate(self.params, x)


class SmoothRadial:
    def fit(self, x, y):
        self.spline = RBFInterpolator(x, y, kernel="thin_plate_spline", smoothing=.005)
        return self

    def predict(self, x):
        return self.spline(x)


class GP:
    def __init__(self, function, family):
        self.f, self.family = function, family

    def fit(self, x, y):
        scales, noise, *_ = SETTINGS[self.f]
        if self.family == "owner":
            self.model = fit_owner(self.f, x, y)
        else:
            self.model = _make_model(x, y, scales, self.family, noise)
        return self

    def predict(self, x):
        if self.family == "owner":
            return owner_posterior(self.model, x)[0]
        model, centre, scale, _ = self.model
        return centre + scale*model.predict(x)


def model_bank(function):
    other = _regression_estimators(DIMENSIONS[function - 1])
    bank = {
        "Historical mean": ("Baseline", other["Pooled mean"]),
        "5-neighbour distance": ("Neighbours", other["5-NN distance weighting"]),
        "Linear ridge": ("Linear", other["Standard ridge"]),
        "Robust linear": ("Linear", make_pipeline(StandardScaler(), HuberRegressor(max_iter=500))),
        "Additive quadratic OLS": ("Polynomial", Basis("additive quadratic")),
        "Interacting quadratic ridge": ("Polynomial", other["Quadratic ridge"]),
        "Additive quartic ridge": ("Polynomial", Basis("additive quartic", .2)),
        "Multiaffine products": ("Polynomial", Basis("multiaffine", .2)),
        "Permutation-invariant quartic": ("Symmetric", Basis("symmetric quartic", .02)),
        "Quartic of coordinate mean": ("Symmetric", Basis("sum index quartic", .02)),
        "Additive cubic splines": ("Spline", make_pipeline(SplineTransformer(n_knots=4, degree=3,
                                    knots="uniform", include_bias=False), Ridge(alpha=.05))),
        "Thin-plate spline": ("Spline", SmoothRadial()),
        "Axis Fourier ridge": ("Periodic", Basis("axis Fourier", .2)),
        "One Gaussian source": ("Point source", PointSources()),
        "Elliptical Gaussian source": ("Point source", PointSources(anisotropic=True)),
        "Two signed Gaussian sources": ("Point source", PointSources(count=2)),
        "Inverse-quadratic source": ("Point source", PointSources(radial="inverse")),
        "GP Matérn 3/2": ("Gaussian process", GP(function, "Matérn 3/2")),
        "GP squared exponential": ("Gaussian process", GP(function, "RBF")),
        "RBF kernel ridge": ("Kernel", other["RBF kernel ridge"]),
        "Support vector regression": ("Kernel", other["SVR standard C=1"]),
        "Shallow tree": ("Tree", other["Depth-3 regression tree"]),
        "Random forest": ("Tree", other["Random forest"]),
        "Extra trees": ("Tree", ExtraTreesRegressor(n_estimators=80, min_samples_leaf=2, random_state=23, n_jobs=1)),
        "Gradient boosted trees": ("Tree", other["Shallow gradient boosting"]),
    }
    if function == 1:
        bank["Source-mean residual GP"] = ("Point source", GP(function, "owner"))
    if function in (3, 5, 7, 8):
        for shape in ("linear", "additive quadratic", "symmetric quartic"):
            for link in ("root", "log"):
                bank[f"{link} link / {shape}"] = ("Transformed", Basis(shape, .05, link))
        for shape in ("additive quadratic", "symmetric quartic"):
            bank[f"Signed latent square / {shape}"] = ("Transformed", FoldedSquare(shape))
    return bank
