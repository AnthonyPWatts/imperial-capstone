"""Screen fixed benchmark identities against official starters and rounds 1–10."""
import argparse
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from itertools import permutations
from pathlib import Path

import ioh
import numpy as np
from scipy.optimize import least_squares, rosen

from hartmann6 import CENTRES, PRECISIONS, WEIGHTS, score
from study_data import HERE, official, write_json


TOLERANCE = 1e-12


@dataclass
class Benchmark:
    name: str
    evaluate: Callable[[np.ndarray], np.ndarray]
    lower: float | list[float]
    upper: float | list[float]
    ordered: bool = False


def ackley(x):
    radius = np.sqrt((x**2).mean(axis=1))
    waves = np.cos(2 * np.pi * x).mean(axis=1)
    return 20 + np.e - 20 * np.exp(-0.2 * radius) - np.exp(waves)


def levy(x):
    w = 1 + (x - 1) / 4
    interior = (w[:, :-1] - 1)**2 * (1 + 10 * np.sin(np.pi * w[:, :-1] + 1)**2)
    return (np.sin(np.pi * w[:, 0])**2 + interior.sum(axis=1)
            + (w[:, -1] - 1)**2 * (1 + np.sin(2 * np.pi * w[:, -1])**2))


def salomon(x):
    radius = np.linalg.norm(x, axis=1)
    return 1 - np.cos(2*np.pi*radius) + .1*radius


def goldstein_price(x):
    a, b = x.T
    first = 1 + (a+b+1)**2 * (19-14*a+3*a*a-14*b+6*a*b+3*b*b)
    second = 30 + (2*a-3*b)**2 * (18-32*a+12*a*a+48*b-36*a*b+27*b*b)
    return first * second


def branin(x):
    a, b = x.T
    valley = b - 5.1 * a**2 / (4 * np.pi**2) + 5*a/np.pi - 6
    return valley**2 + 10 * (1 - 1/(8*np.pi)) * np.cos(a) + 10


def colville(x):
    a, b, c, d = x.T
    return (100*(a*a-b)**2 + (a-1)**2 + (c-1)**2 + 90*(c*c-d)**2
            + 10.1*((b-1)**2 + (d-1)**2) + 19.8*(b-1)*(d-1))


def powell(x):
    a, b, c, d = x.T
    return (a+10*b)**2 + 5*(c-d)**2 + (b-2*c)**4 + 10*(a-d)**4


def shekel(x, terms):
    a = np.array([4, 1, 8, 6, 3, 2, 5, 8, 6, 7.0])
    b = np.array([4, 1, 8, 6, 7, 9, 3, 1, 2, 3.6])
    centres = np.column_stack([a, b, a, b])[:terms]
    widths = np.array([.1, .2, .2, .4, .4, .6, .3, .7, .5, .5])[:terms]
    return -(1 / (widths + ((x[:, None, :] - centres)**2).sum(axis=2))).sum(axis=1)


def hartmann(x):
    d = x.shape[1]
    if d == 6:
        return -score(x)
    if d == 3:
        precisions = np.array([[3, 10, 30], [.1, 10, 35], [3, 10, 30], [.1, 10, 35]])
        centres = 1e-4 * np.array([[3689, 1170, 2673], [4699, 4387, 7470],
                                   [1091, 8732, 5547], [381, 5743, 8828]])
    elif d == 4:
        precisions, centres = PRECISIONS[:, :4], CENTRES[:, :4]
    else:
        raise ValueError("Hartmann requires 3, 4 or 6 inputs")
    distance = (precisions * (x[:, None, :] - centres)**2).sum(axis=2)
    value = -(WEIGHTS * np.exp(-distance)).sum(axis=1)
    return (1.1 + value) / .839 if d == 4 else value


def catalog(d):
    axes = np.arange(1, d+1)
    common = [
        Benchmark("Sphere", lambda x: (x**2).sum(axis=1), -5.12, 5.12),
        Benchmark("Sum squares", lambda x: (axes*x**2).sum(axis=1), -10, 10, True),
        Benchmark("Sum of different powers", lambda x: (abs(x)**(axes+1)).sum(axis=1), -1, 1, True),
        Benchmark("Manhattan distance", lambda x: abs(x).sum(axis=1), -1, 1),
        Benchmark("Euclidean distance", lambda x: np.linalg.norm(x, axis=1), -1, 1),
        Benchmark("Gaussian radial peak", lambda x: np.exp(-(x**2).sum(axis=1)), -1, 1),
        Benchmark("Schwefel 2.21", lambda x: abs(x).max(axis=1), -100, 100),
        Benchmark("Schwefel 2.22", lambda x: abs(x).sum(axis=1) + abs(x).prod(axis=1), -10, 10),
        Benchmark("Ackley", ackley, -32.768, 32.768),
        Benchmark("Salomon", salomon, -100, 100),
        Benchmark("Rastrigin", lambda x: (x**2 + 10*(1-np.cos(2*np.pi*x))).sum(axis=1), -5.12, 5.12),
        Benchmark("Rosenbrock", lambda x: rosen(x.T), -5, 10, True),
        Benchmark("Dixon-Price", lambda x: (x[:, 0]-1)**2
                  + (axes[1:]*(2*x[:, 1:]**2-x[:, :-1])**2).sum(axis=1), -10, 10, True),
        Benchmark("Trid", lambda x: ((x-1)**2).sum(axis=1)-(x[:, 1:]*x[:, :-1]).sum(axis=1),
                  -d**2, d**2, True),
        Benchmark("Levy", levy, -10, 10, True),
        Benchmark("Griewank", lambda x: 1+(x**2).sum(axis=1)/4000
                  - np.cos(x/np.sqrt(axes)).prod(axis=1), -600, 600, True),
        Benchmark("Styblinski-Tang", lambda x: .5*(x**4-16*x**2+5*x).sum(axis=1), -5, 5),
        Benchmark("Michalewicz", lambda x: -(np.sin(x)*np.sin(axes*x**2/np.pi)**20).sum(axis=1),
                  0, np.pi, True),
        Benchmark("Schwefel 2.26", lambda x: 418.9829*d-(x*np.sin(np.sqrt(abs(x)))).sum(axis=1),
                  -500, 500),
        Benchmark("Zakharov", lambda x: (x**2).sum(axis=1)+(.5*(x@axes))**2+(.5*(x@axes))**4,
                  -5, 10, True),
    ]
    if d in (2, 3):
        common += [
            Benchmark("Forrester (one axis)", lambda x: (6*x[:, 0]-2)**2*np.sin(12*x[:, 0]-4), 0, 1, True),
            Benchmark("Gramacy-Lee 2012 (one axis)", lambda x: 5*np.pi*np.sinc(10*x[:, 0])
                      + (x[:, 0]-1)**4, .5, 2.5, True),
        ]
    if d == 2:
        return common + [
            Benchmark("Branin", branin, [-5, 0], [10, 15], True),
            Benchmark("Goldstein-Price", goldstein_price, -2, 2, True),
            Benchmark("Picheny log Goldstein-Price", lambda x: (np.log(goldstein_price(4*x-2))-8.693)/2.427,
                      0, 1, True),
            Benchmark("Six-hump camel", lambda x: (4-2.1*x[:, 0]**2+x[:, 0]**4/3)*x[:, 0]**2
                      + x.prod(axis=1) + (4*x[:, 1]**2-4)*x[:, 1]**2, [-3, -2], [3, 2], True),
            Benchmark("Himmelblau", lambda x: (x[:, 0]**2+x[:, 1]-11)**2
                      + (x[:, 0]+x[:, 1]**2-7)**2, -5, 5, True),
            Benchmark("Drop-wave", lambda x: -(1+np.cos(12*np.linalg.norm(x, axis=1)))
                      / (2+.5*(x**2).sum(axis=1)), -5.12, 5.12),
        ]
    if d == 3:
        return common + [
            Benchmark("Hartmann-3", hartmann, 0, 1, True),
            Benchmark("Ishigami", lambda x: np.sin(x[:, 0])*(1+.1*x[:, 2]**4)
                      + 7*np.sin(x[:, 1])**2, -np.pi, np.pi, True),
        ]
    if d == 4:
        return common + [
            Benchmark("Hartmann-4", hartmann, 0, 1, True),
            Benchmark("Colville", colville, -10, 10, True),
            Benchmark("Powell singular", powell, -4, 5, True),
            Benchmark("Power sum", lambda x: sum(((x**k).sum(axis=1)-target)**2
                      for k, target in enumerate([8, 18, 44, 114], 1)), 0, 4),
            *[Benchmark(f"Shekel-{m}", partial(shekel, terms=m), 0, 10, True) for m in (5, 7, 10)],
        ]
    if d == 5:
        return common + [
            Benchmark("Friedman 1", lambda x: 10*np.sin(np.pi*x[:, 0]*x[:, 1])
                      + 20*(x[:, 2]-.5)**2+10*x[:, 3]+5*x[:, 4], 0, 1, True),
        ]
    raise ValueError(f"No catalogue for dimension {d}")


def mapped_points(x, benchmark, function):
    d = x.shape[1]
    maps = [("raw", 0, 1), ("centred", -.5, .5), ("symmetric", -1, 1),
            ("reference box", benchmark.lower, benchmark.upper)]
    if function == 4:
        maps.extend([("x - 0.4", -.4, .6), ("10(x - 0.4)", -4, 6)])
    seen = set()
    for label, low, high in maps:
        lo, hi = np.broadcast_to(low, d), np.broadcast_to(high, d)
        key = (tuple(lo), tuple(hi))
        if key in seen:
            continue
        seen.add(key)
        orders = permutations(range(d)) if benchmark.ordered else [tuple(range(d))]
        for order in orders:
            axes = "" if order == tuple(range(d)) else " axes " + "".join(str(i+1) for i in order)
            yield label + axes, lo + (hi-lo)*x[:, order]


def predictions(x, function):
    for benchmark in catalog(x.shape[1]):
        for mapping, points in mapped_points(x, benchmark, function):
            yield benchmark.name, mapping, benchmark.evaluate(points)
    for code, name in ioh.problem.BBOB.problems.items():
        for instance in range(1, 16):
            problem = ioh.get_problem(code, instance=instance, dimension=x.shape[1],
                                      problem_class=ioh.ProblemClass.BBOB)
            for label, points in (("raw", x), ("reference box", 10*x-5)):
                value = np.asarray(problem(points))
                mapping = f"instance {instance}, {label}"
                yield f"BBOB {code:02d} {name}", mapping, value
                yield f"BBOB {code:02d} {name}", mapping + ", optimum subtracted", value-problem.optimum.y



def output_forms(values, square):
    yield "f", values
    if values.min() < 0 < values.max():
        yield "|f|", abs(values)
    if square:
        yield "f²", values**2


def affine_prediction(values, y, starters):
    """Fit two output parameters using starter rows, with stable centring."""
    mean = values[starters].mean()
    centred = values - mean
    scale = np.max(abs(centred[starters]))
    if scale == 0:
        return None
    z = centred / scale
    z0, y0 = z[starters], y[starters]
    slope = z0 @ (y0-y0.mean()) / (z0 @ z0)
    return y0.mean() + slope*z, float(slope/scale), float(y0.mean()-slope*mean/scale)


def audit(fields, y, rounds, *, square=False):
    starters = rounds == 0
    weekly = ~starters
    best_fixed, best_affine = None, None
    best_per_formula = {}
    fixed_hits, affine_hits = [], []
    fixed_count = affine_count = 0
    for name, mapping, raw in fields:
        if raw.shape != y.shape or not np.isfinite(raw).all():
            raise ValueError(f"Invalid predictions for {name} on {mapping}")
        for form, values in output_forms(raw, square):
            for sign in (1, -1):
                errors = abs(sign*values-y)
                largest = float(errors.max())
                fixed_count += 1
                best_per_formula[name] = min(largest, best_per_formula.get(name, np.inf))
                if best_fixed is None or largest < best_fixed["max_error"] or largest <= TOLERANCE:
                    record = dict(formula=name, mapping=mapping, output=("-" if sign < 0 else "")+form,
                                  max_error=largest, starter_max=float(errors[starters].max()),
                                  weekly_max=float(errors[weekly].max()))
                    if best_fixed is None or largest < best_fixed["max_error"]:
                        best_fixed = record
                    if largest <= TOLERANCE:
                        fixed_hits.append(record)
            calibrated = affine_prediction(values, y, starters)
            if calibrated is None:
                continue
            affine_count += 1
            fitted, slope, offset = calibrated
            errors = abs(fitted-y)
            starter_error = float(errors[starters].max())
            if best_affine is None or starter_error < best_affine["starter_max"] or starter_error <= TOLERANCE:
                record = dict(formula=name, mapping=mapping, output=form, slope=slope, offset=offset,
                              starter_max=starter_error, weekly_max=float(errors[weekly].max()))
                if best_affine is None or starter_error < best_affine["starter_max"]:
                    best_affine = record
                if max(starter_error, record["weekly_max"]) <= TOLERANCE:
                    affine_hits.append(record)
    return dict(starters=int(starters.sum()), weekly=int(weekly.sum()), formulas=len(best_per_formula),
                fixed_tests=fixed_count, affine_tests=affine_count, best_fixed=best_fixed,
                best_affine_by_starters=best_affine, fixed_matches=fixed_hits, affine_matches=affine_hits,
                smallest_max_error_by_formula=best_per_formula)


def shifted_f4(x, y, rounds):
    """Explore location and length scale, then check the ten untouched weekly outputs."""
    train = rounds == 0
    x0, y0 = x[train], y[train]
    centres = [np.full(4, .4), x0[np.argsort(y0)[-3:]].mean(axis=0)]
    bounds = (np.r_[np.zeros(4), np.log(.05)], np.r_[np.ones(4), np.log(30.)])
    use = {"Gaussian radial peak", "Ackley", "Rastrigin", "Salomon", "Shekel-5", "Shekel-7", "Shekel-10"}
    records = {}
    for bench in catalog(4):
        if bench.name not in use:
            continue
        # The first Shekel well is at (4,4,4,4). The other shapes are centred at zero.
        anchor = 4 if bench.name.startswith("Shekel") else 0

        def values(points, params):
            return bench.evaluate(anchor + (points-params[:4])*np.exp(params[4]))

        def coefficients(params):
            field = values(x0, params)
            return np.linalg.lstsq(np.column_stack((field, np.ones_like(field))), y0, rcond=None)[0]

        def residual(params):
            slope, offset = coefficients(params)
            return slope*values(x0, params) + offset - y0

        fits = [least_squares(residual, np.r_[centre, np.log(scale)], bounds=bounds, max_nfev=500)
                for centre in centres for scale in (.3, 1., 3., 10.)]
        best = min(fits, key=lambda fit: fit.cost)
        slope, offset = coefficients(best.x)
        errors = abs(slope*values(x, best.x) + offset - y)
        records[bench.name] = dict(centre=best.x[:4].tolist(), scale=float(np.exp(best.x[4])),
                                   slope=float(slope), offset=float(offset),
                                   converged=sum(bool(fit.success) for fit in fits), starts=len(fits),
                                   starter_rmse=float(np.sqrt(np.mean(errors[train]**2))),
                                   starter_max=float(errors[train].max()),
                                   weekly_max=float(errors[~train].max()))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "benchmark_screen.json")
    parser.add_argument("--check-repeats", action="store_true",
                        help="Also print repeat spreads from the separately pinned cohort archives")
    args = parser.parse_args()
    results = {}
    x, y, rounds = official(7)
    control = audit([("Hartmann-6", "raw", hartmann(x))], y, rounds)
    if [row["output"] for row in control["fixed_matches"]] != ["-f"]:
        raise AssertionError("The identity screen failed to recover the F7 positive control")
    for f in (2, 3, 4, 6):
        x, y, rounds = official(f)
        results[str(f)] = audit(predictions(x, f), y, rounds, square=f == 3)
        if f == 4:
            results[str(f)]["shifted_fits"] = shifted_f4(x, y, rounds)
    write_json(args.output, dict(absolute_tolerance=TOLERANCE, f7_control=control, functions=results))
    for f, result in results.items():
        best = result["best_fixed"]
        print(f"F{f}: {len(result['fixed_matches'])} fixed matches; "
              f"{len(result['affine_matches'])} calibrated matches; "
              f"smallest maximum error {best['max_error']:.8g} ({best['formula']})")
    if args.check_repeats:
        from transfer_check import archive_rows
        for f in (2, 3, 4, 6):
            d = official(f)[0].shape[1]
            axes = [f"x{i+1}" for i in range(d)]
            for source, frame in archive_rows(f).groupby("source"):
                groups = frame.groupby(axes).y.agg(["min", "max", "count"])
                repeats = groups[groups["count"] > 1]
                spreads = repeats["max"] - repeats["min"]
                if len(spreads):
                    print(f"F{f} {source}: {int((spreads > 2*TOLERANCE).sum())}/{len(spreads)} "
                          f"repeat groups differ by more than twice tolerance; largest spread {spreads.max():.8g}")
                else:
                    print(f"F{f} {source}: no repeated coordinates")


if __name__ == "__main__":
    main()


