"""Check symmetry, controlled corner probes, and whole-box bounds for fitted F5 shapes."""
from heapq import heappop, heappush
from itertools import count, product
from math import comb
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from shape_models import Basis, FoldedSquare
from study_data import PORTAL_MAX, RUNTIME, official, write_json


def bank():
    candidates = {}
    for shape in ("linear", "sum index quartic", "additive quadratic", "additive quartic",
                  "multiaffine", "symmetric quartic"):
        for alpha in (.005, .05, .5):
            for link in ("identity", "root", "log"):
                name = f"{shape} | {link} | ridge {alpha:g}"
                candidates[name] = Basis(shape, alpha, link)
        candidates[f"{shape} | folded square"] = FoldedSquare(shape)
    return candidates


def matrix_on_axis(matrix, values, axis):
    return np.moveaxis(np.tensordot(matrix, values, axes=(1, axis)), 0, axis)


def bernstein(model, degree=4):
    """Interpolate the fitted latent polynomial in a tensor Bernstein basis on the box."""
    t = np.linspace(0, 1, degree + 1)
    nodes = np.array(list(product(t * PORTAL_MAX, repeat=4)))
    # Fit adapters retain the latent polynomial; the score link is applied after bounding.
    from shape_models import features
    z = features(nodes, model.shape)
    if isinstance(model, FoldedSquare):
        values = model.beta[0] + model.scale.transform(z) @ model.beta[1:]
        link = "root"
    else:
        values = model.model.predict(z)
        link = model.link
    B = np.column_stack([comb(degree, j) * t**j * (1-t)**(degree-j) for j in range(degree+1)])
    inverse = solve(B, np.eye(len(B)))
    coeff = values.reshape((degree+1,)*4)
    for axis in range(4):
        coeff = matrix_on_axis(inverse, coeff, axis)
    return coeff, link


def restrict_half(coeff, axis):
    """de Casteljau subdivision at 1/2 along a single tensor axis."""
    triangle = np.moveaxis(coeff, axis, 0)
    left, right = [triangle[0]], [triangle[-1]]
    while len(triangle) > 1:
        triangle = (triangle[1:] + triangle[:-1])*.5
        left.append(triangle[0])
        right.append(triangle[-1])
    return np.moveaxis(np.stack(left),0,axis), np.moveaxis(np.stack(right[::-1]),0,axis)


def box_upper(coeff, link):
    low, high = coeff.min(), coeff.max()
    if link == "root":
        return max(low*low, high*high)
    if link == "log":
        return np.exp(np.clip(high,-100,100))
    return high


def bound_gain(model, incumbent, tolerance=.1, budget=10000):
    """Bound fitted score on the continuum, with a measured-coordinate/grid lower witness."""
    coeff, link = bernstein(model)
    corner = np.array(list(product((0.,PORTAL_MAX), repeat=4)))
    values = model.predict(np.vstack([corner, incumbent]))
    best_idx = int(values.argmax())
    best_point = np.vstack([corner, incumbent])[best_idx]
    best, reference = float(values[best_idx]), float(values[-1])
    serial = count()
    todo = [(-box_upper(coeff,link),next(serial),coeff,np.zeros(4),np.full(4,PORTAL_MAX))]
    visits = 0
    while todo and -todo[0][0] > best + tolerance and visits < budget:
        _, _, parent, lo, hi = heappop(todo)
        axis = int(np.argmax(hi-lo))
        mid = (lo[axis]+hi[axis])*.5
        for half, child in enumerate(restrict_half(parent, axis)):
            a, b = lo.copy(), hi.copy()
            if half == 0:
                b[axis] = mid
            else:
                a[axis] = mid
            upper = box_upper(child,link)
            if upper < best:
                continue
            point = ((a+b)*.5).round(6)
            lower = float(model.predict(point[None])[0])
            if lower > best:
                best, best_point = lower, point
            heappush(todo,(-upper,next(serial),child,a,b))
        visits += 1
    upper = max(best, -todo[0][0] if todo else best)
    return dict(reference=reference, lower_gain=best-reference, upper_gain=upper-reference,
                best_point=best_point.tolist(), visited=visits, tolerance=tolerance,
                gap_closed=bool(upper-best <= tolerance+1e-7))


def corner_arm(x,y,rounds):
    """Forecast each one-axis return from earlier one-axis returns, sharing slopes across axes."""
    anchor = x[np.argmax(y)]
    base = y.max()
    rows = []
    for i in np.flatnonzero(rounds > 0):
        offset = anchor-x[i]
        moved = np.flatnonzero(offset)
        if len(moved) != 1:
            continue
        axis, step = moved[0], offset.sum()
        prior = [r for r in rows if r["round"] < rounds[i]]
        pred = None
        if prior:
            # Predict loss per unit step, reducing order when little evidence exists.
            degree = min(2, len(prior)-1)
            p = np.polynomial.Polynomial.fit([r["step"] for r in prior], [r["slope"] for r in prior], degree) if degree else None
            slope = float(p(step)) if p is not None else prior[0]["slope"]
            pred = float(base-step*slope)
        rows.append(dict(round=int(rounds[i]), axis=int(axis+1), step=float(step),
                         slope=float((base-y[i])/step), actual=float(y[i]), predicted=pred))
    return rows


def main():
    x,y,r = official(5)
    folder = RUNTIME/"f5-structure"
    folder.mkdir(parents=True,exist_ok=True)
    fits = []
    groups = KMeans(n_clusters=4,random_state=281,n_init=20).fit_predict(x.round(6))
    splits = [("replay",c,r<=c,r>c) for c in range(10)]
    splits.extend(("spatial",int(g),groups!=g,groups==g) for g in np.unique(groups))
    for protocol, cutoff, train, test in splits:
        for name, model in bank().items():
            pred = model.fit(x[train],y[train]).predict(x[test])
            for idx,value in zip(np.flatnonzero(test),pred):
                fits.append((name,protocol,cutoff,int(idx),int(r[idx]),y[idx],value))
    frame = pd.DataFrame(fits,columns=["model","protocol","cutoff","row","round","actual","predicted"])
    frame.to_csv(folder/"predictions.csv",index=False)
    one = frame.query("protocol=='replay' and round==cutoff+1").copy()
    one["error"] = abs(one.actual-one.predicted)
    early = one[one["round"]<=6].groupby("model").error.mean()
    late = one[one["round"]>6].groupby("model").error.mean()
    spatial = frame[frame.protocol=="spatial"].copy()
    spatial["error"] = abs(spatial.actual-spatial.predicted)
    blocked = spatial.groupby("model").error.mean()
    picks = dict(early_choice=early.idxmin(), best_late_retrospective=late.idxmin(), spatial_choice=blocked.idxmin(),
                 simple_reference="symmetric quartic | root | ridge 0.05",
                 transformed_control="symmetric quartic | log | ridge 0.05")
    incumbent = x[y.argmax()]
    summary = []
    for name in dict.fromkeys(picks.values()):
        for label, train in [("all",np.ones(len(y),bool)),("starters",r==0),("through 6",r<=6),
                             ("omit corner return",r!=2),("omit mixed corner",r!=6)]:
            model = bank()[name].fit(x[train],y[train])
            bounds = bound_gain(model,incumbent)
            summary.append(dict(model=name,training=label,**bounds))
    ordered = np.all(x[:,None]<=x[None,:],axis=-1)&np.any(x[:,None]<x[None,:],axis=-1)
    reversal = y[:,None]-y[None,:]
    result=dict(picks=picks, models=len(early), bounds=summary, arms=corner_arm(x,y,r),
                ordered_pairs=int(ordered.sum()),violations=int((ordered&(reversal>0)).sum()),
                largest_reversal=float(reversal[ordered].max()))
    write_json(folder/"report.json",result)
    print("Shapes",len(early),"early choice",picks["early_choice"],"late MAE",late[picks["early_choice"]],flush=True)
    for row in summary:
        if row["training"]=="all":
            print(row["model"],row["lower_gain"],row["upper_gain"],row["visited"])


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
