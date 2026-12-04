"""Test transfer from earlier cohorts and bound peaks of learnt six-dimensional source mixtures."""
from hashlib import sha256
from heapq import heappop, heappush
from itertools import count
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from regional_shapes import Bowl, SourceMixture
from study_data import PORTAL_MAX, RUNTIME, official, write_json
from transfer_check import errors, external


def grid_folds(keys):
    """Keep every rounded coordinate in a single deterministic validation fold."""
    return np.array([int.from_bytes(sha256(",".join(str(int(k)) for k in key).encode()).digest()[:4],
                                    "big") % 4 for key in keys])


def positive_geometry(model, d):
    k = model.count
    assert model.sign > 0
    p = model.params
    return model.scale*np.exp(p[:k]), p[k:k+k*d].reshape(k,d), np.exp(p[k+k*d:]).reshape(k,d)


def bound_peak(model, incumbent, tolerance=.0005, max_boxes=90000):
    """A legal grid witness and an upper bound valid throughout the continuous box."""
    d = len(incumbent)
    amp, loc, width = positive_geometry(model,d)
    half = np.full(d,.5)
    def value(x):
        return np.sum(amp*np.exp(-.5*(((x-loc)/width)**2).sum(1)))
    def negative_and_gradient(x):
        delta = x-loc
        bumps=amp*np.exp(-.5*((delta/width)**2).sum(1))
        return -bumps.sum(), (bumps[:,None]*delta/width**2).sum(0)
    def upper(lo,hi):
        distance=np.maximum(np.maximum(lo-loc,loc-hi),0.)
        highest=amp*np.exp(-.5*((distance/width)**2).sum(1))
        far=np.maximum(abs(lo-loc),abs(hi-loc))
        lowest=amp*np.exp(-.5*((far/width)**2).sum(1))
        midpoint=(lo+hi)*.5
        h=(hi-lo)*.5
        negative,negative_grad=negative_and_gradient(midpoint)
        # Bound the Hessian in coordinates scaled to a unit box. A diagonal
        # majorant follows from 2*abs(u_i*u_j) <= u_i**2 + u_j**2.
        factors=far/width**2*h
        scaled_upper=factors.T@(highest[:,None]*factors)
        q=scaled_upper.sum(1)-np.sum(lowest[:,None]*(h/width)**2,axis=0)
        linear=abs(negative_grad)*h
        step=np.ones_like(q)
        concave=q<0
        step[concave]=np.minimum(1.,linear[concave]/(-q[concave]))
        taylor=-negative+np.sum(linear*step+.5*q*step**2)
        return float(min(highest.sum(),taylor)+1e-12*(1+highest.sum()))
    best_point=incumbent.copy()
    lower=value(best_point)
    seeds=[incumbent, half, *loc]
    for start in seeds:
        fit=minimize(negative_and_gradient,np.clip(start,0,PORTAL_MAX),jac=True,
                     method="L-BFGS-B", bounds=[(0,PORTAL_MAX)]*d,
                     options=dict(ftol=1e-15,gtol=1e-10,maxiter=700))
        candidate=np.clip(np.round(fit.x,6),0,PORTAL_MAX)
        score=value(candidate)
        if score>lower:
            best_point,lower=candidate,score
    lo,hi=np.zeros(d),np.full(d,PORTAL_MAX)
    order=count()
    queue=[(-upper(lo,hi),next(order),lo,hi)]
    visited=0
    while queue and visited<max_boxes and -queue[0][0] > lower+tolerance:
        _,_,lo,hi=heappop(queue)
        visited+=1
        # Bisect an axis with large effect near a component able to contribute in this box.
        distance=np.maximum(np.maximum(lo-loc,loc-hi),0.)
        contributions=amp*np.exp(-.5*((distance/width)**2).sum(1))
        axis=int(np.argmax((hi-lo)*np.sum(contributions[:,None]/width,axis=0)))
        mid=(lo[axis]+hi[axis])*.5
        low_hi,high_lo=hi.copy(),lo.copy()
        low_hi[axis],high_lo[axis]=mid,mid
        for left,right in ((lo,low_hi),(high_lo,hi)):
            ceiling=upper(left,right)
            if ceiling>lower:
                candidate=np.clip(np.round((left+right)*.5,6),0,PORTAL_MAX)
                score=value(candidate)
                if score>lower:
                    best_point,lower=candidate,score
                if ceiling>lower:
                    heappush(queue,(-ceiling,next(order),left,right))
    ceiling=max(lower,-queue[0][0]) if queue else lower
    return dict(point=best_point.tolist(), lower=float(lower), upper=float(ceiling),
                gap=float(ceiling-lower),incumbent_model=float(value(incumbent)), boxes=visited,
                tolerance=tolerance,within_tolerance=bool(ceiling-lower<=tolerance+1e-12))


def choices(f):
    if f==7:
        return {f"{k} sources ({loss} loss)":SourceMixture(k,loss=="log") for k in (1,2,3,4)
                for loss in ("raw","log")}
    return {f"Centred {name}":Bowl(power,cone) for name,power,cone in (
        ("pyramid",1,False),("Euclidean cone",2,True),("quadratic",2,False),("quartic",4,False))}


def main():
    report=[]
    for f in (7,6,4):
        x,y,r=official(f)
        _,_,archive,cols=external(f)
        xa,ya=archive[cols].to_numpy(),archive.y.to_numpy()
        groups=grid_folds(archive.index)
        results=[]
        for name,model in choices(f).items():
            out=np.zeros(len(ya))
            for g in range(4):
                train=groups!=g
                assert train.any() and (~train).any()
                out[~train]=model.fit(xa[train],ya[train]).predict(xa[~train])
            model.fit(xa,ya)
            full_pred=model.predict(x)
            results.append(dict(model=name,external_cv=errors(ya,out),
                                official_all=errors(y,full_pred),official_returns=errors(y[r>0],full_pred[r>0])))
        selected=min(results,key=lambda v:v["external_cv"]["mae"])["model"]
        m=choices(f)[selected].fit(np.vstack([xa,x]),np.r_[ya,y])
        best=x[y.argmax()]
        if f==7:
            peak=bound_peak(m,best)
        else:
            d=len(best)
            centre=np.clip(m.params[1:1+d],0,PORTAL_MAX).round(6)
            peak=dict(point=centre.tolist(),upper=float(m.predict(centre[None])[0]),
                      incumbent_model=float(m.predict(best[None])[0]))
        report.append(dict(function=f,external_rows=len(ya),selected=selected,models=results,pooled_peak=peak))
        print(f,selected,peak,flush=True)
    write_json(RUNTIME/"transfer/archived-training.json",report)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

