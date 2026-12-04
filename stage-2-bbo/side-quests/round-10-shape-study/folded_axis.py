"""Test whether a shared one-coordinate response can explain a folded output scale."""
import itertools
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import Legendre, legvander
from scipy.linalg import qr, solve_triangular
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from study_data import PORTAL_MAX, RUNTIME, official, write_json


def design(x, degree):
    axis_features = legvander(2*x/PORTAL_MAX-1, degree)[:, :, 1:]
    return np.column_stack([np.ones(len(x)), axis_features.sum(axis=1)])


class FoldedAxis:
    """Fit sign * |intercept + sum_j g(x_j)|^power; g is a shared Legendre polynomial."""
    def __init__(self, degree, power):
        self.degree, self.power = degree, power

    def fit(self, x, y):
        self.sign = np.sign(y[0])
        if not (self.sign*y > 0).all():
            raise ValueError("A one-sign target is required")
        a = design(x,self.degree)
        dimension = a.shape[1]
        if np.linalg.matrix_rank(a) != dimension or len(a) < dimension:
            raise ValueError("Unidentifiable shared-axis fit")
        root = abs(y)**(1/self.power)
        # Try every sign assignment on a well-conditioned determining set of rows.
        # The overall sign is free. An exactly fitting solution must be among these.
        pivot = qr(a.T,mode="economic",pivoting=True)[2][:dimension]
        signs = 1 - 2*((np.arange(1 << (dimension-1))[:,None] >> np.arange(dimension)) & 1)
        coeff = np.linalg.solve(a[pivot], (root[pivot]*signs).T)
        inverse = np.linalg.pinv(a)
        for _ in range(12):
            signed = np.where(a@coeff < 0,-1.,1.)*root[:,None]
            updated = inverse@signed
            if np.array_equal(updated,coeff):
                break
            coeff = updated
        loss = np.sum((np.abs(a@coeff)-root[:,None])**2,axis=0)
        self.beta = coeff[:,np.argmin(loss)]
        self.signed_root = np.where(a@self.beta < 0,-1.,1.)*root
        return self

    def predict(self,x):
        return self.sign*np.abs(design(x,self.degree)@self.beta)**self.power


def square_grid_peak(beta,d):
    """Exact legal-grid maximiser for positive squared-additive surfaces."""
    polynomial = Legendre(np.r_[0.,beta[1:]])
    stationary = polynomial.deriv().roots()
    z = stationary.real[(abs(stationary.imag)<1e-8)&(abs(stationary.real)<=1)]
    x = (z+1)*PORTAL_MAX/2
    ticks = np.unique(np.clip(np.r_[0.,999999.,np.floor(x*1e6),np.ceil(x*1e6)],0,999999))
    axis = ticks/1e6
    value = polynomial(2*axis/PORTAL_MAX-1)
    locations = [np.argmin(value),np.argmax(value)]
    scores = (beta[0]+d*value[locations])**2
    winner = np.argmax(scores)
    return np.full(d,axis[locations[winner]]),float(scores[winner])


def f5_uncertainty(x,y,rounds):
    degree, n_draws = 4, 4096
    model=FoldedAxis(degree,2).fit(x,y)
    a=design(x,degree)
    _,r=np.linalg.qr(a,mode="reduced")
    rss=np.sum((a@model.beta - model.signed_root)**2)
    rng=np.random.default_rng(201005)
    scales=np.sqrt(rss/rng.chisquare(len(a)-len(model.beta), n_draws))
    offsets=solve_triangular(r,rng.standard_normal((len(model.beta),n_draws))).T
    samples=model.beta + scales[:,None]*offsets
    best=x[y.argmax()]
    best_design=design(best[None],degree)[0]
    points, gaps=[],[]
    for beta in samples:
        point,maximum=square_grid_peak(beta,x.shape[1])
        points.append(point)
        gaps.append(max(0.,maximum-(best_design@beta)**2))
    jackknife=[]
    for i in range(len(y)):
        mask=np.arange(len(y))!=i
        m=FoldedAxis(degree,2).fit(x[mask],y[mask])
        peak,score=square_grid_peak(m.beta,x.shape[1])
        jackknife.append(dict(omitted=int(i),peak=peak.tolist(),predicted_score=score,
                              held_error=float(m.predict(x[i:i+1])[0]-y[i])))
    return dict(model="shared quartic with a signed latent square",draws=n_draws,
                exact_corner=int(np.all(np.array(points)==best,axis=1).sum()),
                within_100=int((np.array(gaps)<=100).sum()),max_gain_draw=float(max(gaps)),
                residual_df=len(a)-len(model.beta),latent_residual_sd=float(np.sqrt(rss/(len(a)-len(model.beta)))),
                jackknife=jackknife)


def main():
    folder=RUNTIME/"folded-axis"
    folder.mkdir(parents=True,exist_ok=True)
    rows=[]; full=[]
    for f in (5,3,7,8):
        x,y,r=official(f)
        groups=KMeans(n_clusters=4,random_state=281,n_init=20).fit_predict(x.round(6))
        splits=[("replay",c,r<=c,r>c) for c in range(10)]
        splits += [("spatial",g,groups!=g,groups==g) for g in range(4)]
        for degree,power in itertools.product((1,2,3,4,5,6,7),(1,2,3,4)):
            model=FoldedAxis(degree,power)
            for protocol,cutoff,train,test in splits:
                pred=model.fit(x[train],y[train]).predict(x[test])
                for i,v in zip(np.flatnonzero(test),pred):
                    rows.append((f,degree,power,protocol,cutoff,int(i),int(r[i]),y[i],v))
            model.fit(x,y)
            full.append(dict(function=f,degree=degree,power=power,coef=model.beta.tolist(),
                             train_rmse=float(np.mean((model.predict(x)-y)**2)**.5)))
        if f==5:
            write_json(folder/"f5-grid.json",f5_uncertainty(x,y,r))
    table=pd.DataFrame(rows,columns=["function","degree","power","protocol","cutoff","row","round","actual","predicted"])
    table.to_csv(folder/"predictions.csv",index=False)
    write_json(folder/"models.json",full)
    print("Completed",len(full),"full fits and",len(table),"validation predictions.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
