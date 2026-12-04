"""Challenge peak estimates with noisy GP surfaces and coordinate-resampled F6 pyramids."""
import os

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var]="1"

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.spatial.distance import cdist
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

from archived_training import grid_folds
from regional_shapes import Bowl
from study_data import PORTAL_MAX, RUNTIME, TOLERANCES, official, write_json
from transfer_check import errors, external


class ResidualGP:
    def __init__(self, length, noise, mean="flat", link="identity"):
        self.length,self.noise,self.mean,self.link=length,noise,mean,link

    def prior(self,x):
        if self.mean=="flat":
            return np.ones((len(x),1))
        return np.column_stack([np.ones(len(x)),x,x**2])

    def kernel(self,x,z):
        dist=cdist(x,z)*np.sqrt(3.)/self.length
        return (1+dist)*np.exp(-dist)

    def fit(self,x,y):
        self.x=x
        if self.link=="negative square":
            if not np.all(y<0):
                raise ValueError("Negative-square training link requires negative measurements")
            y=np.sqrt(-y)
        a=self.prior(x)
        self.beta=np.linalg.lstsq(a,y,rcond=None)[0]
        residual=y-a@self.beta
        self.scale=max(float(np.std(residual)),1e-10)
        k=self.kernel(x,x)
        k.flat[::len(k)+1]+=self.noise**2+1e-9
        self.chol=cho_factor(k,lower=True)
        self.alpha=cho_solve(self.chol,residual/self.scale)
        return self

    def latent(self,x):
        k=self.kernel(x,self.x)
        mu=self.prior(x)@self.beta + self.scale*(k@self.alpha)
        return mu,k

    def predict(self,x):
        mu,k=self.latent(x)
        if self.link=="negative square":
            # Integrate a squared Gaussian latent at each prediction.
            var=np.maximum(1-np.sum(k*cho_solve(self.chol,k.T).T,axis=1),0.)
            return -mu**2 - self.scale**2*var
        return mu

    def sample(self,x,draws,seed):
        mu,k=self.latent(x)
        v=solve_triangular(self.chol[0],k.T,lower=True)
        cov=self.kernel(x,x)-v.T@v
        cov=(cov+cov.T)*.5
        cov.flat[::len(cov)+1]+=1e-9
        samples=mu[:,None]+self.scale*cholesky(cov,lower=True)@np.random.default_rng(seed).standard_normal((len(x),draws))
        return -samples**2 if self.link=="negative square" else samples


def candidate_set(point,x,y,archive,archive_y,f):
    d=len(point)
    points=[point]
    keys={tuple(point.round(6))}
    def append(values):
        for value in np.clip(values,0,PORTAL_MAX).round(6):
            if tuple(value) not in keys:
                points.append(value)
                keys.add(tuple(value))
    from itertools import product
    append(x)
    append(archive[np.argsort(archive_y)[-15:]])
    append(list(product((0.,PORTAL_MAX),repeat=d)))
    rng=qmc.Sobol(d,scramble=True,seed=3040+f).random_base2(9)
    append(rng[:128])
    append(point+.08*(2*rng[:64]-1))
    split=len(points)
    append(rng[128:])
    for span in (.015,.16,.32):
        append(point+span*(2*rng[:96]-1))
    return np.array(points),split


def gp_study(f):
    x,y,r=official(f)
    point=x[y.argmax()]
    _,_,arc,cols=external(f)
    xa,ya=arc[cols].to_numpy(),arc.y.to_numpy()
    groups=grid_folds(arc.index)
    candidates,split=candidate_set(point,x,y,xa,ya,f)
    forms=["flat","quadratic"] if f==4 else ["flat"]
    links=["identity","negative square"] if f==3 else ["identity"]
    results=[]
    for mean in forms:
        for link in links:
            for length in (.07,.18,.40):
                for noise in (.02,.15,.4):
                    m=ResidualGP(length,noise,mean,link)
                    val=np.zeros(len(ya))
                    for group in range(4):
                        train=groups!=group
                        val[~train]=m.fit(xa[train],ya[train]).predict(xa[~train])
                    test=m.fit(xa,ya).predict(x)
                    results.append(dict(mean=mean,link=link,length=length,noise=noise,
                                        archive_cv=errors(ya,val)["mae"],official_returns=errors(y[r>0],test[r>0])["mae"]))
    out=[]
    for mean in forms:
        for link in links:
            family=[s for s in results if s["mean"]==mean and s["link"]==link]
            best=min(family,key=lambda s:s["archive_cv"])
            # The adjacent length and a different noise level give interpretable sensitivity cases.
            variants=[best, min((s for s in family if s["length"]!=best["length"]),key=lambda s:s["archive_cv"]),
                      min((s for s in family if s["noise"]!=best["noise"]),key=lambda s:s["archive_cv"])]
            for spec in variants:
                for scope,xx,yy in [("official",x,y),("combined",np.vstack([x,xa]),np.r_[y,ya])]:
                    model=ResidualGP(spec["length"],spec["noise"],mean,link).fit(xx,yy)
                    values=model.sample(candidates,2048,1200+f)
                    gaps=values.max(0)-values[0]
                    coarse=values[:split].max(0)-values[0]
                    eps=TOLERANCES[f-1]
                    out.append(dict(**spec,scope=scope,selected=bool(spec==best),n=len(candidates),
                                    coarse_n=split,draws=len(gaps),practical=float(np.mean(gaps<=eps)),
                                    exact_challengers=float(np.mean(gaps==0)),coarse_practical=float(np.mean(coarse<=eps)),
                                    gain_median=float(np.median(gaps)),gain_q90=float(np.quantile(gaps,.9))))
    return dict(function=f,variants=results,probabilities=out)


def f6(samples):
    x,y,_=official(6)
    _,_,arc,cols=external(6)
    xa,ya=arc[cols].to_numpy(),arc.y.to_numpy()
    point=x[y.argmax()]
    result=[]
    for scope,xx,yy in [("official",x,y),("combined",np.vstack([x,xa]),np.r_[y,ya])]:
        rng=np.random.default_rng(609)
        gaps=[]
        locations=[]
        for _ in range(samples):
            idx=rng.integers(len(yy),size=len(yy))
            model=Bowl(1).fit(xx[idx],yy[idx])
            optimum=np.clip(model.params[1:1+len(point)],0,PORTAL_MAX).round(6)
            pred=model.predict(np.vstack([point,optimum]))
            gaps.append(float(pred[1]-pred[0]))
            locations.append(optimum)
        result.append(dict(scope=scope,draws=samples,within_0035=float(np.mean(np.array(gaps)<=.035)),
                           gain_quantiles=np.quantile(gaps,[.1,.5,.9]).tolist(),
                           peak_coordinate_quantiles=np.quantile(locations,[.1,.5,.9],axis=0).tolist()))
    return result


if __name__=="__main__":
    with threadpool_limits(limits=1):
        for f in (2,3,4):
            write_json(RUNTIME/f"uncertainty/f{f}.json",gp_study(f))
            print(f"F{f} complete",flush=True)
        write_json(RUNTIME/"uncertainty/f6.json",f6(512))
        print("F6 complete",flush=True)

