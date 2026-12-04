"""Resolve the broad F4 bowl and the smaller reversals near its best measured input."""
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from archived_training import grid_folds
from compare_surfaces import benchmark
from study_data import RUNTIME, official, write_json
from transfer_check import errors, external


class RippleBowl:
    """Variable projection fits the linear trend and wave strengths at each trial centre."""

    def __init__(self, carrier, trend="radial"):
        self.carrier,self.trend=carrier,trend

    def basis(self,x,params):
        d=x.shape[1]
        delta=x-params[:d]
        radius=np.linalg.norm(delta,axis=1)
        z=[np.ones(len(x))]
        if self.trend=="radial":
            z += [radius,radius**2,radius**3]
        else:
            z += [radius,delta**2,radius**3]
        if self.carrier!="plain":
            phase=2*np.pi*params[d]
            if self.carrier in ("radial","both"):
                z += [np.cos(phase*radius),np.sin(phase*radius)]
            if self.carrier in ("axis","both"):
                z += [np.cos(phase*delta).mean(1),np.sin(phase*delta).mean(1)]
            if self.carrier=="product":
                z += [np.prod(np.cos(phase*delta),axis=1)]
        return np.column_stack(z)

    def fit(self,x,y):
        d=x.shape[1]
        m=max(3,min(8,len(x)//4))
        seed=np.mean(x[np.argsort(y)[-m:]],axis=0)
        self.centre,self.scale=y.mean(),max(y.std(),1e-12)
        target=(y-self.centre)/self.scale
        def coeff(a):
            # A small ridge stabilises cubic and wave terms outside the tight local group.
            penalty=np.eye(a.shape[1])*3e-5
            penalty[0,0]=0.
            return np.linalg.solve(a.T@a+penalty,a.T@target)
        def residual(params):
            a=self.basis(x,params)
            beta=coeff(a)
            return np.r_[a@beta-target,np.sqrt(3e-5)*beta[1:]]
        if self.carrier=="plain":
            starts=[seed,np.full(d,.5)]
            low,high=np.zeros(d),np.ones(d)
        else:
            freq=np.linspace(.5,60,120)
            scores=np.array([np.linalg.norm(residual(np.r_[seed,f])) for f in freq])
            minima=np.r_[True,scores[1:]<scores[:-1]] & np.r_[scores[:-1]<=scores[1:],True]
            ix=np.flatnonzero(minima)
            shortlist=ix[np.argsort(scores[ix])[:6]]
            starts=[np.r_[seed,freq[i]] for i in shortlist]
            low,high=np.r_[np.zeros(d),.1],np.r_[np.ones(d),64.]
        best=None
        for start in starts:
            fit=least_squares(residual,start,bounds=(low,high),max_nfev=260,
                              ftol=1e-9,xtol=1e-9,gtol=1e-9)
            if best is None or fit.cost<best.cost:
                best=fit
        self.converged,self.params=bool(best.success),best.x
        self.beta=coeff(self.basis(x,self.params))
        return self

    def predict(self,x):
        return self.centre+self.scale*(self.basis(x,self.params)@self.beta)


def bank(function):
    assert function==4
    return {f"{trend} trend / {carrier}":("Radial trend",RippleBowl(carrier,trend))
            for trend in ("radial","axis") for carrier in ("plain","axis","radial","product","both")}


def main():
    benchmark(4,bank=bank,output="f4-radial")
    x,y,r=official(4)
    _,_,archive,cols=external(4)
    xa,ya=archive[cols].to_numpy(),archive.y.to_numpy()
    groups=grid_folds(archive.index)
    results=[]
    for name,(_,model) in bank(4).items():
        pred=np.zeros(len(ya))
        for fold in range(4):
            train=groups!=fold
            pred[~train]=model.fit(xa[train],ya[train]).predict(xa[~train])
        model.fit(xa,ya)
        current=model.predict(x)
        ref=model.fit(x,y).predict(xa)
        results.append(dict(model=name,archive_cv=errors(ya,pred),archive_to_official=errors(y,current),
                            archive_to_returns=errors(y[r>0],current[r>0]),official_to_archive=errors(ya,ref)))
    # The endpoints and interior share precisely the other three input values.
    left,mid,right=[np.flatnonzero(r==round_id)[0] for round_id in (7,10,5)]
    assert np.all(x[[left,right],:][:,[0,1,3]]==x[mid,[0,1,3]])
    fraction=(x[mid,2]-x[left,2])/(x[right,2]-x[left,2])
    deficit=(1-fraction)*y[left]+fraction*y[right]-y[mid]
    write_json(RUNTIME/"f4-radial/transfer.json",dict(models=results,midpoint_weight=float(fraction),
               concavity_deficit=float(deficit),minimum_uniform_error=float(deficit/2)))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

