"""Assess curved radial trends and nonlinear periodic modulation on the F4 archive."""
import os

for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var]="1"

import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from archived_training import grid_folds
from f4_radial import RippleBowl
from study_data import RUNTIME, official, write_json
from transfer_check import errors, external


class CurvedTrend:
    """A shifted ellipsoid with a power or exponential trend and an optional periodic correction."""

    def __init__(self,trend,carrier):
        self.trend,self.carrier=trend,carrier

    def basis(self,x,p):
        d=x.shape[1]
        delta=x-p[:d]
        # Unit geometric mean fixes the scale ambiguity between widths and amplitude.
        log_axes=np.r_[p[d:2*d-1],-sum(p[d:2*d-1])]
        radius=np.linalg.norm(delta*np.exp(log_axes),axis=1)
        exponent,rate,frequency,contrast=p[-4:]
        radial=radius**exponent
        if self.trend=="exponential":
            radial=-np.expm1(-rate*radial)/rate
        elif self.trend=="softened":
            radial=(radial+rate)**(1/exponent)
        blocks=[np.ones(len(x)),radial]
        wave=np.cos(2*np.pi*frequency*delta)
        if self.carrier=="axis cosine":
            blocks.append(wave.mean(1))
        elif self.carrier=="exponential of cosines":
            blocks.append(np.expm1(contrast*wave.mean(1))/contrast)
        elif self.carrier=="product cosine":
            blocks.append(wave.prod(1))
        elif self.carrier=="radial wave":
            blocks.extend([np.sin(2*np.pi*frequency*radius),np.cos(2*np.pi*frequency*radius)])
        elif self.carrier=="axis and radial":
            blocks.extend([wave.mean(1),np.sin(2*np.pi*frequency*radius),np.cos(2*np.pi*frequency*radius)])
        return np.column_stack(blocks)

    def fit(self,x,y):
        d=x.shape[1]
        self.mu,self.sd=y.mean(),y.std()
        target=(y-self.mu)/self.sd
        def solution(p):
            a=self.basis(x,p)
            return a,np.linalg.lstsq(a,target,rcond=1e-11)[0]
        def residual(p):
            a,beta=solution(p)
            return np.r_[a@beta-target,1e-6*beta[1:]]
        c=x[np.argsort(y)[-min(9,len(x)):]].mean(0)
        fgrid=[2.] if self.carrier=="plain" else np.linspace(.75,48.,96)
        initial=[np.r_[c,np.zeros(d-1),1.5,.7,f,1.] for f in fgrid]
        initial.sort(key=lambda p:np.linalg.norm(residual(p)))
        chosen=[]
        for p in initial:
            if all(abs(p[-2]-q[-2])>1.75 for q in chosen):
                chosen.append(p)
            if len(chosen)==4:
                break
        low=np.r_[np.zeros(d),np.full(d-1,-.5),.45,.003,.2,.03]
        high=np.r_[np.ones(d),np.full(d-1,.5),4.,8.,60.,6.]
        best=None
        for start in chosen:
            fit=least_squares(residual,start,bounds=(low,high),max_nfev=210,ftol=2e-8,xtol=2e-8,gtol=2e-8)
            if best is None or fit.cost<best.cost:
                best=fit
        self.params=best.x
        self.beta=solution(self.params)[1]
        return self

    def predict(self,x):
        return self.mu+self.sd*(self.basis(x,self.params)@self.beta)


def main():
    x,y,r=official(4)
    _,_,arc,cols=external(4)
    xa,ya=arc[cols].to_numpy(),arc.y.to_numpy()
    folds=grid_folds(arc.index)
    models={f"{trend} / {wave}":CurvedTrend(trend,wave)
            for trend in ("power","exponential","softened") for wave in
            ("plain","axis cosine","exponential of cosines","product cosine","radial wave","axis and radial")}
    models["Radial cubic / axis and radial waves"]=RippleBowl("both")
    results=[]
    for label,m in models.items():
        pred=np.empty(len(ya))
        for fold in range(4):
            tr=folds!=fold
            pred[~tr]=m.fit(xa[tr],ya[tr]).predict(xa[~tr])
        m.fit(xa,ya)
        later=m.predict(x)
        results.append(dict(model=label,archive_cv=errors(ya,pred),official=errors(y,later),
                            official_returns=errors(y[r>0],later[r>0])))
    selected=min(results,key=lambda z:z["archive_cv"]["mae"])
    write_json(RUNTIME/"f4-radial/curved.json",dict(models=results,selected=selected))
    print(selected,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

