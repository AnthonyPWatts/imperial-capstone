"""Search competing F7 source configurations using only distinct 2024 archive coordinates."""
import os

for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from f7_sensitivity import read_scope, summarise_peak
from regional_shapes import SourceMixture
from study_data import RUNTIME, official, write_json
from transfer_check import errors, external


def refit(x,y,seed,previous=None):
    k,d=4,x.shape[1]
    m=SourceMixture(k,True,.1,starts=4,seed=seed)
    m.scale,m.sign=max(y),1.
    lo=np.r_[np.full(k,-16.),np.full(k*d,-.25),np.full(k*d,np.log(.025))]
    hi=np.r_[np.full(k,3.),np.full(k*d,1.25),np.full(k*d,np.log(2.))]
    goal=np.log(y/m.scale)
    if previous is None:
        start=m.fit(x,y).params
    else:
        rng=np.random.default_rng(seed)
        start=previous.copy()
        # Move one weak or redundant component to a location poorly predicted by the current mixture.
        idx=rng.integers(k)
        deficit=np.maximum(goal-m.field(x,start),0.)
        point=rng.choice(len(y),p=(deficit+.00001)/(deficit+.00001).sum())
        start[idx]=np.log(max(1e-4,y[point]/m.scale))
        start[k+idx*d:k+(idx+1)*d]=np.clip(x[point]+rng.normal(0,.065,d),0,1)
        start[k+k*d+idx*d:k+k*d+(idx+1)*d]=np.log(rng.uniform(.14,.40,d))
    fit=least_squares(lambda v:m.field(x,v)-goal,start,jac=lambda v:m.field(x,v,True),bounds=(lo,hi),
                      ftol=2e-13,xtol=2e-13,gtol=2e-13,max_nfev=1400)
    m.params=fit.x
    return m,float(np.mean(fit.fun**2)),np.linalg.svd(fit.jac,compute_uv=False)


def best_archive_fit(xa,ya):
    """Select the four-source model solely by loss on the supplied archive."""
    best_loss=np.inf
    best=None
    trials=[]
    for i in range(64):
        restart=None if i%2==0 else best.params
        m,loss,singular=refit(xa,ya,9001+17*i,restart)
        trials.append(dict(trial=i,log_mse=loss))
        if loss<best_loss:
            best,best_loss,spectrum=m,loss,singular
        if best_loss<1e-24:
            break
    return best,best_loss,spectrum,trials


def main():
    x,y,r=official(7)
    _,rows,_,cols=external(7)
    xa,ya,_=read_scope(rows,cols,"2024 archive")
    best,best_loss,spectrum,trials=best_archive_fit(xa,ya)
    # The official and November scores enter only after choosing the fit by archive loss.
    november=rows[rows.source=="November peer"]
    disjoint=november[~november.coordinate_key.isin(set(rows.loc[rows.source=="2024 archive","coordinate_key"]))]
    test=disjoint.groupby("coordinate_key")[cols+["y"]].median()
    peak=summarise_peak(best,x[y.argmax()],xa,tolerance=.00005)
    report=dict(archive_rows=len(xa),trials=trials,archive=errors(ya,best.predict(xa)),
                official=errors(y,best.predict(x)),official_returns=errors(y[r>0],best.predict(x[r>0])),
                november=errors(test.y.to_numpy(),best.predict(test[cols].to_numpy())),peak=peak,
                log_mse=best_loss,jacobian_singular_range=[float(spectrum.min()),float(spectrum.max())],
                singular_ratio=float(spectrum.min()/spectrum.max()))
    write_json(RUNTIME/"f7-sources/multistart.json",report)
    print(len(trials),"trials; 2024 and official MAE",report["archive"]["mae"],report["official"]["mae"],peak,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

