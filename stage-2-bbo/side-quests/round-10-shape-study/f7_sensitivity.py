"""Stress-test F7's competing peaks across source count, loss, cohort and coordinate resampling."""
import argparse
import json
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from archived_training import bound_peak, grid_folds
from regional_shapes import SourceMixture
from study_data import RUNTIME, official, write_json
from transfer_check import errors, external


def read_scope(frame, cols, scope):
    chosen=frame if scope=="both archives" else frame[frame.source=="2024 archive"]
    unique=chosen.groupby("coordinate_key")[cols+["y"]].median()
    return unique[cols].to_numpy(), unique.y.to_numpy(), grid_folds(unique.index)


def summarise_peak(model, point, x, tolerance=.001):
    peak=bound_peak(model,point,tolerance=tolerance,max_boxes=14000)
    peak["distance_from_best"]=float(np.linalg.norm(np.array(peak["point"])-point))
    peak["distance_from_training"]=float(cKDTree(x).query(peak["point"])[0])
    return peak


def main(samples,resume=False):
    x,y,r=official(7)
    best=x[y.argmax()]
    _,rows,_,cols=external(7)
    root=RUNTIME/"f7-sources"
    root.mkdir(parents=True,exist_ok=True)
    specifications=[(k,log,reg) for k in (2,3,4,5) for log in (False,True) for reg in (.1,1.)]
    if resume:
        results=json.loads((root/"sensitivity.json").read_bytes())
        if len(results)!=2*len(specifications):
            raise ValueError("Incomplete archive sensitivity screen")
    else:
        results=[]
        for scope in ("2024 archive","both archives"):
            xa,ya,groups=read_scope(rows,cols,scope)
            xx,yy=np.vstack([x,xa]),np.r_[y,ya]
            for k,log,reg in specifications:
                candidates=SourceMixture(k,log,reg)
                preds=np.empty(len(ya))
                for fold in range(4):
                    train=groups!=fold
                    candidates.fit(xa[train],ya[train])
                    preds[~train]=candidates.predict(xa[~train])
                candidates.fit(xa,ya)
                official_pred=candidates.predict(x)
                candidates.fit(xx,yy)
                results.append(dict(scope=scope,count=k,loss="log" if log else "raw",shrinkage=reg,
                                    n_archive=len(ya),archive_cv=errors(ya,preds),official=errors(y,official_pred),
                                    official_returns=errors(y[r>0],official_pred[r>0]),
                                    peak=summarise_peak(candidates,best,xx)))
            print(scope,"completed",flush=True)
        write_json(root/"sensitivity.json",results)
    # Keep the alternative losses visible. Each selection uses archive-coordinate CV only.
    for scope in ("2024 archive","both archives"):
        xa,ya,_=read_scope(rows,cols,scope)
        xx,yy=np.vstack([x,xa]),np.r_[y,ya]
        for loss in ("raw","log"):
            candidates=[row for row in results if row["scope"]==scope and row["loss"]==loss]
            selected=min(candidates,key=lambda row:row["archive_cv"]["mae"])
            rng=np.random.default_rng(7580)
            name=("2024" if scope=="2024 archive" else "both")+"-"+loss
            path=root/(name+"-bootstrap.json")
            draws=[]
            if resume and path.exists():
                saved=json.loads(path.read_bytes())
                if saved["selected"]!=selected or saved["seed"]!=7580 or len(saved["draws"])>samples:
                    raise ValueError(f"Bootstrap configuration differs for {name}")
                draws=saved["draws"]
            completed=len(draws)
            for i in range(samples):
                rows_i=rng.integers(len(yy),size=len(yy))
                if i<completed:
                    continue
                # Keep the best measured coordinate in the fixed reference even when left out of the fit.
                m=SourceMixture(selected["count"],loss=="log",selected["shrinkage"],starts=5,seed=1601+i)
                m.fit(xx[rows_i],yy[rows_i])
                peak=summarise_peak(m,best,xx[rows_i],tolerance=.005)
                gain_low=peak["lower"]-peak["incumbent_model"]
                gain_high=peak["upper"]-peak["incumbent_model"]
                peak.update(within_008=bool(gain_high<=.08),above_008=bool(gain_low>.08))
                draws.append(peak)
                if len(draws)%32==0:
                    write_json(path,dict(selected=selected,seed=7580,draws=draws))
            write_json(path,dict(selected=selected,seed=7580,draws=draws))
            print(name,len(draws),sum(v["within_008"] for v in draws),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples",type=int,default=256)
    parser.add_argument("--resume-bootstrap",action="store_true",help="Extend the existing deterministic resamples")
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.samples,args.resume_bootstrap)

