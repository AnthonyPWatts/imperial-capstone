"""Measure how often smaller samples recover the F1 and F5 explanations."""
from itertools import combinations
import os

for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
from threadpoolctl import threadpool_limits

from f1_sources import SignedSources, grid_maximum
from f5_power_sums import certificate, fit, matrix, symmetric_terms
from study_data import RUNTIME, official, write_json
from transfer_check import external


def f1_starters():
    x,y,r=official(1)
    starter=np.flatnonzero(r==0)
    full=SignedSources(2,"product wave").fit(x[starter],y[starter])
    reference=grid_maximum(full,x[y.argmax()])
    results=[]
    for n in (7,8,9,10):
        subsets=list(combinations(starter,n))
        # All subsets are small enough to evaluate in this two-source problem.
        errors,certified,correct,close=[],0,0,0
        for subset in subsets:
            idx=list(subset)
            m=SignedSources(2,"product wave").fit(x[idx],y[idx])
            error=float(np.max(abs(m.predict(x[r>0])-y[r>0])))
            outcome=grid_maximum(m,x[y.argmax()])
            errors.append(error)
            certified+=outcome["certified"]
            correct+=int(outcome["certified"] and outcome["point"]==reference["point"])
            close+=int(outcome["certified"] and outcome["fitted_gain"]<=.005)
        results.append(dict(starters=n,subsets=len(subsets),certified=certified,
                            same_grid_maximum=correct,incumbent_within_margin=close,
                            all_ten_within_margin=int(np.sum(np.array(errors)<=.005)),
                            max_error_quantiles=np.quantile(errors,[.1,.5,.9]).tolist()))
    return results


def f5_archive(repeats=128):
    x,y,r=official(5)
    _,rows,_,cols=external(5)
    old=rows[rows.source=="2024 archive"].groupby("coordinate_key")[cols+["y"]].median()
    xa,ya=old[cols].to_numpy(),old.y.to_numpy()
    all_terms=symmetric_terms(8)
    reference={()}|{(k,) for k in range(1,5)}|{(k,k) for k in range(1,5)}
    rng=np.random.default_rng(5508)
    stats=[]
    for n in (54,60,72,84,len(ya)):
        loops=1 if n==len(ya) else repeats
        identified,recovered,confirmed=0,0,0
        hold_errors=[]
        for _ in range(loops):
            take=rng.choice(len(ya),size=n,replace=False)
            try:
                dense=fit(xa[take],ya[take],all_terms)
            except ValueError:
                continue
            identified+=1
            terms=[t for t,b in zip(all_terms,dense) if abs(b)>1e-6*max(abs(dense))]
            if set(terms)!=reference:
                continue
            recovered+=1
            sparse=fit(xa[take],ya[take],terms)
            err=float(np.max(abs(matrix(x,terms)@sparse-y)))
            hold_errors.append(err)
            confirmed+=int(certificate(terms,sparse)["certified_upper_corner"] and err<1e-7)
        stats.append(dict(archive_coordinates=n,subsets=loops,identified=identified,same_support=recovered,
                          corner_and_all_official_below_1e_7=confirmed,
                          largest_official_error_if_recovered=max(hold_errors,default=None)))
    return stats


if __name__=="__main__":
    with threadpool_limits(limits=1):
        result=dict(f1=f1_starters(),f5=f5_archive())
        write_json(RUNTIME/"recovery-stability.json",result)
        print(result,flush=True)

