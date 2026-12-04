"""Recover a symmetric F5 polynomial on the archive and challenge it on official returns."""
from itertools import combinations_with_replacement
import os

for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var]="1"

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from archived_training import grid_folds
from study_data import PORTAL_MAX, RUNTIME, official, write_json
from transfer_check import errors, external


def symmetric_terms(degree):
    # The first four power sums generate the symmetric polynomials in four variables.
    return [()] + [term for n in range(1,degree+1)
                   for term in combinations_with_replacement(range(1,5),n) if sum(term)<=degree]


def matrix(x,terms):
    sums=np.column_stack([(x**k).sum(1) for k in range(1,5)])
    return np.column_stack([np.prod(sums[:,np.array(t,dtype=int)-1],axis=1) for t in terms])


def fit(x,y,terms):
    a=matrix(x,terms)
    scale=np.linalg.norm(a,axis=0)
    beta,_,rank,_=np.linalg.lstsq(a/scale,y,rcond=1e-14)
    if rank<len(terms):
        raise ValueError("The symmetric polynomial is not identified on this training set")
    return beta/scale


def certificate(terms,beta):
    coef=dict(zip(terms,beta))
    required={()}|{(j,) for j in range(1,5)}|{(j,j) for j in range(1,5)}
    if set(coef)!=required:
        raise ValueError("Recovered terms do not have four quadratic power-sum components")
    linear=np.array([coef[(j,)] for j in range(1,5)])
    quad=np.array([coef[(j,j)] for j in range(1,5)])
    upper=4*PORTAL_MAX**np.arange(1,5)
    gains=linear*upper+quad*upper**2
    proved=bool(np.all(quad>0)&np.all(gains>0))
    return dict(certified_upper_corner=proved,component_endpoint_gains=gains.tolist(),
                scale=np.sqrt(quad).tolist(),shift=(-linear/(2*np.sqrt(quad))).tolist(),
                constant_after_squares=float(coef[()]-np.sum(linear**2/(4*quad))),
                fitted_corner_score=float(coef[()]+sum(gains)))


def main():
    x,y,r=official(5)
    _,arch,_,cols=external(5)
    old=arch[arch.source=="2024 archive"].groupby("coordinate_key")[cols+["y"]].median()
    xa,ya=old[cols].to_numpy(),old.y.to_numpy()
    block=grid_folds(old.index)
    choices=[]
    for degree in range(4,9):
        terms=symmetric_terms(degree)
        out=np.zeros(len(ya))
        for fold in range(4):
            train=block!=fold
            out[~train]=matrix(xa[~train],terms)@fit(xa[train],ya[train],terms)
        choices.append(dict(degree=degree,terms=len(terms),archive_cv=errors(ya,out)))
    degree=min(choices,key=lambda c:c["archive_cv"]["mae"])["degree"]
    terms=symmetric_terms(degree)
    dense=fit(xa,ya,terms)
    # A relative threshold separates the numerically tiny coefficients, using the archive coefficients alone.
    limit=1e-6*max(abs(dense))
    chosen=[t for t,b in zip(terms,dense) if abs(b)>limit]
    old_beta=fit(xa,ya,chosen)
    starter_beta=fit(x[r==0],y[r==0],chosen)
    current=fit(x,y,chosen)
    newcomer=arch[(arch.source=="November peer")&~arch.coordinate_key.isin(set(old.index))]
    newcomer=newcomer.groupby("coordinate_key")[cols+["y"]].median()
    g=KMeans(n_clusters=4,random_state=281,n_init=20).fit_predict(x.round(6))
    splits=[("replay",c,r<=c,r>c) for c in range(10)]
    splits.extend([("spatial",j,g!=j,g==j) for j in range(4)])
    name="Sum of squared power sums"
    folds=[]
    for protocol,c,tr,te in splits:
        pred=matrix(x[te],chosen)@fit(x[tr],y[tr],chosen)
        for idx,v in zip(np.flatnonzero(te),pred):
            folds.append((name,protocol,c,int(idx),int(r[idx]),y[idx],v))
    directory=RUNTIME/"f5-power-sums"
    directory.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(folds,columns=["model","protocol","cutoff","row","round","actual","predicted"]).to_csv(
        directory/"predictions.csv",index=False)
    jack=[]
    for i in range(len(y)):
        tr=np.arange(len(y))!=i
        beta=fit(x[tr],y[tr],chosen)
        jack.append((certificate(chosen,beta)["certified_upper_corner"],
                     float(abs((matrix(x[i:i+1],chosen)@beta)[0]-y[i]))))
    result=dict(candidates=choices,degree=degree,selected_terms=[list(t) for t in chosen],threshold=float(limit),
                archive_rows=len(ya),archive_fit=errors(ya,matrix(xa,chosen)@old_beta),
                archive_to_official=errors(y,matrix(x,chosen)@old_beta),
                archive_to_november=errors(newcomer.y.to_numpy(),matrix(newcomer[cols].to_numpy(),chosen)@old_beta),
                starters_to_returns=errors(y[r>0],matrix(x[r>0],chosen)@starter_beta),
                archive_peak=certificate(chosen,old_beta),starter_peak=certificate(chosen,starter_beta),
                full_peak=certificate(chosen,current),jackknife_corner=sum(good for good,_ in jack),
                jackknife_max_abs=max(e for _,e in jack))
    write_json(directory/"report.json",result)
    print("Degree",degree,"terms",chosen,"archived fit to official",result["archive_to_official"],
          "starter fit to returns",result["starters_to_returns"],result["starter_peak"],flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

