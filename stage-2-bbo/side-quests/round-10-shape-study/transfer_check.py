"""Evaluate fixed official-only fits on distinct coordinates from two pinned archives."""
from hashlib import sha256
import json
import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from f1_sources import SignedSources
from folded_axis import FoldedAxis
from regional_shapes import regional_bank
from shape_models import model_bank
from study_data import RUNTIME, STAGE, official, write_json


def archive_rows(function):
    archive = STAGE / "data/historical-cohort/2024"
    peer = STAGE / "data/cohort/2026-11-25"
    digest = json.loads((archive/"intake-audit.json").read_bytes())["functions"][str(function)]["sha256"]
    expected = next(v for v in json.loads((peer/"dataset-audit.json").read_bytes())["summary"] if v["function"]==function)
    sources = []
    for path, check, name in [(archive/f"function_{function}.csv",digest,"2024 archive"),
                              (peer/f"function_{function}/observations.csv",expected["sha256"],"November peer")]:
        if sha256(path.read_bytes()).hexdigest() != check:
            raise ValueError(f"Archive hash mismatch in {path}")
        t = pd.read_csv(path, float_precision="round_trip")
        if name=="November peer":
            t=t[t.observation_id.str.startswith("peer-")].copy()
        t["source"]=name
        sources.append(t)
    return pd.concat(sources,ignore_index=True)


def external(function):
    x,y,r=official(function)
    cols=[f"x{j+1}" for j in range(x.shape[1])]
    t=archive_rows(function)
    valid=t[cols].ge(0).all(axis=1)&t[cols].lt(1).all(axis=1)&np.isfinite(t.y)
    legal=t[valid].copy()
    keys=list(map(tuple,np.rint(legal[cols].to_numpy()*1e6).astype(int)))
    official_keys=set(map(tuple,np.rint(x*1e6).astype(int)))
    legal["coordinate_key"]=keys
    isolated=legal[~legal.coordinate_key.isin(official_keys)].copy()
    # Preserve the original coordinate, using six-decimal keys for separation and repeats.
    # Centre of multiple source coordinates with the same key differs by at most one tick.
    by_coord=isolated.groupby("coordinate_key",sort=True)[[*cols,"y"]].median()
    return legal,isolated,by_coord,cols


def catalogue(f):
    bank={k:v[1] for k,v in model_bank(f).items() if k in (
        "Historical mean","5-neighbour distance","Additive quadratic OLS","GP Matérn 3/2",
        "GP squared exponential","Elliptical Gaussian source","Thin-plate spline","Axis Fourier ridge",
        "Signed latent square / additive quadratic","Additive cubic splines")}
    if f==1:
        bank["2 source / product wave"]=SignedSources(2,"product wave")
    if f==5:
        bank["Shared quartic, folded square"]=FoldedAxis(4,2)
    if f in (2,3,4,6,7):
        bank.update({k:v[1] for k,v in regional_bank(f).items()})
    return bank


def repeated(legal,cols):
    groups=legal.groupby("coordinate_key").y
    sizes=groups.size()
    duplicates=sizes[sizes>1].index
    spread=groups.max()-groups.min()
    return dict(repeated_coordinates=len(duplicates),
                largest_repeat_range=float(spread.max()),
                central_repeats=(legal.loc[(legal[cols].round(6)==.5).all(axis=1),"y"].tolist()
                                 if len(cols)==2 else []))


def errors(y,p):
    diff=np.abs(p-y)
    return dict(n=len(y),mae=float(diff.mean()),median_abs=float(np.median(diff)),
                p90=float(np.quantile(diff,.9)),max_abs=float(diff.max()))


def main():
    directory=RUNTIME/"transfer"
    directory.mkdir(parents=True,exist_ok=True)
    report=[]
    for f in range(1,9):
        x,y,r=official(f)
        legal,isolated,coords,cols=external(f)
        xt=coords[cols].to_numpy()
        yt=coords.y.to_numpy()
        top=yt>=np.quantile(yt,.8)
        # Both original modelling and the choice of shapes were retrospective.
        models=[]
        for name,model in catalogue(f).items():
            model.fit(x,y)
            p=model.predict(xt)
            row=dict(model=name,all=errors(yt,p),upper_fifth=errors(yt[top],p[top]))
            if (f,name) in ((1,"2 source / product wave"), (5,"Shared quartic, folded square"),
                             (8,"Additive quadratic OLS")):
                row["by_source"]={}
                for source, sub in isolated.groupby("source"):
                    values=sub.groupby("coordinate_key")[cols+["y"]].median()
                    e=errors(values.y.to_numpy(),model.predict(values[cols].to_numpy()))
                    row["by_source"][source]=e
            models.append(row)
        overlap=len(legal)-len(isolated)
        report.append(dict(function=f,legal_archived_rows=len(legal),official_overlap_rows=overlap,
                           distinct_novel_coordinates=len(coords),models=models,**repeated(legal,cols)))
        print(f"F{f}: {len(coords)} distinct off-training coordinates, {len(models)} fits",flush=True)
    write_json(directory/"audit.json",report)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

