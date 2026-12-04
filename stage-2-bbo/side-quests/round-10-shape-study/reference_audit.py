"""Audit neural extrapolation against three response shapes validated on untouched coordinates."""
import numpy as np
from scipy.stats import qmc

from f1_sources import SignedSources, grid_maximum
from f5_power_sums import fit, matrix
from shape_models import Basis
from study_data import PORTAL_MAX, RUNTIME, official


def reference(f,x,y,r):
    train=r==0
    if f==1:
        m=SignedSources(2,"product wave").fit(x[train],y[train])
        return m.predict,np.array(grid_maximum(m,x[y.argmax()])["point"])
    if f==5:
        terms=[()]+[(k,) for k in range(1,5)]+[(k,k) for k in range(1,5)]
        beta=fit(x[train],y[train],terms)
        return lambda z:matrix(z,terms)@beta,np.full(4,PORTAL_MAX)
    m=Basis("additive quadratic").fit(x[train],y[train])
    d=x.shape[1]
    best=np.clip(-m.beta[1:1+d]/(2*m.beta[1+d:]),0,PORTAL_MAX).round(6)
    return m.predict,best


def full_fields(f,predict,peak):
    rows=[]
    broad=np.clip(qmc.Sobol(len(peak),scramble=True,seed=6010+f).random_base2(12),0,PORTAL_MAX).round(6)
    optimum=float(predict(peak[None])[0])
    for label in ("neural","deep","million","symmetry"):
        for path in sorted((RUNTIME/label).glob(f"f{f}-*/surface.npz")):
            with np.load(path) as data:
                points,values=data["points"],data["scores"]
                lookup={tuple(row):i for i,row in enumerate(points)}
                indices=[lookup[tuple(row)] for row in broad]
                average=values.mean(0)
                chosen=int(average.argmax())
                actual=predict(points)
                rows.append(dict(function=f,label=label,kind=path.parent.name.split("-",1)[1],epoch=int(data["epoch"]),
                                 uniform_n=len(indices),uniform_mae=float(abs(average[indices]-actual[indices]).mean()),
                                 proposed=points[chosen].tolist(),forecast=float(average[chosen]),reference=float(actual[chosen]),
                                 reference_loss=max(0.,optimum-float(actual[chosen]))))
    return rows


def f5_slices(predict):
    rows=[]
    for kind in ("residual","product"):
        folder=RUNTIME/"million"/f"f5-{kind}"
        for path in sorted(folder.glob("slices-*.npz")):
            epoch=int(path.stem.split("-")[-1])
            with np.load(path) as z:
                take=z["layout"][:,0]==6
                grid=z["grid"]
                a,b=np.meshgrid(grid,grid,indexing="xy")
                xx=np.repeat(z["anchors"][take][0,None,:],a.size,axis=0)
                xx[:,z["axes"][0]],xx[:,z["axes"][1]]=a.ravel(),b.ravel()
                actual=predict(xx)
                fields=z["scores"][take].reshape(take.sum(),-1)
                vals=fields.mean(0)
                at=int(vals.argmax())
                legal_score=float(predict(xx[at:at+1].round(6))[0])
                rows.append(dict(kind=kind,epoch=epoch,grid_n=len(actual),slice_mae=float(abs(vals-actual).mean()),
                                 slice_point=xx[at].tolist(),rounded_reference=legal_score,
                                 seeds=z["layout"][take,1].tolist(),
                                 seed_reference_losses=(actual.max()-actual[fields.argmax(axis=1)]).tolist(),
                                 predicted_peak=float(vals[at]),reference_at_proposal=float(actual[at]),
                                 reference_loss=float(actual.max()-actual[at])))
    return rows


def audit():
    full,slices=[],[]
    for f in (1,5,8):
        x,y,r=official(f)
        predict,peak=reference(f,x,y,r)
        full.extend(full_fields(f,predict,peak))
        if f==5:
            slices=f5_slices(predict)
    return dict(full=full,f5_slices=slices)

