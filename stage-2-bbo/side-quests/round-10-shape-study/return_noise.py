"""Calibrate noisy return distributions on archived coordinates and audit them on F2 and F3."""
from itertools import product

import numpy as np
from scipy.linalg import block_diag, cho_solve, cholesky, solve_triangular
from scipy.special import ndtr
from scipy.stats import ncx2, norm
from threadpoolctl import threadpool_limits

from archived_training import grid_folds
from peak_uncertainty import ResidualGP
from study_data import PORTAL_MAX, RUNTIME, TOLERANCES, official, write_json
from transfer_check import external


class ResponseGP(ResidualGP):
    def __init__(self,geometry,link,length,noise):
        super().__init__(length,noise)
        self.geometry,self.response_link=geometry,link

    def kernel(self,x,z):
        if self.geometry.startswith("x"):
            j=int(self.geometry[1:])-1
            return super().kernel(x[:,j:j+1],z[:,j:j+1])
        if self.geometry=="additive":
            mats=[ResidualGP.kernel(self,x[:,j:j+1],z[:,j:j+1]) for j in range(x.shape[1])]
            return np.mean(mats,axis=0)
        return super().kernel(x,z)

    def fit(self,x,y):
        if self.response_link!="raw" and np.any(y>=0):
            raise ValueError("A non-positive link requires strictly negative training measurements")
        if self.response_link=="negative lognormal":
            y=np.log(-y)
        elif self.response_link=="negative square":
            y=np.sqrt(-y)
        return super().fit(x,y)

    def parameters(self,z):
        mu,k=self.latent(z)
        var=np.maximum(1.-(k*cho_solve(self.chol,k.T).T).sum(1),0.)+self.noise**2
        return mu,self.scale*np.sqrt(var)

    def forecast(self,z):
        mu,sd=self.parameters(z)
        a,b=norm.ppf([.05,.95])
        if self.response_link=="negative lognormal":
            return np.c_[-np.exp(mu),-np.exp(mu+b*sd),-np.exp(mu+a*sd)]
        if self.response_link=="negative square":
            # The square of a noncentral Gaussian has a scaled noncentral chi-square law.
            q=ncx2.ppf(np.array([.5,.95,.05])[:,None],1.,(mu/sd)**2)
            return -(sd**2*q).T
        return np.c_[mu,mu+a*sd,mu+b*sd]

    def exceed(self,z,score):
        mu,sd=self.parameters(z)
        if self.response_link=="negative lognormal":
            return ndtr((np.log(-score)-mu)/sd)
        if self.response_link=="negative square":
            edge=np.sqrt(-score)
            return ndtr((edge-mu)/sd)-ndtr((-edge-mu)/sd)
        return ndtr((mu-score)/sd)


def quality(y,p):
    mid,low,high=p.T
    width=high-low
    assert np.all(width>=0) and np.isfinite(p).all()
    return dict(n=len(y),mae=float(abs(y-mid).mean()),coverage=float(np.mean((low<=y)&(y<=high))),
                mean_width=float(width.mean()),
                interval_score=float(np.mean(width+20*np.maximum(low-y,0)+20*np.maximum(y-high,0))))


def additive_peak(model,x,y,best,epsilon,seed,grid_size=513,draws=2048):
    """Draw correlated additive components and maximise each over its legal axis grid."""
    if model.response_link!="raw":
        raise ValueError("This additive maximum is on the raw score scale")
    axes=[int(model.geometry[1:])-1] if model.geometry.startswith("x") else list(range(x.shape[1]))
    if model.geometry=="joint":
        raise ValueError("A joint multidimensional kernel is not additively separable")
    model.fit(x,y)
    prior, cross, grids, coarse, incumbent=[],[],[],[],[]
    uniform=np.linspace(0,PORTAL_MAX,grid_size).round(6)
    for axis in axes:
        grid=np.unique(np.r_[uniform,best[axis]])
        grids.append(grid)
        coarse.append(np.isin(grid,np.r_[uniform[::4],best[axis]]))
        incumbent.append(int(np.flatnonzero(grid==best[axis])[0]))
        kernel=lambda z:(1+z)*np.exp(-z)/len(axes)
        scale=np.sqrt(3.)/model.length
        prior.append(kernel(abs(grid[:,None]-grid)*scale))
        cross.append(kernel(abs(grid[:,None]-x[:,axis])*scale))
    k=np.vstack(cross)
    projection=solve_triangular(model.chol[0],k.T,lower=True)
    covariance=block_diag(*prior)-projection.T@projection
    covariance=(covariance+covariance.T)*.5
    covariance.flat[::len(covariance)+1]+=1e-9
    samples=model.scale*((k@model.alpha)[:,None]+cholesky(covariance,lower=True)@
                         np.random.default_rng(seed).standard_normal((len(k),draws)))
    maxima=np.full(draws,model.beta[0])
    coarse_max=maxima.copy()
    current=maxima.copy()
    start=0
    quantiles=[]
    for grid,mask,idx in zip(grids,coarse,incumbent):
        values=samples[start:start+len(grid)]
        maxima+=values.max(0)
        coarse_max+=values[mask].max(0)
        current+=values[idx]
        quantiles.append(np.quantile(grid[values.argmax(0)],[.1,.5,.9]).tolist())
        start+=len(grid)
    gap=maxima-current
    return dict(axis_labels=[j+1 for j in axes],axis_sizes=[len(g) for g in grids],draws=draws,
                legal_combinations=int(np.prod([len(g) for g in grids])),
                practical=float(np.mean(gap<=epsilon)),coarse_practical=float(np.mean(coarse_max-current<=epsilon)),
                gain_quantiles=np.quantile(gap,[.1,.5,.9]).tolist(),axis_peak_quantiles=quantiles,
                positive_peak_fraction=float(np.mean(maxima>0)))


def check_first_axis(xa,ya,x,y,r):
    """Retest F2 after keeping every shared first-coordinate level in one fold."""
    keys=np.rint(xa[:,0]*1e6).astype(int)
    groups=grid_folds([(key,) for key in keys])
    transfer=~np.isin(keys,np.rint(x[:,0]*1e6).astype(int))
    results=[]
    for geom in ("x1","x2","joint","additive"):
        options=[]
        for length,noise in product((.07,.18,.4),(.1,.3,.6)):
            model=ResponseGP(geom,"raw",length,noise)
            pred=np.empty((len(ya),3))
            for group in range(4):
                tr=groups!=group
                pred[~tr]=model.fit(xa[tr],ya[tr]).forecast(xa[~tr])
            options.append(dict(length=length,noise=noise,archive=quality(ya,pred)))
        selected=min(options,key=lambda a:a["archive"]["interval_score"])
        model=ResponseGP(geom,"raw",selected["length"],selected["noise"]).fit(xa[transfer],ya[transfer])
        results.append(dict(geometry=geom,**selected,official_returns=quality(y[r>0],model.forecast(x[r>0]))))
    return dict(distinct_archive_x1=len(np.unique(keys)),archive_rows_after_x1_purge=int(transfer.sum()),
                models=results,selected=min(results,key=lambda row:row["archive"]["interval_score"])["geometry"])


def main():
    reports=[]
    for f in (2,3):
        x,y,r=official(f)
        _,_,arc,cols=external(f)
        xa,ya=arc[cols].to_numpy(),arc.y.to_numpy()
        groups=grid_folds(arc.index)
        links=("raw",) if f==2 else ("raw","negative lognormal","negative square")
        geometries=["joint","additive",*[f"x{j+1}" for j in range(x.shape[1])]]
        candidates=[]
        for geom,link,length,noise in product(geometries,links,(.07,.18,.4),(.1,.3,.6)):
            model=ResponseGP(geom,link,length,noise)
            p=np.zeros((len(ya),3))
            for fold in range(4):
                train=groups!=fold
                p[~train]=model.fit(xa[train],ya[train]).forecast(xa[~train])
            candidates.append(dict(geometry=geom,link=link,length=length,noise=noise,archive=quality(ya,p)))
        chosen=[]
        # Select within each link and geometry using the archive only, then assess official returns.
        for link in links:
            for geom in geometries:
                pick=min((m for m in candidates if m["link"]==link and m["geometry"]==geom),
                         key=lambda m:m["archive"]["interval_score"])
                model=ResponseGP(geom,link,pick["length"],pick["noise"]).fit(xa,ya)
                all_pred=model.forecast(x)
                official_score=quality(y[r>0],all_pred[r>0])
                xx,yy=np.vstack([x,xa]),np.r_[y,ya]
                incumbent=x[y.argmax()][None]
                model.fit(xx,yy)
                next_return=model.forecast(incumbent)[0]
                chosen.append(dict(**pick,official_returns=official_score,official_all=quality(y,all_pred),
                                   repeat_median=float(next_return[0]),repeat_q05=float(next_return[1]),
                                   repeat_q95=float(next_return[2]),chance_repeat_beats_best=float(model.exceed(incumbent,y.max())[0])))
        selected=min(chosen,key=lambda m:m["archive"]["interval_score"])
        fits=[]
        if selected["link"]=="raw" and selected["geometry"]!="joint":
            for scope,xx,yy in [("official",x,y),("combined",np.vstack([x,xa]),np.r_[y,ya])]:
                model=ResponseGP(selected["geometry"],selected["link"],selected["length"],selected["noise"])
                fits.append(dict(scope=scope,**additive_peak(model,xx,yy,x[y.argmax()],TOLERANCES[f-1],5150+f)))
        report=dict(function=f,tried=len(candidates),shortlist=chosen,selected=selected,peaks=fits)
        if f==2:
            report["axis_block"]=check_first_axis(xa,ya,x,y,r)
        reports.append(report)
    write_json(RUNTIME/"uncertainty/return-noise.json",reports)
    for v in reports:
        s=v["selected"]
        print(v["function"],s["geometry"],s["link"],s["archive"],s["official_returns"],flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()

