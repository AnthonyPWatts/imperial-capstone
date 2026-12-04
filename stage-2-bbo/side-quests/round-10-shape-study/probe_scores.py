"""Compare rival surfaces at legal, unsubmitted coordinates chosen to distinguish their shapes."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import beta, qmc

from f1_sources import SignedSources
from f4_radial import RippleBowl
from f5_power_sums import fit, matrix
from folded_axis import FoldedAxis
from regional_shapes import SourceMixture
from shape_models import GP
from study_data import PORTAL_MAX, RUNTIME, official, write_json
from transfer_check import external


def row(f,purpose,candidates,names,forecasts,x,xa):
    legal=np.clip(candidates,0,PORTAL_MAX).round(6)
    known=np.vstack([x,xa])
    nearest=cdist(legal,known).min(1)
    available=nearest>2e-6
    if not available.any():
        raise ValueError("All challenge coordinates already measured")
    vals=np.column_stack([fn(legal) for fn in forecasts])
    gap=np.ptp(vals,axis=1)
    i=np.argmax(np.where(available,gap,-np.inf))
    return dict(function=f,purpose=purpose,point=legal[i].tolist(),nearest=float(nearest[i]),
                estimates={name:float(v) for name,v in zip(names,vals[i])})


def main():
    records=[]
    for f in (1,4,5,7):
        x,y,r=official(f)
        _,rows,coords,cols=external(f)
        xa,ya=coords[cols].to_numpy(),coords.y.to_numpy()
        if f==1:
            model=SignedSources(2,"product wave").fit(x,y)
            c=model.shape[np.argmin(abs(model.amplitude))]
            d=np.linspace(.038,.060,200)
            pts=np.column_stack([c+d,np.full(len(d),c)])
            pts=pts[model.predict(pts)<-.001]
            def envelope(p):
                distance=((p[:,None]-model.shape[None,:2,None])**2).sum(2)
                return np.exp(-np.log(10)*np.exp(model.shape[2])*distance)@model.amplitude
            records.append(row(f,"Weaker-source flank",pts,["Oscillating sources","Same envelopes without waves"],
                               [model.predict,envelope],x,xa))
        if f==4:
            left,right=x[r==7][0],x[r==5][0]
            pts=np.array([left+w*(right-left) for w in (.25,.75)])
            m1=RippleBowl("axis").fit(x,y)
            m2=GP(f,"Matérn 3/2").fit(x,y)
            records.append(row(f,"Quarter points of measured slice",pts,["Radial trend + axis waves","Matérn GP"],
                               [m1.predict,m2.predict],x,xa))
        if f==5:
            terms=[()]+[(k,) for k in range(1,5)]+[(k,k) for k in range(1,5)]
            coeff=fit(x,y,terms)
            m=FoldedAxis(4,2).fit(x,y)
            # Mixed high/low inputs test whether a single folded sum is sufficient.
            pool=qmc.Sobol(4,scramble=True,seed=5010).random_base2(13)
            use=(pool.min(1)<.25)&(pool.max(1)>.75)
            records.append(row(f,"Mixed interior settings",pool[use],["Four power-sum squares","Single folded quartic"],
                               [lambda p:matrix(p,terms)@coeff,m.predict],x,xa))
        if f==7:
            xx,yy=np.vstack([x,xa]),np.r_[y,ya]
            m1=SourceMixture(4,False,1.).fit(xx,yy)
            m2=SourceMixture(4,False,.1).fit(xx,yy)
            from archived_training import bound_peak
            pts=np.array([bound_peak(m,x[y.argmax()])["point"] for m in (m1,m2)])
            records.append(row(f,"Competing peaks",pts,["Four sources, stronger shrinkage","Four sources, weaker shrinkage"],
                               [m1.predict,m2.predict],x,xa))
    x,y,_=official(2)
    legal,_,_,cols=external(2)
    repeats=legal[legal[cols].eq(.5).all(axis=1)].y.to_numpy()
    above=int(sum(repeats>y.max()))
    # This models repeated noisy scores at a fixed input, not the latent global maximum.
    alpha,b=1+above,1+len(repeats)-above
    repeat=dict(n=len(repeats),above_current=above,minimum=float(min(repeats)),maximum=float(max(repeats)),
                posterior_predictive=alpha/(alpha+b),interval=beta.ppf([.025,.975],alpha,b).tolist())
    write_json(RUNTIME/"probes.json",dict(locations=records,f2_repeat=repeat))
    print([(r["function"],r["point"],r["estimates"]) for r in records],flush=True)


if __name__=="__main__":
    main()

