"""Read the completed experiments, check their coverage and retain portable review tables."""
import argparse
from collections import Counter
import json
from importlib.metadata import version
from platform import python_version

import numpy as np
import pandas as pd

import hartmann6
from reference_audit import audit as audit_references
from study_data import HERE, PORTAL_MAX, RUNTIME, TOLERANCES, official, write_json


def read(path):
    return json.loads(path.read_bytes())


def scores(early,late,fixed=None,blocked=None):
    def mae(items,n=None):
        if items is None:
            return None
        v=np.asarray(items,dtype=float)
        if v.size==0:
            return None
        if (n and len(v)!=n) or not np.isfinite(v).all():
            raise ValueError("Incomplete or non-finite validation block")
        return float(np.abs(v).mean())
    return dict(early=mae(early,6),late=mae(late,4),frozen=mae(fixed,4),spatial=mae(blocked))


def table_metrics(frame,f,suite):
    x,y,r=official(f)
    if "row" in frame:
        np.testing.assert_allclose(frame.actual,y[frame.row],rtol=3e-13,atol=1e-290)
        np.testing.assert_array_equal(frame["round"],r[frame.row])
    results=[]
    for name,g in frame.groupby("model"):
        h=g[g.protocol=="replay"].copy()
        if not (h["round"]>h.cutoff).all():
            raise ValueError("Prediction cutoffs overlap their assessment targets")
        h["error"]=h.predicted-h.actual
        one=h[h["round"]==h.cutoff+1].sort_values("round")
        np.testing.assert_array_equal(one["round"],np.arange(1,11))
        blocked=g[g.protocol=="spatial"]
        family=g.family.iloc[0] if "family" in g else suite
        results.append(dict(function=f,model=name,family=family,suite=suite,
                            **scores(one.error.iloc[:6],one.error.iloc[6:],h.loc[h.cutoff==6,"error"],
                                     blocked.predicted-blocked.actual)))
    return results


def statistical():
    all_scores=[]
    fits=0
    warning_types=Counter()
    failures=[]
    for suite in ("classical","regional","f4-radial"):
        for path in sorted((RUNTIME/suite).glob("f*/predictions.csv")):
            pointer=path.parent
            audit=read(pointer/"audit.json")
            f=audit["function"]
            for fit in audit["fits"]:
                for key,n in fit["warnings"].items():
                    if key=="best source fit reached evaluation budget":
                        key="optimiser did not report convergence"
                    warning_types[key]+=n
            failures.extend(audit["failures"])
            fits+=len(audit["fits"])
            t=pd.read_csv(path,float_precision="round_trip")
            all_scores.extend(table_metrics(t,f,suite))
    for suite,f in [("f1-sources",1),("f5-structure",5),("f5-power-sums",5)]:
        t=pd.read_csv(RUNTIME/suite/"predictions.csv",float_precision="round_trip")
        all_scores.extend(table_metrics(t,f,suite))
    t=pd.read_csv(RUNTIME/"folded-axis/predictions.csv",float_precision="round_trip")
    t["model"]="Shared axis, degree "+t.degree.astype(str)+", power "+t.power.astype(str)
    for f,g in t.groupby("function"):
        all_scores.extend(table_metrics(g,int(f),"folded-axis"))
    for f in range(1,9):
        t=pd.read_csv(RUNTIME/f"tabpfn/f{f}-validation.csv",float_precision="round_trip")
        one=t[t.protocol=="Sequential replay"].sort_values("source_round")
        _,y,r=official(f)
        np.testing.assert_allclose(one.observed,y[r>0],rtol=2e-13,atol=1e-290)
        error=(one.tabpfn_mean-one.observed).to_numpy()
        all_scores.append(dict(function=f,model="TabPFN",family="Tabular transformer",suite="tabpfn",
                               **scores(error[:6],error[6:])))
    return all_scores,dict(benchmark_fits=fits,warnings=dict(warning_types),failures=failures)


def expected_jobs():
    primary=("sine","residual","radial","product")
    jobs={}
    def add(label,functions,kinds,epoch):
        for f in functions:
            for k in kinds:
                jobs[(label,f,k)]=epoch
    add("neural",range(1,8),primary,262144)
    add("neural",[8],primary,65536)
    add("shuffled",range(1,9),primary,65536)
    add("deep",(5,1,7,4),("fourier_residual","gated_experts"),262144)
    add("million",(5,7,3,6),("residual","product"),1048576)
    add("replicate",(4,5),primary,262144)
    add("archive-neural",(4,5),("radial","product","residual"),262144)
    for i in range(1,5):
        add(f"permutation-{i}",(4,),("radial","product"),65536)
        add(f"permutation-{i}",(5,),("residual","product"),65536)
    add("index",(2,3),("single_index",),1048576)
    add("index",(2,),("x1_only",),1048576)
    add("source-net",(7,),("positive_raw","positive_log"),1048576)
    add("source-net",(7,),("positive_log",),2097152)
    add("million",(5,),("residual",),2097152)
    add("long-f4",(4,),("radial","product"),1048576)
    add("symmetry",(5,7,3,8),("deepset_free","deepset_square"),262144)
    return jobs


def neural_results(partial):
    stats,curves,screen,jobs,archive,directions=[],[],[],[],[],[]
    completed=set()
    intended=expected_jobs()
    for (label,f,k),target in intended.items():
        root=RUNTIME/label/f"f{f}-{k}"
        if not (root/"trace.json").exists():
            continue
        trace=read(root/"trace.json")
        run=(read(root/"completion.json") if (root/"completion.json").exists() else {})
        if run.get("epoch")==target and trace["epoch"]==target:
            completed.add((label,f,k))
            jobs.append(dict(label=label,function=f,kind=k,epoch=target,
                             slices=len(run["spec"]["cutoffs"])*len(run["spec"]["seeds"]),
                             parameters=run["parameters_per_network"],completed_utc=run["completed_utc"]))
        spec=trace["spec"]
        assert spec["kind"]==k and spec["function"]==f
        x,y,r=official(f)
        actual=y[r>0]
        sets={}
        for rec in trace["history"]:
            epoch,cut,seed=rec["epoch"],rec["cutoff"],rec["seed"]
            if len(rec["future"])!=10-cut or not np.isfinite(rec["future"]).all():
                raise ValueError(f"Incomplete forecast F{f} {label} {k}")
            key=(epoch,cut,seed)
            if key in sets:
                raise ValueError("Repeated checkpoint row")
            sets[key]=rec
        marks=sorted({ep for ep,_,_ in sets})
        for ep in marks:
            selected=[sets[(ep,6,seed)] for seed in spec["seeds"]]
            future=np.array([row["future"] for row in selected])
            err=abs(future-actual[6:])
            curves.append(dict(label=label,function=f,kind=k,epoch=ep,seeds=spec["seeds"],
                               train=[v["train_nrmse"] for v in selected],seed_mae=err.mean(1).tolist(),
                               ensemble_mae=float(abs(future.mean(0)-actual[6:]).mean())))
            if label=="neural" and ep==65536:
                one=[np.mean([sets[(ep,c,seed)]["future"][0] for seed in spec["seeds"]])-actual[c]
                     for c in range(10)]
                stats.append(dict(function=f,model=k+" network",family="Neural ensemble",suite="neural",
                                  **scores(one[:6],one[6:],future.mean(0)-actual[6:])))
            if label=="index" and k=="single_index":
                for cut in (6,10):
                    parts=[sets[(ep,cut,seed)]["direction_fraction"] for seed in spec["seeds"]]
                    np.testing.assert_allclose(np.sum(parts,axis=1),1.,rtol=1e-5)
                    directions.append(dict(function=f,cutoff=cut,epoch=ep,seeds=spec["seeds"],axis_fractions=parts))
            if label in ("archive-neural","symmetry","long-f4","index","source-net"):
                audit=read(root/f"archive-{ep}.json")
                archive.append(dict(label=label,function=f,kind=k,epoch=ep,n=audit["rows"],
                                    models=[m for m in audit["models"] if m["cutoff"]==6]))
        if {4096,32768,65536}<=set(marks):
            flags=[]
            for seed in spec["seeds"]:
                e0,e1,e2=[np.abs(np.array(sets[(ep,6,seed)]["future"])-actual[6:]).mean()
                          for ep in (4096,32768,65536)]
                passed=sets[(4096,6,seed)]["train_nrmse"]<=.02 and e0-max(e1,e2)>=max(.2*e0,.1*TOLERANCES[f-1])
                flags.append(bool(passed))
            screen.append(dict(label=label,function=f,kind=k,seeds=spec["seeds"],qualifies=flags))
    if not partial and set(intended)!=completed:
        raise ValueError(f"Missing final checkpoints: {sorted(set(intended)-completed)}")
    return stats,dict(curves=curves,screen=screen,jobs=jobs,archive=archive,directions=directions)


def diagnostics():
    f1=read(RUNTIME/"f1-sources/grid-checks.json")
    fit=next(r for r in read(RUNTIME/"f1-sources/fits.json") if r["protocol"]=="full" and r["model"]=="2 source / product wave")
    fp=pd.read_csv(RUNTIME/"f1-sources/predictions.csv",float_precision="round_trip")
    leave=fp[(fp.model==fit["model"])&(fp.protocol=="leave-one-out")]
    f1.update(centres=fit["centres"],amplitudes=fit["amplitudes"],omega=fit["omega"],
              natural_decay=fit["curvature"]*np.log(10),leave_one_max=float(abs(leave.actual-leave.predicted).max()))
    f5=read(RUNTIME/"folded-axis/f5-grid.json")
    jack=f5.pop("jackknife")
    f5["jackknife_corner"]=sum(all(v==PORTAL_MAX for v in j["peak"]) for j in jack)
    f5["jackknife_max_abs"]=max(abs(j["held_error"]) for j in jack)
    f5["jackknife_n"]=len(jack)
    detail=read(RUNTIME/"f5-structure/report.json")
    for key in ("ordered_pairs","violations","largest_reversal"):
        f5[key]=detail[key]
    f5["bounds"]=[b for b in detail["bounds"] if b["training"]=="all"]
    f5["axis_checks"]=[dict(round=a["round"],axis=a["axis"],step=a["step"],loss_per_step=a["slope"],
                             error=a["predicted"]-a["actual"] if a["predicted"] is not None else None)
                        for a in detail["arms"]]
    f4=read(RUNTIME/"f4-radial/transfer.json")
    f4["curved_comparison"]=read(RUNTIME/"f4-radial/curved.json")
    x,y,r=official(4)
    f4["slice"]=[dict(round=int(r[i]),axis=float(x[i,2]),score=float(y[i]))
                 for i in np.flatnonzero(np.isin(r,[7,10,5]))]
    left,mid,right=sorted(row["axis"] for row in f4["slice"])
    f4["curvature_witness"]=2*f4["concavity_deficit"]/((mid-left)*(right-mid))
    from f4_radial import RippleBowl
    from shape_models import Basis, GP
    points=np.repeat(x[r==10],101,axis=0)
    points[:,2]=np.linspace(.33,.45,len(points))
    f4["axis_grid"]=points[:,2].tolist()
    models={"Radial trend with axis waves":RippleBowl("axis","radial"),
            "Additive quadratic":Basis("additive quadratic"),"Matérn 3/2 GP":GP(4,"Matérn 3/2")}
    f4["slice_models"]={name:model.fit(x,y).predict(points).tolist() for name,model in models.items()}
    x,y,r=official(8)
    a=np.column_stack([np.ones(len(x)),x,x**2])
    beta=np.linalg.lstsq(a[r==0],y[r==0],rcond=None)[0]
    d=x.shape[1]
    vertex=np.clip(-beta[1:1+d]/(2*beta[1+d:]),0,PORTAL_MAX).round(6)
    f8=dict(vertex=vertex.tolist(),max_return_error=float(abs(a[r>0]@beta-y[r>0]).max()),
            curvature=beta[1+d:].tolist(),matches=bool(np.all(vertex==x[y.argmax()])))
    return dict(f1=f1,f4=f4,f5=f5,f8=f8,f5_exact=read(RUNTIME/"f5-power-sums/report.json"))


def f7_stress(partial):
    folder=RUNTIME/"f7-sources"
    path=folder/"sensitivity.json"
    if partial and not path.exists():
        return {}
    models=read(path)
    result=[]
    for name in ("2024-raw","2024-log","both-raw","both-log"):
        p=folder/f"{name}-bootstrap.json"
        if partial and not p.exists():
            continue
        sample=read(p)
        draws=sample["draws"]
        if not partial and len(draws)!=256:
            raise ValueError(f"Incomplete F7 resampling panel: {name} has {len(draws)} of 256")
        result.append(dict(scope=sample["selected"]["scope"],loss=sample["selected"]["loss"],
                           count=sample["selected"]["count"],n=len(draws),
                           supported=sum(row["within_008"] for row in draws),
                           contradicted=sum(row["above_008"] for row in draws),
                           gap_quantiles=np.quantile([r["lower"]-r["incumbent_model"] for r in draws],[.1,.5,.9]).tolist(),
                           remote=sum(r["distance_from_best"]>.4 for r in draws)))
    return dict(models=models,bootstrap=result,multistart=read(folder/"multistart.json"))


def slice_profiles(partial):
    profiles=[]
    for f in (5,7):
        for ep in (4096,65536,1048576):
            path=RUNTIME/f"million/f{f}-residual/slices-{ep}.npz"
            if partial and not path.exists():
                continue
            with np.load(path) as v:
                take=v["layout"][:,0]==6
                anchor=v["anchors"][take][0]
                axis,held_axis=v["axes"]
                fixed=int(np.argmin(abs(v["grid"]-anchor[held_axis])))
                curves=v["scores"][take,:, :][:,fixed,:]
                profiles.append(dict(function=f,epoch=ep,axis=int(axis)+1,held_axis=int(held_axis)+1,
                                     held=float(v["grid"][fixed]),grid=v["grid"].round(6).tolist(),
                                     low=curves.min(0).tolist(),middle=np.median(curves,axis=0).tolist(),
                                     high=curves.max(0).tolist()))
    return profiles


def main(partial=False):
    rows,fit_log=statistical()
    neural,training=neural_results(partial)
    rows.extend(neural)
    summary=[]
    for f in range(1,9):
        x,y,r=official(f)
        models=[row for row in rows if row["function"]==f]
        choice=min(models,key=lambda row:row["early"])
        best_late=min(models,key=lambda row:row["late"])
        summary.append(dict(function=f,n=len(y),d=x.shape[1],best=float(y.max()),best_round=int(r[y.argmax()]),
                            epsilon=TOLERANCES[f-1],models=len(models),selected=choice,late_best=best_late))
    audit=read(RUNTIME/"transfer/audit.json")
    for source in audit:
        source.pop("central_repeats",None)
    versions=dict(python=python_version(),**{pkg:version(pkg) for pkg in
                  ("numpy","pandas","scipy","scikit-learn","matplotlib")})
    tabpfn_runtime=read(RUNTIME/"tabpfn/summary.json")["runtime"]
    uncertainty={f"f{f}":read(RUNTIME/f"uncertainty/f{f}.json") for f in (2,3,4,6)}
    data=dict(round=10,environment=dict(statistical=versions,transformer=tabpfn_runtime),official=summary,metrics=rows,fit_log=fit_log,training=training,archive=audit,
              archive_training=read(RUNTIME/"transfer/archived-training.json"),diagnostics=diagnostics(),
              f7=f7_stress(partial),uncertainty=uncertainty,profiles=slice_profiles(partial),probes=read(RUNTIME/"probes.json"),
              recovery=read(RUNTIME/"recovery-stability.json"),reference_audit=audit_references(),
              return_noise=read(RUNTIME/"uncertainty/return-noise.json"),f6_shapes=read(RUNTIME/"uncertainty/f6-shapes.json"),
              concavity=read(RUNTIME/"uncertainty/concavity.json"))
    x7, y7, rounds7 = official(7)
    point = hartmann6.portal_peak()
    data["hartmann6"] = dict(reference=hartmann6.REFERENCE, official=hartmann6.check_official(x7, y7, rounds7),
                            point=point.tolist(), score=float(hartmann6.score(point)),
                            incumbent_score=float(y7.max()))
    destination=RUNTIME/"preview/results.json" if partial else HERE/"results.json"
    write_json(destination,data)
    print(f"{len(rows)} scored function/model pairs; {len(training['jobs'])} completed training jobs. {destination}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial",action="store_true",help="Write a progress snapshot under .runtime.")
    main(parser.parse_args().partial)

