"""Canonical01 development-only seed robustness, reusing exact prior controls.
Run the existing dense scorers for seeds 17 and 29 first. No test scoring,
new training, source writes or random-control re-computation.
"""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path, PureWindowsPath
import numpy as np
from threadpoolctl import threadpool_limits
import analyze_shockfm_transitions_v2 as v2
import analyze_shockfm_native_events_v1 as native

ROOT = Path(__file__).resolve().parent.parent
RES = ("1s", "250ms")
SEEDS = (2026, 17, 29)
POLICIES = ("train_calibrated", "retrospective_equal_budget")
FAMILIES = ("native_block", "pca", "random_projection", "random_transformer")

def require(ok, message):
    if not ok:
        raise ValueError(message)

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def dirs(root, seed):
    return [root / f"canonical01_{res}_e30_s{seed}" /
            ("dense_scores_best" if res == "1s" else "dense_scores_best_1s_aligned")
            for res in RES]

def delta(h, j):
    return h[j+1].astype(float) - h[j]

def groups(res, family):
    if family == "native_block":
        return [f"{res}_native_block_mahal"]
    if family == "pca":
        return [f"{res}_pca_mahal"]
    prefix = "rp" if family == "random_projection" else "random_transformer"
    return [f"{res}_{prefix}_{s}_mahal" for s in SEEDS]

def strata_for(t, x, j, y, past, n):
    tt=t[j]
    strata=((tt//(3600*v2.SEC)%24)*36
        +np.searchsorted(n["activity_cuts"],x[j,2],side="right")*9
        +np.searchsorted(n["past_activity_cuts"],past,side="right")*3
        +np.where(abs(x[j,1])==0,0,np.where(abs(x[j,1])<=.25,1,2)))
    strength=v2.prechange_strength(y[:,v2.PRECHANGE_SLICE],np.asarray(n["prechange_scale"]))
    return strata*3+np.searchsorted(n["prechange_cuts"],strength,side="right")

def event_result(t, z, y, strata, threshold, budget):
    result={}
    for policy, ix in zip(POLICIES, (native.chronological(t,z,threshold),
                                   native.ranked_events(t,z,budget))):
        native.check_spacing(t,ix)
        result[policy]={"n":len(ix),"events_per_eligible_hour":len(ix)*3600/len(t),
            "matched_refined":native.matched_events(y,t,ix,strata)}
    return result

def verify_config(folder, meta, baseline, seed):
    cfg=read(folder.parent/"run_config.json")
    args=cfg["args"]
    require(args["seed"]==seed and args["epochs"]==30 and args["batch_size"]==64
            and args["lr"]==.0003 and args["resolution"]==baseline["args"]["resolution"],
            f"Unexpected training recipe: {folder}")
    for key in ("config","token_schema","n_params","model_source_sha256","train_script_sha256","baselines"):
        require(cfg[key]==baseline[key], f"Run differs from seed 2026: {key}")
    require(cfg["token_schema"]["token_sha256"]==meta["token_sha256"],"Token hash mismatch")
    rows=[json.loads(l) for l in (folder.parent/"training_log.jsonl").read_text().splitlines() if l]
    require([x["epoch"] for x in rows]==list(range(1,31)),"Incomplete training")
    best=min(rows,key=lambda x:x["val"]["sum_group_nll"])
    require(best["epoch"]==meta["epoch"],"Dense score did not use best checkpoint")
    require(v2.sha(folder.parent/"shockfm_best.pt")==meta["checkpoint_sha256"],"Checkpoint hash mismatch")
    return best["val"]["sum_group_nll"]

def run(a):
    n=read(a.native); prior=read(a.ablation); m=prior["manifest"]
    require(n["version"]=="native-events-v1" and m["version"]=="representation-ablation-v1"
            and not m["linear_only"] and m["dim"]==128 and m["seeds"]==list(SEEDS),"Wrong control experiment")
    require(m["native_summary_sha256"]==v2.sha(a.native) and m["source_hashes"]==n["source_hashes"],
            "Control provenance mismatch")
    require(v2.sha(Path(v2.__file__))==n["source_hashes"]["transition_v2"]
            and v2.sha(Path(native.__file__))==n["source_hashes"]["script"],"Original analysis code changed")
    require(n["cooldown_seconds"]==20 and n["events_per_hour_target"]==12.5
            and n["outcome_columns"]==list(v2.OUTCOMES),"Protocol mismatch")
    base=dirs(a.training_root,2026)
    b1,b4,train,val=v2.read_meta(*base)
    base_meta=[b1,b4]; specs=train+val
    require([x[0] for x in train]==n["train_dates"]==m["train_dates"]
            and [x[0] for x in val]==n["validation_dates"]==m["validation_dates"]
            and len(train)==120 and len(val)==20,"Canonical01 split mismatch")
    for i,k in enumerate(("one","quarter")):
        require(v2.sha(base[i]/"score_summary.json")==n["source_hashes"][k],"Baseline score manifest mismatch")
        require(base_meta[i]["checkpoint_sha256"]==m["model_info"][RES[i]]["checkpoint_sha256"],"Baseline checkpoint mismatch")
    configs=[read(f.parent/"run_config.json") for f in base]
    previous={r["day"]:r for r in prior["validation"]}
    old_native={r["day"]:r for r in n["validation"]}
    require(set(previous)==set(old_native)==set(n["validation_dates"]),"Validation rows mismatch")
    # Verify every reused control source file, including native bar inputs, once.
    for day,_,_ in specs:
        entries=m["inputs"][day]
        for i,res in enumerate(RES):
            bars=ROOT/"data/processed/shockfm_dataset_v2"/("canonical01_1s" if res=="1s" else "canonical01")/f"bars_{day}.npz"
            for file in (base[i]/f"scores_{day}.npz",bars):
                expected=[h for f,h in entries.items()
                          if PureWindowsPath(f).name==file.name and PureWindowsPath(f).parent.name==file.parent.name]
                require(len(expected)==1 and v2.sha(file)==expected[0],f"Original input changed: {file}")
    daily={str(s):{} for s in SEEDS}; thresholds={}; counts={}; hashes={}; losses={}
    for day in previous:
        for res in RES:
            name=f"{res}_trained_mahal"
            src=previous[day]["methods"][name]["events"]
            prev=old_native[day]["methods"][f"latent_{res}_shift_mahal"]["events"]
            for pol in POLICIES:
                require(src[pol]["n"]==prev[pol]["n"] and src[pol]["matched_refined"]["matched_n"]==prev[pol]["matched_refined"]["matched_n"],"Original trained results differ")
                for k in ("difference","observed","control"):
                    x=src[pol]["matched_refined"][k]; y=prev[pol]["matched_refined"][k]
                    require((x is None)==(y is None),"Original matching differs")
                    if x is not None:
                        np.testing.assert_allclose([x[z] for z in v2.OUTCOMES],[y[z] for z in v2.OUTCOMES],rtol=1e-7,atol=1e-9)
            daily["2026"].setdefault(day,{})[res]={p:{"n":src[p]["n"],"events_per_eligible_hour":src[p]["events_per_eligible_hour"],"matched_refined":src[p]["matched_refined"]} for p in POLICIES}
    thresholds["2026"]={res:prior["thresholds"][f"{res}_trained_mahal"] for res in RES}
    counts["2026"]={res:prior["training_event_counts"][f"{res}_trained_mahal"] for res in RES}
    for seed in (17,29):
        folder=dirs(a.training_root,seed)
        s1,s4,tr,va=v2.read_meta(*folder)
        require(tr==train and va==val,"New score universe differs")
        metas=(s1,s4); losses[str(seed)]={}; hashes[str(seed)]={}
        for i,res in enumerate(RES):
            require(metas[i]["token_sha256"]==base_meta[i]["token_sha256"]
                    and metas[i]["script_sha256"]==base_meta[i]["script_sha256"],"Scoring or token provenance differs")
            losses[str(seed)][res]=verify_config(folder[i],metas[i],configs[i],seed)
        def load(spec,first):
            day,_,nrow=spec
            for f in folder:
                p=f/f"scores_{day}.npz"; digest=v2.sha(p)
                if first: hashes[str(seed)][str(p.resolve())]=digest
                else: require(hashes[str(seed)][str(p.resolve())]==digest,"New score changed during evaluation")
            t,x,h,_,_=v2.read_day(*folder,day,nrow)
            # Base pair shares exact states/timestamps by prior hash-verified alignment.
            with np.load(base[0]/f"scores_{day}.npz",allow_pickle=False) as ref:
                np.testing.assert_array_equal(t,ref["close_us"])
                np.testing.assert_array_equal(x,ref["state"])
            j=v2.indices(t)
            require(len(j)>0,f"No eligible data {day}")
            return t,x,h,j
        moments=[None,None]; total=0
        for spec in train:
            t,x,h,j=load(spec,True); total+=len(j)
            for i in range(2):
                z=v2.moments(delta(h[i],j))
                moments[i]=z if moments[i] is None else tuple(a+b for a,b in zip(moments[i],z))
            print("FIT",seed,spec[0],flush=True)
        require(total==n["train_eligible_n"],"Training eligibility differs")
        fits=[v2.metric(z) for z in moments]; scores=[[],[]]
        def score(h,j,i):
            return v2.shift_scores({"h":delta(h[i],j)},{"h":fits[i]})["h_mahal"]
        for spec in train:
            t,x,h,j=load(spec,False)
            for i in range(2): scores[i].append((t[j],score(h,j,i)))
            print("CALIBRATE",seed,spec[0],flush=True)
        th=[native.calibrate_event_threshold(z,n["train_target_events"]) for z in scores]
        del scores
        thresholds[str(seed)]={r:v[0] for r,v in zip(RES,th)}
        counts[str(seed)]={r:v[1] for r,v in zip(RES,th)}
        for spec in val:
            day=spec[0];t,x,h,j=load(spec,True)
            require(len(j)==previous[day]["eligible_n"],"Validation eligibility differs")
            _,_,y,past=v2.parts(t,x,h,j)
            np.testing.assert_allclose(y.mean(0),[previous[day]["all"][k] for k in v2.OUTCOMES],rtol=1e-7,atol=1e-9)
            st=strata_for(t,x,j,y,past,n)
            budget=previous[day]["retrospective_budget"]
            require(budget==round(len(j)/3600*12.5),"Budget mismatch")
            daily[str(seed)][day]={r:event_result(t[j],score(h,j,i),y,st,th[i][0],budget)
                                    for i,r in enumerate(RES)}
            print("VALIDATE",seed,day,flush=True)
    # Compare each independently trained seed against the same earlier controls,
    # using equal-weight paired days and all individual control seeds.
    rows=[]
    for seed in SEEDS:
        for res in RES:
            for pol in POLICIES:
                for family in FAMILIES:
                    for outcome in v2.OUTCOMES:
                        diffs={}
                        for day in previous:
                            z=daily[str(seed)][day][res][pol]["matched_refined"]["difference"]
                            cs=[previous[day]["methods"][k]["events"][pol]["matched_refined"]["difference"] for k in groups(res,family)]
                            if z is not None and all(c is not None for c in cs):
                                diffs[day]=float(z[outcome]-np.mean([c[outcome] for c in cs]))
                        ds=list(diffs.values())
                        rows.append({"seed":seed,"resolution":res,"policy":pol,"control_family":family,"outcome":outcome,
                            "days":len(ds),"positive_days":sum(d>0 for d in ds),
                            "mean_paired_day_difference":float(np.mean(ds)) if ds else None,"day_differences":diffs})
    # Seed 2026 contrasts must reproduce previously reported numbers.
    for r in rows:
        if r["seed"]!=2026: continue
        old=next(z for z in prior["paired_day_contrasts"] if all(z[k]==r[k] for k in ("resolution","policy","control_family","outcome")))
        require(r["days"]==old["days"] and r["positive_days"]==old["positive_days"],"Baseline contrast mismatch")
        require(r["day_differences"].keys()==old["day_differences"].keys(),"Baseline paired dates mismatch")
        np.testing.assert_allclose(list(r["day_differences"].values()),list(old["day_differences"].values()),rtol=1e-7,atol=1e-9)
    result={"scope":"Development only; all three trained seeds retained; prior controls reused, no holdout scored; date-level descriptive comparisons",
        "native_sha256":v2.sha(a.native),"ablation_sha256":v2.sha(a.ablation),"script_sha256":v2.sha(Path(__file__)),
        "train_dates":n["train_dates"],"validation_dates":n["validation_dates"],"new_score_hashes":hashes,
        "best_val_nll":losses,"thresholds":thresholds,"training_event_counts":counts,
        "daily":daily,"paired_day_contrasts":rows}
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"seed_robustness_summary.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    fields=[k for k in rows[0] if k!="day_differences"]
    with (a.out/"seed_robustness_metrics.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
    print("COMPLETE",a.out,flush=True)

def self_test():
    v2.self_test();native.self_test()
    t=np.arange(200)*v2.SEC; x=np.zeros((200,9));x[:,2]=1
    rng=np.random.default_rng(2026); h=rng.normal(size=(200,128))
    j=v2.indices(t);d=delta(h,j);fit=v2.metric(v2.moments(d))
    z=v2.shift_scores({"h":d},{"h":fit})["h_mahal"]
    y=np.ones((len(j),len(v2.OUTCOMES)))
    out=event_result(t[j],z,y,np.zeros(len(j),int),np.quantile(z,.95),3)
    assert out["retrospective_equal_budget"]["n"]==3
    assert len(groups("1s","random_transformer"))==3
    print("PASS: seed-specific metric and unchanged event policies.",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training-root",type=Path,default=ROOT/"outputs/shockfm_training_v2")
    p.add_argument("--native",type=Path,default=ROOT/"outputs/shockfm_native_events_canonical01/native_event_summary.json")
    p.add_argument("--ablation",type=Path,default=ROOT/"outputs/shockfm_representation_ablation_canonical01/representation_ablation_summary.json")
    p.add_argument("--out",type=Path,default=ROOT/"outputs/shockfm_seed_robustness_canonical01")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    with threadpool_limits(limits=2):
        self_test()
        if not a.self_test:
            require(not a.out.exists(),f"Output already exists: {a.out}")
            run(a)

if __name__=="__main__":
    main()
