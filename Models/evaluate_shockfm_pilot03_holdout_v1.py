"""Frozen Pilot03 holdout: separate freeze and evaluate commands.

Freeze: verify development provenance, replay training calibration, preserve
all scoring fits, specify primary contrast. No test bar or token reads.
Evaluate: only the eight reserved dates, fixed parameters, daily resumable
outputs; no model training, fit, threshold tuning, or changed source files.
Requires existing Pilot03 scripts and completed representation ablation.
"""
from __future__ import annotations
import argparse, csv, json, os, time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import analyze_shockfm_representation_ablation_v1 as ab
import analyze_shockfm_native_events_v1 as nat
import analyze_shockfm_transitions_v2 as v2
import score_shockfm_v3 as sc1
import score_shockfm_250ms_v4 as sc4
import fit_shockfm_tokenizer_v3 as tok

ROOT=Path(__file__).resolve().parent.parent
SEEDS=ab.SEEDS
OUT=v2.OUTCOMES
POLICIES=ab.POLICIES
SEC=1_000_000
TEST=("2024-05-15","2024-05-16","2024-05-17","2024-05-20",
      "2024-05-21","2024-05-22","2024-05-23","2024-05-24")
FAMILIES={"native_block":["native_block"],"pca":["pca"],
          "random_projection":[f"rp_{s}" for s in SEEDS],
          "random_transformer":[f"random_transformer_{s}" for s in SEEDS]}
LINEAR=["pca",*[f"rp_{s}" for s in SEEDS]]
NEW=LINEAR+FAMILIES["random_transformer"]
PROTOCOL={
 "version":"pilot03-holdout-v1",
 "status":"Prospective for Pilot03 reserved test dates only; chosen using development results, not a preregistration of the whole research project.",
 "primary":{"resolution":"250ms","policy":"retrospective_equal_budget",
    "outcome":"activity_shift5","contrast":"trained minus arithmetic mean of three random Transformer seeds; paired equal-weight date-level refined matched differences"},
 "key_secondary":{"resolution":"250ms","policy":"retrospective_equal_budget",
    "outcome":"post_to_late_activity","contrast":"same paired trained-minus-random-Transformer contrast"},
 "supporting":"1s replication, chronological thresholds, native/PCA/random projection, all individual seeds, other existing outcomes, absolute and matched outcomes, coverage and rates. No positive price-excursion requirement.",
 "interpretation":"Report primary magnitude, sign, date-level coverage and uncertainty without post-hoc endpoint switching. Positive mean and majority of available paired dates supports directional replication; not proof of significance, causality or economic returns. Missing pairs disclosed, no imputation. If no matched days, inconclusive.",
 "uncertainty":"Descriptive percentile interval from 10000 paired date resamples, RNG 2026; assumes exchangeable dates and is fragile with eight potentially serially dependent dates. No independent-event inference or multiplicity-adjusted significance claims.",
 "context":"Exact existing 19-second rolling context, common whole-second decision grid; no within-target information in hidden at t-1; adjacent hidden difference known at close t. Eligibility requires full observed history and future outcome coverage; retrospective common universe.",
 "score":"Existing full 128d centered correlation Mahalanobis RMS with ridge .05; native per-position 20d block metric. Frozen training-only projections, moments, thresholds, matching cuts.",
 "selection":"Strict score > training threshold in chronological order, 20s cooldown; separate retrospective equal-budget ranked selection (not executable online), round(eligible seconds / 3600 * 12.5) per day, stable ties.",
 "matching":"Existing refined strata (date, raw-clock hour, current event-count quartiles, past 5s activity tertiles, absolute return bin, early-to-recent state-change tertile); exclude unselected controls strictly within 20s of any picked event; >=20 controls per stratum; no causal effect claim.",
 "test_dates":list(TEST),"random_seeds":list(SEEDS),
 "test_policy":"One frozen evaluation. Resume interrupted execution only under identical frozen inputs and code. No tuning, retraining or changing endpoints after test access. No production use."
}


def require(ok,msg):
    if not ok: raise ValueError(msg)


def read(p):return ab.read_json(p)
def write(p,x):ab.write_json(p,x)


def paths(a):
    return {"1s":(a.one_data,a.one_dir,1000),"250ms":(a.quarter_data,a.quarter_dir,250)}


def get_inputs(a):
    old=read(a.ablation/"representation_ablation_summary.json")
    prior=read(a.native_summary)
    m=old["manifest"]
    require(m==read(a.ablation/"manifest.json"),"Ablation manifest mismatch")
    require(not m["linear_only"] and m["dim"]==128 and m["seeds"]==list(SEEDS),"Incomplete ablation")
    require(m["native_summary_sha256"]==v2.sha(a.native_summary),"Native summary changed")
    require(m["ablation_script_sha256"]==v2.sha(Path(ab.__file__)),"Ablation code changed")
    require(m["source_hashes"]==prior["source_hashes"],"Native provenance mismatch")
    s,r,train,val=v2.read_meta(a.one_dir,a.quarter_dir)
    require(len(train)==24 and len(val)==8 and [d[0] for d in train]==m["train_dates"]
        and [d[0] for d in val]==m["validation_dates"],"Pilot03 development split mismatch")
    require(prior["events_per_hour_target"]==12.5 and prior["cooldown_seconds"]==20,"Unexpected event policy")
    require(all(n==old["train_target_events"] for n in old["training_event_counts"].values()),"Training counts mismatch")
    meta={"1s":s,"250ms":r}; inputs={}; files={}
    def note(p):
        p=p.resolve();files[str(p)]=v2.sha(p);return files[str(p)]
    for k,mod in (("transition_v2",v2),("script",nat)):
        require(note(Path(mod.__file__))==m["source_hashes"][k],"Development script mismatch")
    for mod in (tok,sc1,sc4):
        require(note(Path(mod.__file__))==m["code_hashes"][Path(mod.__file__).name],"Scoring source mismatch")
    note(Path(__file__));note(Path(ab.__file__))
    note(a.native_summary);note(a.ablation/"manifest.json");note(a.ablation/"representation_ablation_summary.json")
    for res,(folder,sf,step) in paths(a).items():
        schema,prov=nat.load_source(folder,meta[res],train+val,step)
        require([x["day"] for x in schema["per_day"] if x["split"]=="test"]==list(TEST),"Reserved test date mismatch")
        for k in ("schema_sha256","token_schema_sha256","token_sha256"):
            require(prov[k]==prior["source_datasets"][res][k],"Native dataset provenance mismatch")
        assert all(x["split"] in ("train","val","test") for x in schema["per_day"])
        spec_path=folder/f"tokens_{res}_v2/token_schema.json";spec=read(spec_path)
        note(folder/"shockfm_schema.json");note(spec_path)
        require(note(sf/"score_summary.json")==m["source_hashes"]["one" if res=="1s" else "quarter"],"Score summary changed")
        require(note(sf.parent/"shockfm_best.pt")==m["model_info"][res]["checkpoint_sha256"],"Checkpoint changed")
        note(sf.parent/"run_config.json")
        note(a.ablation/f"linear_basis_{res}.npz");note(a.ablation/f"metric_{res}.npz")
        inputs[res]=(folder,sf,schema,spec,meta[res])
    import shockfm_model
    require(note(Path(shockfm_model.__file__))==m["model_info"]["1s"]["model_source_sha256"]==m["model_info"]["250ms"]["model_source_sha256"],"Model source changed")
    require(np.__version__==m["numpy"],"NumPy version differs from ablation")
    # Verify existing train/validation files only. No test data are opened here.
    for day,_,_ in train+val:
        known=m["inputs"][day]
        for res,(folder,sf,_,_,_) in inputs.items():
            for p in (folder/f"bars_{day}.npz",sf/f"scores_{day}.npz"):
                require(note(p)==known[str(p.resolve())],f"Changed development input {p}")
    print("PASS: development file, model, dataset and script provenance; test dates still sealed.",flush=True)
    return old,prior,train,val,inputs,files


def read_fits(a,res,rawdim):
    with np.load(a.ablation/f"linear_basis_{res}.npz",allow_pickle=False) as f:
        sd=f["sd"];basis=[f[n] for n in LINEAR]
    require(sd.shape==(rawdim,) and np.all(sd>0) and all(b.shape==(rawdim,128) for b in basis),"Linear fit shape")
    proj=np.concatenate([b/sd[:,None] for b in basis],axis=1).astype(np.float32)
    with np.load(a.ablation/f"metric_{res}.npz",allow_pickle=False) as f:
        fits={f"{res}_{n}":tuple(f[f"{res}_{n}_{k}"] for k in ("mu","sd","invsqrt")) for n in NEW+["trained"]}
    require(all(f[0].shape==(128,) and f[1].shape==(128,) and f[2].shape==(128,128)
            and np.all(f[1]>0) and all(np.isfinite(x).all() for x in f) for f in fits.values()),"Invalid metric fit")
    return proj,fits


def mahal(d,fits,threads):
    # Previous ablation used two BLAS threads for trained scoring.
    out={};rest={}
    for k,z in d.items():
        if k.endswith("_trained"):
            with threadpool_limits(limits=2):
                out.update(v2.shift_scores({k:z},fits))
        else:rest[k]=z
    with threadpool_limits(limits=threads):out.update(v2.shift_scores(rest,fits))
    return {k:z for k,z in out.items() if k.endswith("_mahal")}


def load_model_set(a,inputs,old):
    models={}
    for res,(_,sf,_,sp,meta) in inputs.items():
        model=ab.load_models(a,sf,meta,sp,res)
        require(model[-1]==old["manifest"]["model_info"][res],"Inference environment differs from ablation; use same GPU/PyTorch")
        models[res]=model
    return models


def model_deltas(bars,c,j,schema,spec,models,res,batch,trained=True):
    """Use exact original random prefix path and original trained scorer path.
    Trained row i is pre-target, so h[j+1]-h[j] is known at close t[j].
    """
    torch,device,model,random,_=models
    q=1000//schema["step_ms"]
    idx=np.union1d(j,j+1);u=np.searchsorted(idx,j);v=np.searchsorted(idx,j+1)
    r=np.empty((len(idx),len(random),128),np.float32)
    h=np.empty((len(idx),128),np.float32) if trained else None
    for lo in range(0,len(idx),batch):
        sub=idx[lo:lo+batch]; ends=c[sub]-q
        z=ab.prefix_tokens(bars,ends,schema,spec)
        if lo==0:
            starts=c[sub]-20*q+1
            exact=(sc1.window_tokens(bars,starts,schema,spec)[0] if q==1
                   else sc4.window_tokens(bars,starts,schema,spec))
            np.testing.assert_array_equal(z,exact[:,:19*q])
        for k,net in enumerate(random.values()):
            r[lo:lo+len(sub),k]=ab.infer(z,net,torch,device,spec["groups"])
        if trained:
            if q==1:
                h[lo:lo+len(sub)]=ab.infer(z,model,torch,device,spec["groups"])
            else:
                # Reproduce the original 250ms scorer's full causal pass:
                # final_norm position 75 sees only the preceding 19 seconds.
                # Check against strictly prefix-only inference on first batch.
                starts=c[sub]-80+1
                full=sc4.window_tokens(bars,starts,schema,spec)
                tensor=torch.from_numpy(full.astype(np.int64)).to(device)
                captured=[]
                hook=model.final_norm.register_forward_hook(
                    lambda mod,inp,output:captured.append(output[:,75,:].detach()))
                try:
                    with torch.inference_mode():
                        model({g:tensor[:,:79,k] for k,g in enumerate(spec["groups"])})
                finally:hook.remove()
                require(len(captured)==1,"Unexpected full-pass hook count")
                hv=captured[0].float().cpu().numpy()
                if lo==0:
                    np.testing.assert_allclose(hv,ab.infer(z,model,torch,device,spec["groups"]),rtol=1e-3,atol=2e-4)
                h[lo:lo+len(sub)]=hv
    d={f"{res}_{n}":(r[v,k]-r[u,k]).astype(float) for k,n in enumerate(random)}
    if trained:
        require(np.isfinite(h).all(),"Nonfinite trained hidden")
        d[f"{res}_trained"]=h[v].astype(float)-h[u]
    return d,h,idx


def state_from_bars(bars,starts,schema,spec,batch):
    xs=[]
    for i in range(0,len(starts),batch):
        _,d=sc1.window_tokens(bars,starts[i:i+batch],schema,spec)
        xs.append(np.stack([d[f][:,-1] for f in v2.STATE],axis=1))
    return np.concatenate(xs).astype(float)


def freeze(a):
    require(not a.out.exists(),"Output exists; preserve it. Do not refreeze after test access.")
    old,prior,train,val,inputs,files=get_inputs(a)
    models=load_model_set(a,inputs,old)
    m=old["manifest"]; batch=m["batch_size"];threads=m["threads"]
    fits_native={}; replay={}
    for res,(folder,sf,schema,spec,_) in inputs.items():
        rawdim=19*(1000//schema["step_ms"])*len(nat.CHANNELS)
        proj,fits=read_fits(a,res,rawdim)
        mom=nat.NativeMoments()
        # The native block moments were not saved in the preceding study.
        # Reconstruct the identical training-only fit; never use validation or test.
        with threadpool_limits(limits=2):
            for day_spec in train:
                day=day_spec[0];t,x,h,j=ab.data(a,day_spec)
                bars,c=nat.read_native(folder,schema,day,t,x)
                for d in nat.native_deltas(bars,c,j,schema,512):mom.add(d)
                print("NATIVE FIT",res,day,flush=True)
            fit=mom.fit()
        fits_native[res]=fit
        scores={};native_name=f"{res}_native_block_mahal"
        for i,day_spec in enumerate(train):
            day=day_spec[0];t,x,h,j=ab.data(a,day_spec)
            bars,c=nat.read_native(folder,schema,day,t,x)
            cp=a.ablation/"cache"/f"{res}_{day}.npz"
            files[str(cp.resolve())]=v2.sha(cp)
            with np.load(cp,allow_pickle=False) as f:
                np.testing.assert_array_equal(f["t"],t[j]);z=f["delta"]
            require(z.shape==(len(j),len(NEW),128) and np.isfinite(z).all(),"Cache mismatch")
            if i==0:
                # Recreate initial random weights, token prefixes and deltas
                # before opening test paths; validate against actual ablation cache.
                jj=j[:batch]
                new,hh,idx=model_deltas(bars,c,jj,schema,spec,models[res],res,batch)
                k=0 if res=="1s" else 1
                np.testing.assert_allclose(hh,h[k][idx],rtol=1e-3,atol=2e-4)
                for n in FAMILIES["random_transformer"]:
                    np.testing.assert_allclose(new[f"{res}_{n}"],z[:len(jj),NEW.index(n)],rtol=1e-3,atol=4e-4)
                raw=next(nat.native_deltas(bars,c,jj,schema,batch)).reshape(len(jj),rawdim)
                np.testing.assert_allclose((raw.astype(np.float32)@proj).reshape(len(jj),4,128),
                    z[:len(jj),:4],rtol=1e-4,atol=1e-5)
                print("PASS: frozen linear projections, randomized initializations and trained hidden reproduced.",flush=True)
            d={f"{res}_{n}":z[:,k].astype(float) for k,n in enumerate(NEW)}
            h0=h[0 if res=="1s" else 1]
            d[f"{res}_trained"]=h0[j+1].astype(float)-h0[j]
            zz=mahal(d,fits,threads);raw=[]
            with threadpool_limits(limits=2):
                for delta in nat.native_deltas(bars,c,j,schema,512):raw.append(nat.native_scores(delta,fit)[1])
            zz[native_name]=np.concatenate(raw)
            for name,s in zz.items():scores.setdefault(name,[]).append((t[j],s))
            print("TRAIN REPLAY",res,day,flush=True)
        for name,ds in scores.items():
            th,n=nat.calibrate_event_threshold(ds,old["train_target_events"])
            saved=old["thresholds"][name]
            np.testing.assert_allclose(th,saved,rtol=1e-7,atol=1e-9,err_msg=name)
            require(n==old["training_event_counts"][name],"Training recalibration count mismatch")
            fixed_count=sum(len(nat.chronological(t,s,saved)) for t,s in ds)
            require(abs(fixed_count-n)<=1,"Frozen training threshold replay differs by >1 event")
            replay[name]={"frozen_threshold":saved,"reconstructed_threshold":th,
                          "training_events_at_frozen_threshold":fixed_count,"reconstructed_training_events":n}
        del scores
    # Freeze has still never opened a test bar file.
    a.out.mkdir(parents=True,exist_ok=False)
    p=a.out/"native_fits.npz"
    np.savez(p,**{f"{res}_{k}":v for res,fit in fits_native.items() for k,v in zip(("mu","sd","w"),fit)})
    files[str(p.resolve())]=v2.sha(p)
    record={"protocol":PROTOCOL,"source_paths":{k:str(v.resolve()) for k,v in vars(a).items() if isinstance(v,Path)},
        "development_inputs_sha256":files,"threshold_replay":replay,"thresholds":old["thresholds"],
        "matching":{"activity_cuts":prior["activity_cuts"],"past_activity_cuts":prior["past_activity_cuts"],
                    "prechange_scale":prior["prechange_scale"],"prechange_cuts":prior["prechange_cuts"]},
        "environment":{"batch_size":batch,"threads":threads,"device":a.device,"numpy":np.__version__,
                       "model_info":m["model_info"]},"test_bar_files_opened":False,
        "created_utc":__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()}
    write(a.out/"freeze_manifest.json",record)
    print("FROZEN",a.out/"freeze_manifest.json",flush=True)
    print("SHA256",v2.sha(a.out/"freeze_manifest.json"),flush=True)
    print("No test bar files opened. Run --evaluate only after reviewing the freeze.",flush=True)


def load_frozen(a):
    fp=a.out/"freeze_manifest.json";f=read(fp);require(f["protocol"]==PROTOCOL,"Protocol mismatch")
    require(f["source_paths"]=={k:str(v.resolve()) for k,v in vars(a).items() if isinstance(v,Path)},"Paths differ from freeze")
    require(f["environment"]["device"]==a.device and f["environment"]["numpy"]==np.__version__,"Environment differs from freeze")
    for p,h in f["development_inputs_sha256"].items():require(v2.sha(Path(p))==h,f"Frozen input changed: {p}")
    old=read(a.ablation/"representation_ablation_summary.json")
    s,r,train,val=v2.read_meta(a.one_dir,a.quarter_dir);inputs={}
    for res,(folder,sf,step) in paths(a).items():
        meta=s if res=="1s" else r
        schema,_=nat.load_source(folder,meta,train+val,step)
        spec=read(folder/f"tokens_{res}_v2/token_schema.json")
        require([x["day"] for x in schema["per_day"] if x["split"]=="test"]==list(TEST),"Test dates changed")
        inputs[res]=(folder,sf,schema,spec,meta)
    models=load_model_set(a,inputs,old)
    return f,inputs,models,v2.sha(fp)


def eval_day(a,day,f,inputs,models):
    batch=f["environment"]["batch_size"];threads=f["environment"]["threads"]
    folder,_,schema,spec,_=inputs["1s"]
    with np.load(folder/f"bars_{day}.npz",allow_pickle=False) as b:
        bars=b["bars"];valid=b["valid"];close=b["close_us"]
    starts=sc1.valid_starts(valid,schema["warmup_s"],1000);t=close[starts+19]
    require(np.all(t.astype("datetime64[us]").astype("datetime64[D]")==np.datetime64(day)),"Raw-clock date mismatch")
    x=state_from_bars(bars,starts,schema,spec,batch);j=v2.indices(t)
    require(len(j)>0 and np.isfinite(x).all(),"No eligible state")
    # Outcomes are independent of hidden arrays; V2 parts also computes
    # unused latent differences, so use zero placeholders for those only.
    h0=np.zeros((len(t),128),np.float32)
    _,_,y,past=v2.parts(t,x,[h0,h0],j)
    tt=t[j];xx=x[j];m=f["matching"]
    strata=((tt//(3600*SEC)%24)*36+np.searchsorted(m["activity_cuts"],xx[:,2],side="right")*9+
        np.searchsorted(m["past_activity_cuts"],past,side="right")*3+np.where(abs(xx[:,1])==0,0,np.where(abs(xx[:,1])<=.25,1,2)))
    strata=strata*3+np.searchsorted(m["prechange_cuts"],v2.prechange_strength(y[:,v2.PRECHANGE_SLICE],np.array(m["prechange_scale"])),side="right")
    budget=round(len(j)/3600*12.5);scores={}
    for res,(folder,_,schema,spec,_) in inputs.items():
        bars,c=nat.read_native(folder,schema,day,t,x)
        rawdim=19*(1000//schema["step_ms"])*len(nat.CHANNELS)
        proj,fits=read_fits(a,res,rawdim)
        with np.load(a.out/"native_fits.npz",allow_pickle=False) as z:
            rawfit=tuple(z[f"{res}_{k}"] for k in ("mu","sd","w"))
        projected=[];raw=[]
        for delta in nat.native_deltas(bars,c,j,schema,batch):
            with threadpool_limits(limits=threads):
                projected.append((delta.reshape(len(delta),rawdim).astype(np.float32)@proj).reshape(len(delta),4,128))
            with threadpool_limits(limits=2):raw.append(nat.native_scores(delta,rawfit)[1])
        pp=np.concatenate(projected)
        d={f"{res}_{n}":pp[:,k].astype(float) for k,n in enumerate(LINEAR)}
        d1,_,_=model_deltas(bars,c,j,schema,spec,models[res],res,batch)
        d.update(d1);scores.update(mahal(d,fits,threads))
        scores[f"{res}_native_block_mahal"]=np.concatenate(raw)
    require(set(scores)==set(f["thresholds"]) and all(np.isfinite(z).all() for z in scores.values()),"Score methods mismatch")
    def means(ix):return dict(zip(OUT,y[ix].mean(0).tolist())) if len(ix) else None
    report={"day":day,"eligible_n":len(j),"retrospective_budget":budget,"all":means(np.arange(len(j))),"methods":{}}
    rows=[]
    for name,score in scores.items():
        top=np.argsort(-score,kind="stable")[:max(1,len(j)//100)]
        method={"top1_n":len(top),"top1":means(top),"top1_matched_refined":v2.matched(y,top,strata),"events":{}}
        for pol,ix in zip(POLICIES,(nat.chronological(tt,score,f["thresholds"][name]),nat.ranked_events(tt,score,budget))):
            nat.check_spacing(tt,ix)
            method["events"][pol]={"n":len(ix),"events_per_eligible_hour":len(ix)*3600/len(j),"outcome":means(ix),
                "matched_refined":nat.matched_events(y,tt,ix,strata)}
            for i in ix:rows.append({"day":day,"method":name,"policy":pol,
                "close_ts_raw":str(np.datetime64(int(tt[i]),"us")),"score":float(score[i]),**dict(zip(OUT,y[i].tolist()))})
        report["methods"][name]=method
    return report,rows


def aggregate(reports):
    metrics=[];contrasts=[]
    for res in ("1s","250ms"):
        for policy in POLICIES:
            for n in ["trained",*NEW,"native_block"]:
                name=f"{res}_{n}_mahal";es=[r["methods"][name]["events"][policy] for r in reports]
                for k in OUT:
                    vals=[e["matched_refined"]["difference"][k] for e in es if e["matched_refined"]["difference"] is not None]
                    un=[e["outcome"][k] for e in es if e["outcome"] is not None]
                    metrics.append({"resolution":res,"method":name,"policy":policy,"outcome":k,
                      "events":sum(e["n"] for e in es),"matched_events":sum(e["matched_refined"]["matched_n"] for e in es),
                      "days_matched":len(vals),"mean_day_matched_difference":float(np.mean(vals)) if vals else None,
                      "mean_day_unconditional":float(np.mean(un)) if un else None})
            for family,ns in FAMILIES.items():
                for k in OUT:
                    dd={}
                    for r in reports:
                        es=r["methods"]
                        x=es[f"{res}_trained_mahal"]["events"][policy]["matched_refined"]["difference"]
                        cs=[es[f"{res}_{n}_mahal"]["events"][policy]["matched_refined"]["difference"] for n in ns]
                        if x is not None and all(c is not None for c in cs):dd[r["day"]]=float(x[k]-np.mean([c[k] for c in cs]))
                    v=np.array(list(dd.values()))
                    ci=None
                    if len(v)>=2:
                        rng=np.random.default_rng(2026)
                        ci=np.quantile(v[rng.integers(len(v),size=(10000,len(v)))].mean(1),[.025,.975]).tolist()
                    contrasts.append({"resolution":res,"policy":policy,"control_family":family,"outcome":k,
                      "paired_days":len(v),"positive_days":int((v>0).sum()),"mean_paired_day_difference":float(v.mean()) if len(v) else None,
                      "descriptive_date_bootstrap_95_interval":ci,"day_differences":dd})
    return metrics,contrasts


def csv_write(p,rows):
    require(bool(rows),f"No rows for {p}")
    tmp=p.with_suffix(".tmp")
    with tmp.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,p)


def evaluate(a):
    f,inputs,models,digest=load_frozen(a)
    if (a.out/"holdout_summary.json").exists():
        raise FileExistsError("Frozen holdout already completed; do not rerun or tune.")
    # Record the test-access boundary before reading even one test bar.
    marker=a.out/"EVALUATION_STARTED.json"
    if marker.exists():
        require(a.resume and read(marker)["freeze_sha256"]==digest,"Evaluation already started. Only --resume with same freeze is allowed.")
    else:
        require(not a.resume,"No started evaluation to resume.")
        write(marker,{"freeze_sha256":digest,"test_dates":list(TEST),"test_access_authorized":True})
    cache=a.out/"holdout_daily";cache.mkdir(exist_ok=True)
    reports=[];rows=[];test_hashes={}
    for day in TEST:
        # Hash only now, after freeze and explicit evaluate command.
        hashes={str((folder/f"bars_{day}.npz").resolve()):v2.sha(folder/f"bars_{day}.npz")
                for folder,*_ in inputs.values()}
        p=cache/f"{day}.json"
        if p.exists():
            d=read(p);require(d["freeze_sha256"]==digest and d["test_inputs_sha256"]==hashes,"Resume input mismatch")
            r,z=d["report"],d["alerts"]
        else:
            start=time.perf_counter();r,z=eval_day(a,day,f,inputs,models)
            write(p,{"freeze_sha256":digest,"test_inputs_sha256":hashes,"report":r,"alerts":z})
            print("HOLDOUT DAY COMPLETE",day,f"{time.perf_counter()-start:.1f}s",flush=True)
        reports.append(r);rows.extend(z);test_hashes.update(hashes)
    metrics,contrasts=aggregate(reports)
    def endpoint(k):
        return next(c for c in contrasts if c["resolution"]=="250ms" and c["policy"]=="retrospective_equal_budget"
                    and c["control_family"]=="random_transformer" and c["outcome"]==k)
    summary={"protocol":PROTOCOL,"freeze_sha256":digest,"test_inputs_sha256":test_hashes,"test_scored":True,
      "test_dates":list(TEST),"primary":endpoint("activity_shift5"),"key_secondary":endpoint("post_to_late_activity"),
      "validation_semantics":"These are held-out test results, not validation. Prior validation selected checkpoints and hypotheses.",
      "holdout":reports,"mean_day_metrics":metrics,"paired_day_contrasts":contrasts,
      "total_eligible_n":sum(r["eligible_n"] for r in reports),
      "total_alerts":len(rows),"no_training_or_refit_on_test":True}
    csv_write(a.out/"holdout_metrics.csv",metrics)
    csv_write(a.out/"holdout_alerts.csv",rows)
    write(a.out/"holdout_summary.json",summary)
    print("COMPLETE",a.out,flush=True)


def self_test():
    ab.self_test()
    # Paired day contrast, empty matching, all comparison families.
    reports=[]
    for i in range(3):
        r={"day":str(i),"methods":{}}
        for res in ("1s","250ms"):
            for n in ["trained",*NEW,"native_block"]:
                v=2+i if n=="trained" else 1
                e={"n":10,"outcome":dict.fromkeys(OUT,3.),"matched_refined":{"matched_n":5,"difference":dict.fromkeys(OUT,float(v))}}
                r["methods"][f"{res}_{n}_mahal"]={"events":{k:e for k in POLICIES}}
        reports.append(r)
    m,c=aggregate(reports)
    assert len(m)==612 and len(c)==272 and all(x["mean_paired_day_difference"]==2 for x in c)
    assert all(x["positive_days"]==3 for x in c)
    print("PASS: frozen paired-date aggregation, uncertainty and all methods.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--freeze",action="store_true");g.add_argument("--evaluate",action="store_true");g.add_argument("--self-test",action="store_true")
    p.add_argument("--resume",action="store_true");p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--one-dir",type=Path,default=ROOT/"outputs/shockfm_training_v2/pilot03_1s_e30/dense_scores_best")
    p.add_argument("--quarter-dir",type=Path,default=ROOT/"outputs/shockfm_training_v2/pilot03_250ms_e30/dense_scores_best_1s_aligned")
    p.add_argument("--one-data",type=Path,default=ROOT/"data/processed/shockfm_dataset_v2/pilot03_1s")
    p.add_argument("--quarter-data",type=Path,default=ROOT/"data/processed/shockfm_dataset_v2/pilot03")
    p.add_argument("--native-summary",type=Path,default=ROOT/"outputs/shockfm_native_events_pilot03/native_event_summary.json")
    p.add_argument("--ablation",type=Path,default=ROOT/"outputs/shockfm_representation_ablation_pilot03")
    p.add_argument("--out",type=Path,default=ROOT/"outputs/shockfm_pilot03_holdout_v1")
    a=p.parse_args()
    if a.resume and not a.evaluate:p.error("--resume requires --evaluate")
    with threadpool_limits(limits=4):
        self_test()
        if a.freeze:freeze(a)
        elif a.evaluate:evaluate(a)


if __name__=="__main__":main()
