"""ShockFM Pilot03: native-resolution raw comparisons and event-level development study.

Requires the existing analyze_shockfm_transitions_v2.py and
fit_shockfm_tokenizer_v3.py in the same src directory. No model fitting,
test scoring, production-script changes, or source data writes.

Compares all V2 scores with raw continuous inputs over the same rolling
19-second context, with exact native phase alignment, plus two different
20-second event selection policies. Training-only calibration.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from threadpoolctl import threadpool_limits

import analyze_shockfm_transitions_v2 as v2
from fit_shockfm_tokenizer_v3 import GROUPS, SIGNED, regrid

ROOT = Path(__file__).resolve().parent.parent
SEC = 1_000_000
CHANNELS = tuple(f for fs in GROUPS.values() for f in fs)
OUTCOMES = v2.OUTCOMES
COOLDOWN = 20 * SEC
RIDGE = .05


def load_source(folder, meta, days, step):
    schema_path = folder / "shockfm_schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    resolution = "1s" if step == 1000 else "250ms"
    token_path = folder / f"tokens_{resolution}_v2/token_schema.json"
    spec = json.loads(token_path.read_text(encoding="utf-8"))
    if (schema["step_ms"], schema["seq_len"], schema["lookback_s"]) != (step, 20000//step, 20):
        raise ValueError(f"Unexpected native grid: {folder}")
    if (spec["resolution"] != resolution or spec["source_schema_sha256"] != v2.sha(schema_path)
        or spec["token_sha256"] != meta["token_sha256"] or spec["group_features"] != GROUPS
        or spec["groups"] != meta["groups"]):
        raise ValueError(f"Source and scorer/tokenizer provenance mismatch: {folder}")
    seen = [(d["day"], d["split"]) for d in schema["per_day"] if d["split"] != "test"]
    if seen != [(d[0], d[1]) for d in days]:
        raise ValueError("Native dataset development split does not match score metadata")
    return schema, {"schema_sha256": v2.sha(schema_path), "token_schema_sha256": v2.sha(token_path),
                    "token_sha256": spec["token_sha256"], "path": str(folder.resolve())}


def read_native(folder, schema, day, t, x):
    """Verify whole-second score coverage and same public comparison state."""
    path = folder / f"bars_{day}.npz"
    with np.load(path, allow_pickle=False) as f:
        bars, valid, close = f["bars"], f["valid"], f["close_us"]
    features = schema["sequence_features"]
    step = schema["step_ms"] * 1000
    q = SEC // step
    if (bars.shape != (len(close), len(features)) or len(valid) != len(close)
        or not len(close) or valid.dtype != np.bool_
        or np.any(np.diff(close) != step) or (int(close[0])-step) % SEC):
        raise ValueError(f"{day}: invalid native grid or bar shape")
    # Reconstruct dense scoring universe (the same warmup and whole-second
    # rule used in both saved scorers).
    nseq = 20*q
    first = int(np.ceil(schema["warmup_s"]/10)) * 10*q
    starts = np.arange(first, len(close)-nseq+1, q, dtype=np.int64)
    bad = np.r_[0, np.cumsum(~valid)]
    starts = starts[(bad[starts+nseq]-bad[starts]) == 0]
    c = starts+nseq-1
    np.testing.assert_array_equal(close[c], t, err_msg=f"{day} timestamp alignment")
    ix = {f:i for i,f in enumerate(features)}
    for col, name in ((0,"price_last"),(5,"spread"),(6,"l1_obi"),(7,"l1_bid_size"),(8,"l1_ask_size")):
        np.testing.assert_allclose(bars[c,ix[name]], x[:,col], rtol=1e-6, atol=1e-7,
                                  err_msg=f"{day}: {name}")
    for col, name in ((2,"event_count"),(3,"volume_sum"),(4,"trade_event_count")):
        vals = bars[c[:,None]+np.arange(1-q,1),ix[name]].sum(1)
        np.testing.assert_array_equal(vals, x[:,col], err_msg=f"{day}: {name}")
    p = bars[c,ix["price_last"]].astype(np.float32).astype(float)
    prev = bars[c-q,ix["price_last"]].astype(np.float32).astype(float)
    np.testing.assert_allclose(p-prev, x[:,1], rtol=0, atol=1e-7, err_msg=f"{day}: return")
    return bars, c


def native_context(bars, end, schema):
    """Exactly the 19s causal continuous pre-token inputs at the context end.

    Pad the unused target second with copies of the last available bar only
    to satisfy the original regrid() shape contract. No future rows are
    accessed; they are never part of the returned context. The tokenizer's
    price and relative-quote reset logic is reused unchanged.
    """
    q = 1000 // schema["step_ms"]
    n = 19*q
    features = schema["sequence_features"]
    ix = {f:i for i,f in enumerate(features)}
    if len(end) and (end.min() < n-1 or end.max() >= len(bars)):
        raise ValueError("Native context outside bars")
    a = bars[end[:,None]+np.arange(1-n,1)].copy()
    a[:,0,ix["ret_1"]] = a[:,0,ix["abs_ret_1"]] = 0
    px = a[:,:,ix["price_last"]]
    a[:,:,ix["ret_from_start"]] = px-px[:,:1]
    a = np.concatenate((a, np.repeat(a[:,-1:], q, axis=1)), axis=1)
    d = regrid(a.astype(np.float32), features, q==1)
    z = []
    for f in CHANNELS:
        u = d[f][:,:n]
        if f not in SIGNED:
            if np.any(u < 0): raise ValueError(f"Negative nonnegative raw feature: {f}")
            u = np.log1p(u)
        z.append(u)
    out = np.stack(z, axis=-1)
    if not np.isfinite(out).all(): raise ValueError("Nonfinite native context")
    return out


def native_deltas(bars, c, j, schema, batch):
    q = 1000 // schema["step_ms"]
    for lo in range(0,len(j),batch):
        ends = c[j[lo:lo+batch]]
        new = native_context(bars, ends, schema)
        old = native_context(bars, ends-q, schema)
        yield new-old


class NativeMoments:
    """Exact per-position/channel moments and 20x20 channel covariance blocks.

    Block-diagonal across context positions deliberately avoids pretending
    to fit an unconstrained 1520x1520 covariance. Diagonal and block metrics
    both use every continuous channel at every native phase and position.
    """
    def __init__(self):
        self.n=0; self.s=None; self.xx=None

    def add(self, d):
        p = np.ascontiguousarray(d.transpose(1,0,2))
        s = p.sum(1); xx = p.transpose(0,2,1) @ p
        if self.s is None: self.s=s; self.xx=xx
        else: self.s+=s; self.xx+=xx
        self.n+=len(d)

    def fit(self):
        if self.n < 2: raise ValueError("Insufficient raw baseline training rows")
        mu=self.s/self.n
        cov=self.xx/self.n-mu[:,:,None]*mu[:,None,:]
        sd=np.sqrt(np.maximum(np.diagonal(cov,axis1=1,axis2=2),0))
        sd[sd<1e-10]=1.
        corr=cov/sd[:,:,None]/sd[:,None,:]
        eig,u=np.linalg.eigh((corr+corr.transpose(0,2,1))/2)
        w=(u/np.sqrt(np.maximum(eig,0)[:,None,:]+RIDGE))@u.transpose(0,2,1)
        return mu,sd,w


def native_scores(d, fit):
    mu,sd,w=fit
    z=(d-mu)/sd
    a=np.sqrt(np.mean(z*z,axis=(1,2)))
    p=np.ascontiguousarray(z.transpose(1,0,2))@w
    b=np.sqrt(np.mean(p*p,axis=(0,2)))
    return a,b


def chronological(t, score, threshold):
    """Earliest strict exceedance, then a fixed 20s cooldown."""
    eligible=np.flatnonzero(score>threshold)
    times=t[eligible]
    keep=[]; i=0
    while i<len(eligible):
        keep.append(eligible[i])
        i=int(np.searchsorted(times,times[i]+COOLDOWN,side="left"))
    return np.asarray(keep,dtype=int)


def ranked_events(t, score, budget):
    """Retrospective score ranking; suppress all events within 20s of a pick."""
    if budget<=0: return np.empty(0,int)
    order=np.argsort(-score,kind="stable")
    blocked=np.zeros(len(t),bool); keep=[]
    for i in order:
        if blocked[i]: continue
        keep.append(int(i))
        if len(keep)>=budget: break
        lo=np.searchsorted(t,t[i]-COOLDOWN,side="right")
        hi=np.searchsorted(t,t[i]+COOLDOWN,side="left")
        blocked[lo:hi]=True
    return np.asarray(keep,dtype=int)


def calibrate_event_threshold(days, target):
    """Choose closest attainable train-only event count. Monotone for
    earliest-first fixed separation (maximal-cardinality packing)."""
    values=np.unique(np.concatenate([z for _,z in days]))
    candidates=np.r_[np.nextafter(values[0],-np.inf),values]
    def count(k):
        return sum(len(chronological(t,z,candidates[k])) for t,z in days)
    lo=0; hi=len(candidates)-1
    while lo<hi:
        m=(lo+hi)//2
        if count(m)>target: lo=m+1
        else: hi=m
    opts=[lo]+([lo-1] if lo else [])
    k=min(opts,key=lambda i:(abs(count(i)-target),-i))
    return float(candidates[k]),count(k)


def matched_events(y, t, ix, strata):
    """No comparison control within a 20s radius of a selected event.
    Control windows may still overlap each other; report descriptive means."""
    include=np.ones(len(t),bool); sel=np.zeros(len(t),bool);sel[ix]=True
    for i in ix:
        lo=np.searchsorted(t,t[i]-COOLDOWN,side="right")
        hi=np.searchsorted(t,t[i]+COOLDOWN,side="left")
        include[lo:hi]=False
    include|=sel
    local_ix=np.flatnonzero(sel[include])
    return v2.matched(y[include],local_ix,strata[include])


def check_spacing(t,ix):
    if len(ix)>1 and np.min(np.diff(np.sort(t[ix])))<COOLDOWN:
        raise AssertionError("Overlapping 20-second forward outcome windows")


def self_test():
    t=np.arange(100,dtype=np.int64)*SEC
    z=np.zeros(100); z[[0,1,19,20,40,41,60,80]]=1
    assert chronological(t,z,.5).tolist()==[0,20,40,60,80]
    ix=ranked_events(t,z,4); assert len(ix)==4;check_spacing(t,ix)
    th,n=calibrate_event_threshold([(t,z)],5);assert n==5 and len(chronological(t,z,th))==5
    rng=np.random.default_rng(7)
    d=rng.normal(size=(60,5,len(CHANNELS)))
    mom=NativeMoments();mom.add(d[:20]);mom.add(d[20:]); fit=mom.fit()
    a,b=native_scores(d,fit); assert np.isfinite(a).all() and np.isfinite(b).all()
    np.testing.assert_allclose(fit[0],d.mean(0),atol=1e-12)
    # Compare block whitening against the equivalent per-position inverse.
    p=0; q=(d[:,p]-fit[0][p])/fit[1][p]
    c=q.T@q/len(q); inv=np.linalg.inv(c+RIDGE*np.eye(len(CHANNELS)))
    np.testing.assert_allclose(np.sum((q@fit[2][p])**2,1),np.einsum("ni,ij,nj->n",q,inv,q),atol=1e-10)
    y=np.ones((100,len(OUTCOMES))); y[10]=4; y[11]=100
    m=matched_events(y,t,np.array([10]),np.zeros(100,int))
    assert m["matched_n"]==1 and m["control"][OUTCOMES[0]]==1
    print("PASS: cooldown, ranked spacing, train threshold, native block metric, event controls.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--one-dir",type=Path,default=ROOT/"outputs/shockfm_training_v2/pilot03_1s_e30/dense_scores_best")
    p.add_argument("--quarter-dir",type=Path,default=ROOT/"outputs/shockfm_training_v2/pilot03_250ms_e30/dense_scores_best_1s_aligned")
    p.add_argument("--one-data",type=Path,default=ROOT/"data/processed/shockfm_dataset_v2/pilot03_1s")
    p.add_argument("--quarter-data",type=Path,default=ROOT/"data/processed/shockfm_dataset_v2/pilot03")
    p.add_argument("--out",type=Path,default=ROOT/"outputs/shockfm_native_events_pilot03")
    p.add_argument("--archive",type=Path)
    p.add_argument("--heads",action="store_true")
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--one-checkpoint",type=Path)
    p.add_argument("--quarter-checkpoint",type=Path)
    p.add_argument("--batch-size",type=int,default=512)
    p.add_argument("--events-per-hour",type=float,default=12.5)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args(); self_test()
    if a.self_test:return
    if a.out.exists(): raise FileExistsError(a.out)
    if a.batch_size<=0 or not 0<a.events_per_hour<=180:
        raise ValueError("Invalid batch or event rate")
    s,r,train,val=v2.read_meta(a.one_dir,a.quarter_dir)
    inputs={};provenance={}
    for name,folder,meta,step in [("1s",a.one_data,s,1000),("250ms",a.quarter_data,r,250)]:
        schema,source=load_source(folder,meta,train+val,step)
        inputs[name]=(folder,schema);provenance[name]=source
    events,archive=v2.archive_data(a.archive,{x[0] for x in train+val})
    heads=None
    if a.heads:
        import torch
        if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable; use --device cpu")
        device=torch.device(a.device)
        heads=[v2.load_heads(s,a.one_dir,torch,device,a.one_checkpoint),
               v2.load_heads(r,a.quarter_dir,torch,device,a.quarter_checkpoint)]
    moments={}; rawfits={name:NativeMoments() for name in inputs}
    tails=[]; activity=[]; pastact=[]; pre=[]
    def read(spec):
        day,_,n=spec;t,x,h,sur,mark=v2.read_day(a.one_dir,a.quarter_dir,day,n);j=v2.indices(t)
        if not len(j):raise ValueError(f"No eligible rows: {day}")
        d,tail,y,past=v2.parts(t,x,h,j)
        return t,x,h,sur,mark,j,d,tail,y,past
    for spec in train:
        day=spec[0];t,x,h,sur,mark,j,d,tail,y,past=read(spec)
        for k,z in d.items():
            m=v2.moments(z);moments[k]=m if k not in moments else tuple(b+c for b,c in zip(moments[k],m))
        tails.append(tail);activity.append(x[j,2]);pastact.append(past);pre.append(y[:,v2.PRECHANGE_SLICE].copy())
        for name,(folder,schema) in inputs.items():
            bars,c=read_native(folder,schema,day,t,x)
            for delta in native_deltas(bars,c,j,schema,a.batch_size):rawfits[name].add(delta)
        print("FIT",day,len(j),flush=True)
    fits={k:v2.metric(m) for k,m in moments.items()}
    native_fits={k:m.fit() for k,m in rawfits.items()}
    rawtrain=np.sort(np.concatenate(tails),axis=0)
    cuts=np.quantile(np.concatenate(activity),[.25,.5,.75]); pcuts=np.quantile(np.concatenate(pastact),[1/3,2/3])
    pre_scale,pre_cuts=v2.fit_prechange(np.concatenate(pre))
    def score_day(spec):
        day=spec[0];t,x,h,sur,mark,j,d,tail,y,past=read(spec)
        z=v2.shift_scores(d,fits)
        z.update(shockfm_1s=sur[0][j],shockfm_250ms=sur[1][j],markov_1s=mark[0][j],markov_250ms=mark[1][j],
                 raw_tail=v2.tail_score(tail,rawtrain),event_count=x[j,2],absolute_return=abs(x[j,1]))
        if heads:
            for name,k in [("1s",0),("250ms",1)]:
                z["entropy_"+name],z["predictive_js_"+name]=v2.head_metrics_torch(h[k],j,heads[k],torch,device)
        for name,(folder,schema) in inputs.items():
            bars,c=read_native(folder,schema,day,t,x); aa=[];bb=[]
            for delta in native_deltas(bars,c,j,schema,a.batch_size):
                l2,m=native_scores(delta,native_fits[name]); aa.append(l2);bb.append(m)
            z["raw_native_"+name+"_l2"]=np.concatenate(aa)
            z["raw_native_"+name+"_block_mahal"]=np.concatenate(bb)
        if any(len(v)!=len(j) or not np.isfinite(v).all() for v in z.values()):raise ValueError("Invalid score array")
        tt=t[j]
        strata=((tt//(3600*SEC)%24)*36+np.searchsorted(cuts,x[j,2],side="right")*9+
                 np.searchsorted(pcuts,past,side="right")*3+np.where(abs(x[j,1])==0,0,np.where(abs(x[j,1])<=.25,1,2)))
        refined=strata*3+np.searchsorted(pre_cuts,v2.prechange_strength(y[:,v2.PRECHANGE_SLICE],pre_scale),side="right")
        return tt,x[j],y,refined,z
    train_days=defaultdict(list); total=0
    for spec in train:
        tt,x,y,strata,z=score_day(spec); total+=len(tt)
        for name,score in z.items():train_days[name].append((tt,score))
        print("CALIBRATE",spec[0],flush=True)
    target=round(total/3600*a.events_per_hour)
    thresholds={};train_counts={};train99={}
    for name,days in train_days.items():
        thresholds[name],train_counts[name]=calibrate_event_threshold(days,target)
        train99[name]=float(np.quantile(np.concatenate([v for _,v in days]),.99))
        print("THRESHOLD",name,thresholds[name],train_counts[name],"/",target,flush=True)
    del train_days
    reports=[];rows=[]
    for spec in val:
        day=spec[0];tt,x,y,strata,z=score_day(spec)
        budget=round(len(tt)/3600*a.events_per_hour)
        def means(ix):return dict(zip(OUTCOMES,y[ix].mean(0).tolist())) if len(ix) else None
        report={"day":day,"eligible_n":len(tt),"retrospective_budget":budget,
                "all":means(np.arange(len(tt))),"methods":{}}
        for name,score in z.items():
            top=np.argsort(-score,kind="stable")[:max(1,len(tt)//100)]
            method={"top1_n":len(top),"top1":means(top),"top1_matched_refined":v2.matched(y,top,strata),"events":{}}
            policies={"train_calibrated":chronological(tt,score,thresholds[name]),
                      "retrospective_equal_budget":ranked_events(tt,score,budget)}
            for policy,ix in policies.items():
                check_spacing(tt,ix)
                res={"n":len(ix),"events_per_eligible_hour":len(ix)*3600/len(tt),"outcome":means(ix),
                     "matched_refined":matched_events(y,tt,ix,strata)}
                if archive:res["archive_overlap"]=v2.overlap(events.get(day,[]),tt,ix)
                method["events"][policy]=res
                for i in ix:
                    rows.append({"day":day,"method":name,"policy":policy,"close_ts_raw":str(np.datetime64(int(tt[i]),"us")),
                        "score":float(score[i]),"current_return":float(x[i,1]),"messages":float(x[i,2]),
                        **dict(zip(OUTCOMES,y[i].tolist()))})
            report["methods"][name]=method
        reports.append(report);print("VALIDATE",day,len(tt),"methods",len(z),"budget",budget,flush=True)
    result={"version":"native-events-v1","scope":"Development only; validation used for checkpoint selection; no retraining or reserved test data; descriptive correlated outcomes.",
            "raw_baselines":"20 continuous pre-tokenization channels; signed unchanged, nonnegative log1p; exact native rolling 19s context delta, position/channel standardized using training only. L2 RMS and 20x20 channel covariance block per context position with .05 correlation ridge. Block diagonal across positions, not full covariance.",
            "channels":list(CHANNELS),"signed_channels":sorted(SIGNED),"dimensions":{"1s":19*len(CHANNELS),"250ms":76*len(CHANNELS)},
            "scope_inputs":"Matching shared raw 1s state and timestamps validated, native token-schema provenance verified; raw baselines derived independently of token IDs.",
            "cooldown_seconds":20,"events_per_hour_target":a.events_per_hour,
            "event_policy":"train_calibrated: earliest strict exceedance of train-only rate-matched threshold, then 20s cooldown; retrospective eligible universe. retrospective_equal_budget: full-day score ranking and 20s exclusion, not a deployable policy; shortfall possible.",
            "control_policy":"V2 refined strata; event controls exclude nonselected seconds strictly within +/-20s of all selected events in that method/policy. Selected forward 20s windows do not overlap; controls and rolling histories may overlap; no iid inference.",
            "outcome_columns":list(OUTCOMES),"train_eligible_n":total,"train_target_events":target,"training_event_counts":train_counts,
            "training_thresholds":thresholds,"train99":train99,"activity_cuts":cuts.tolist(),"past_activity_cuts":pcuts.tolist(),
            "prechange_scale":pre_scale.tolist(),"prechange_cuts":pre_cuts.tolist(),
            "train_dates":[d[0] for d in train],"validation_dates":[d[0] for d in val],
            "archive":archive,"heads_enabled":bool(heads),"source_datasets":provenance,
            "source_hashes":{"one":v2.sha(a.one_dir/"score_summary.json"),"quarter":v2.sha(a.quarter_dir/"score_summary.json"),
                             "transition_v2":v2.sha(Path(v2.__file__)),"script":v2.sha(Path(__file__))},
            "validation":reports}
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"native_event_summary.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    if not rows:raise ValueError("No events")
    with (a.out/"native_event_alerts.csv").open("x",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print("COMPLETE",a.out,flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=2):main()
