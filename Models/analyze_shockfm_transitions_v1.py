"""Paired development-only latent-transition experiment. No retraining or test.
All methods at the close of the observed second t; stored hidden at row j
ends at t-1, row j+1 ends at t. Adjacent differences are therefore known at t.
Optional archived detector comparison (raw naive-clock, not ground truth);
optional output-head entropy and Jensen-Shannon divergence from frozen weights.
"""
from __future__ import annotations
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
os.environ.setdefault("OMP_NUM_THREADS","2")
import argparse, csv, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent.parent
SEC=1_000_000
NAMES=("messages","volume","abs_return","spread","depth","obi")
OUTCOMES=("future_excursion20","activity_shift5","spread_shift5","depth_shift5","obi_shift5")
STATE=("price_last","ret_1","event_count","volume_sum","trade_event_count","spread","l1_obi","l1_bid_size","l1_ask_size")

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def read_meta(a,b):
    p=a/"score_summary.json";q=b/"score_summary.json"
    s=json.loads(p.read_text());r=json.loads(q.read_text())
    if s["version"]!="pilot-dense-causal-v3" or r["version"]!="pilot-250ms-phase-aligned-v4":
        raise ValueError("Unsupported scoring version")
    if s["test_scored"] or r["test_scored"] or r["reference_score_summary_sha256"]!=sha(p):
        raise ValueError("Test scored or source hash mismatch")
    if tuple(s["state_columns"])!=STATE or s["state_columns"]!=r["state_columns"] or s["groups"]!=r["groups"]:
        raise ValueError("Unexpected state/group schema")
    pairs=lambda z:[(d["day"],d["split"],d["dense_windows"]) for d in z["per_day"]]
    days=pairs(s)
    if days!=pairs(r) or any(d[1] not in ("train","val") for d in days) or len(set(d[0] for d in days))!=len(days):
        raise ValueError("Different or forbidden source days")
    tr=[d for d in days if d[1]=="train"];va=[d for d in days if d[1]=="val"]
    if not tr or not va or max(d[0] for d in tr)>=min(d[0] for d in va):
        raise ValueError("Nonchronological development split")
    return s,r,tr,va

def read_day(a,b,day,n):
    with np.load(a/f"scores_{day}.npz",allow_pickle=False) as f,np.load(b/f"scores_{day}.npz",allow_pickle=False) as g:
        t=f["close_us"];x=f["state"].astype(float)
        np.testing.assert_array_equal(t,g["close_us"])
        np.testing.assert_array_equal(x,g["state"])
        h=[f["pre_event_hidden"],g["pre_event_hidden"]]
        sur=[f["surprisal"].sum(1),g["surprisal"].sum(1)]
        mark=[f["markov_nll"].sum(1),g["markov_nll"].sum(1)]
    if len(t)!=n or x.shape!=(n,9) or any(z.shape!=(n,128) for z in h):
        raise ValueError(f"{day}: shape mismatch")
    if np.any(t%SEC) or np.any(np.diff(t)<=0) or any(not np.isfinite(z).all() for z in [x,*h,*sur,*mark]):
        raise ValueError(f"{day}: timestamp or finite-value failure")
    if np.any(t.astype("datetime64[us]").astype("datetime64[D]")!=np.datetime64(day)):
        raise ValueError(f"{day}: unexpected raw date")
    if np.any(x[:,[2,3,4,5,7,8]]<0): raise ValueError("Negative raw state")
    return t,x,h,sur,mark

def indices(t):
    # All methods and outcomes share one uninterrupted interval. Eligibility
    # depends on recorded coverage, not outcomes; rankings remain retrospective.
    j=np.arange(19,len(t)-20)
    return j[t[j+20]-t[j-19]==39*SEC]

def raw_state(x):
    return np.column_stack((x[:,1],abs(x[:,1]),np.log1p(x[:,2]),
        np.log1p(x[:,3]),np.log1p(x[:,4]),x[:,5],x[:,6],np.log1p(x[:,7]),np.log1p(x[:,8])))

def parts(t,x,h,j):
    raw=raw_state(x)
    # A raw 19-bin history change on the same rolling context as the latents.
    # Earliest return in each window is zeroed (both windows).
    old=raw[j[:,None]+np.arange(-19,0)].copy()
    new=raw[j[:,None]+np.arange(-18,1)].copy()
    old[:,0,:2]=0; new[:,0,:2]=0
    d={"raw_history_shift":(new-old).reshape(len(j),-1),
       "latent_1s_shift":h[0][j+1].astype(float)-h[0][j],
       "latent_250ms_shift":h[1][j+1].astype(float)-h[1][j]}
    tail=np.column_stack((x[j,2],x[j,3],abs(x[j,1]),x[j,5],
        abs((x[j,7]+x[j,8])-(x[j-1,7]+x[j-1,8])),abs(x[j,6]-x[j-1,6])))
    past=x[j[:,None]+np.arange(-5,0)]
    post=x[j[:,None]+np.arange(1,6)]
    future=x[j[:,None]+np.arange(1,21),0]
    y=np.column_stack((abs(future-x[j,0,None]).max(1),
        abs(np.log1p(post[:,:,2].mean(1))-np.log1p(past[:,:,2].mean(1))),
        abs(post[:,:,5].mean(1)-past[:,:,5].mean(1)),
        abs(np.log1p((post[:,:,7]+post[:,:,8]).mean(1))-np.log1p((past[:,:,7]+past[:,:,8]).mean(1))),
        abs(post[:,:,6].mean(1)-past[:,:,6].mean(1))))
    return d,tail,y,past[:,:,2].mean(1)

def moments(d):
    return len(d),d.sum(0),d.T@d

def metric(m):
    n,s,xx=m; mu=s/n; cov=xx/n-np.outer(mu,mu)
    sd=np.sqrt(np.maximum(cov.diagonal(),0)); sd[sd<1e-10]=1
    corr=cov/sd[:,None]/sd[None,:]
    eig,u=np.linalg.eigh((corr+corr.T)/2)
    # Fixed .05 ridge on training correlation prevents amplification of near-null directions.
    invsqrt=(u/np.sqrt(np.maximum(eig,0)+.05))@u.T
    return mu,sd,invsqrt

def shift_scores(d,models):
    scores={}
    for key,z in d.items():
        mu,sd,w=models[key]
        q=(z-mu)/sd
        scores[key+"_l2"]=np.sqrt(np.mean(q*q,axis=1))
        v=q@w
        scores[key+"_mahal"]=np.sqrt(np.mean(v*v,axis=1))
    return scores

def tail_score(x,train):
    return sum(-np.log((len(train)-np.searchsorted(train[:,i],x[:,i],side="left")+1)/(len(train)+1))
               for i in range(train.shape[1]))

def head_metrics_torch(h,j,weights,torch,device,batch=1024):
    # Adjacent contexts: distributions predict the next native step (1s or first 250ms).
    # Compare same phase, not whole-second joint distributions.
    ent=[]; js=[]
    with torch.inference_mode():
        for i in range(0,len(j),batch):
            k=j[i:i+batch]
            p=torch.from_numpy(h[k]).to(device=device,dtype=torch.float32)
            q=torch.from_numpy(h[k+1]).to(device=device,dtype=torch.float32)
            e=torch.zeros(len(k),device=device); z=torch.zeros_like(e)
            for w in weights:
                lp=torch.log_softmax(p@w.T,dim=1); lq=torch.log_softmax(q@w.T,dim=1)
                lm=torch.logaddexp(lp,lq)-np.log(2.)
                e-= (lq.exp()*lq).sum(1)
                z+=.5*((lp.exp()*(lp-lm)).sum(1)+(lq.exp()*(lq-lm)).sum(1))
            ent.append(e.cpu().numpy());js.append(z.clamp_min(0).cpu().numpy())
    return np.concatenate(ent),np.concatenate(js)

def load_heads(meta,folder,torch,device,checkpoint=None):
    cp=checkpoint or folder.parent/"shockfm_best.pt"
    if sha(cp)!=meta["checkpoint_sha256"]: raise ValueError(f"Checkpoint hash mismatch: {cp}")
    ck=torch.load(cp,map_location="cpu",weights_only=True)
    if ck["epoch"]!=meta["epoch"] or ck["token_sha256"]!=meta["token_sha256"]:
        raise ValueError("Checkpoint metadata mismatch")
    sd=ck["model_state_dict"];ws=[]
    for g in meta["groups"]:
        name=f"heads.{g}.weight"
        if f"heads.{g}.bias" in sd: raise ValueError("Unexpected biased head")
        w=sd[name]
        if tuple(w.shape)!=(ck["config"]["group_vocab_sizes"][g],128):
            raise ValueError("Head shape mismatch")
        ws.append(w.to(device=device,dtype=torch.float32))
    return ws

def archive_data(path,days):
    if path is None: return {},None
    before=path.stat()
    if path.suffix.lower()==".csv":
        with path.open(newline="",encoding="utf-8-sig") as f:
            rows=[r for r in csv.DictReader(f) if r["date_ymd"] in days]
    else:
        import polars as pl
        lf=pl.scan_parquet(path)
        schema=lf.collect_schema()
        if schema["ts"]!=pl.Datetime("us") or schema["shock_anchor_ts"]!=pl.Datetime("us"):
            raise ValueError("Unexpected archive timestamp types")
        rows=(lf.filter(pl.col("date_ymd").is_in(sorted(days))).select(
            "date_ymd","direction","model_name","event_price","shock_anchor_price",pl.col("ts").cast(pl.Int64).alias("ts_us"),
            pl.col("shock_anchor_ts").cast(pl.Int64).alias("shock_anchor_ts_us")).collect().to_dicts())
    events=defaultdict(list)
    date_mismatches=Counter()
    for r in rows:
        if r["ts_us"] is None or r["ts_us"]=="": raise ValueError("Missing archive timestamp")
        t=int(r["ts_us"])
        actual_date = str(np.datetime64(t, "us").astype("datetime64[D]"))
        partition_date = str(r["date_ymd"])

        if actual_date != partition_date:
            date_mismatches[(partition_date, actual_date)] += 1
            continue
        
        anchor=int(r["shock_anchor_ts_us"]) if r.get("shock_anchor_ts_us") not in (None,"") else None
        if anchor is not None and anchor>t: raise ValueError("Archive anchor after event")
        events[r["date_ymd"]].append((t,str(r["direction"]),str(r["model_name"]),anchor,r.get("event_price"),r.get("shock_anchor_price")))
    digest=sha(path)
    after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError("Archive changed during read")
    mismatch_count = sum(date_mismatches.values())
    accepted_count = sum(len(v) for v in events.values())

    print(
        f"ARCHIVE: {len(rows):,} source rows | "
        f"{accepted_count:,} accepted | "
        f"{mismatch_count:,} quarantined date mismatches",
        flush=True
    )

    for (partition_date, actual_date), count in sorted(date_mismatches.items()):
        print(
            f"  Date mismatch: {partition_date} -> "
            f"{actual_date}: {count:,} rows",
            flush=True
        )

    if rows and accepted_count == 0:
        raise ValueError(
            "All archived rows failed date alignment. "
            "Investigate timestamp conventions before proceeding."
        )

    return events, {
        "path": str(path.resolve()),
        "sha256": digest,
        "rows": accepted_count,
        "source_rows": len(rows),
        "quarantined_date_mismatch_rows": mismatch_count,
        "date_mismatch_breakdown": [
            {
                "partition_date": partition_date,
                "actual_timestamp_date": actual_date,
                "rows": count
            }
            for (partition_date, actual_date), count
            in sorted(date_mismatches.items())
        ],
        "scope": (
            "Archived timestamp comparator; date mismatches quarantined; "
            "not raw-trade re-audited, not gold-standard labels"
        )
    }  

def overlap(events,t,selected):
    # Distinct event seconds, exact membership on eligible scoring grid.
    closes=np.unique([(z[0]//SEC+1)*SEC for z in events]).astype(np.int64)
    avail=np.intersect1d(closes,t)
    s=np.sort(t[selected])
    result={"archived_rows":len(events),"distinct_event_direction":len({(z[0],z[1]) for z in events}),
            "distinct_event_seconds":len(closes),"eligible_event_seconds":len(avail)}
    available=set(avail.tolist())
    ev=sorted({(z[0],z[1]) for z in events if (z[0]//SEC+1)*SEC in available})
    result["preceding5s_denominator"]=len(ev)
    result["model_direction_counts"]=[{"model":m,"direction":d,"rows":n} for (m,d),n in sorted(Counter((z[2],z[1]) for z in events).items())]
    if not len(s) or not len(avail):
        for k in ("exact","within2s","within5s","alert_seconds_exact","alert_seconds_within2s","alert_seconds_within5s","preceding5s"):
            result[k]=0
        return result
    def near(a,b):
        i=np.searchsorted(b,a)
        return np.minimum(abs(a-b[np.maximum(i-1,0)]),abs(a-b[np.minimum(i,len(b)-1)]))
    z=near(avail,s);w=near(s,avail)
    result.update(exact=int((z==0).sum()),within2s=int((z<=2*SEC).sum()),within5s=int((z<=5*SEC).sum()),
        alert_seconds_exact=int((w==0).sum()),alert_seconds_within2s=int((w<=2*SEC).sum()),alert_seconds_within5s=int((w<=5*SEC).sum()))
    # Strictly prior to the exact event (not the bucket close), at most five seconds.
    # Denominator includes distinct timestamp/direction pairs at eligible closes.
    et=np.array([z[0] for z in ev],dtype=np.int64)
    i=np.searchsorted(s,et,side="left")-1
    result["preceding5s"]=int(np.sum((i>=0)&(et-s[np.maximum(i,0)]<=5*SEC)))
    result["preceding5s_denominator"]=len(et)
    return result

def matched(y,ix,stratum):
    # Nonselected controls within same date, raw-clock hour, activity and return strata.
    is_sel=np.zeros(len(y),bool);is_sel[ix]=True
    observed=[];expected=[]
    for k in np.unique(stratum[ix]):
        a=ix[stratum[ix]==k];b=np.flatnonzero((stratum==k)&~is_sel)
        if len(b)<20:continue
        observed.append(y[a]);expected.append(np.repeat(y[b].mean(0)[None,:],len(a),axis=0))
    if not observed:return {"matched_n":0,"observed":None,"control":None,"difference":None}
    z=np.concatenate(observed);q=np.concatenate(expected)
    return {"matched_n":len(z),"observed":dict(zip(OUTCOMES,z.mean(0).tolist())),
        "control":dict(zip(OUTCOMES,q.mean(0).tolist())),"difference":dict(zip(OUTCOMES,(z-q).mean(0).tolist()))}

def episode_starts(t,ix):
    ix=np.sort(ix)
    return ix[np.r_[True,np.diff(t[ix])>5*SEC]] if len(ix) else ix

def self_test():
    t=np.arange(100,dtype=np.int64)*SEC
    j=indices(t);assert j[0]==19 and j[-1]==79
    t[50:]+=SEC;assert not np.any((indices(t)>=30)&(indices(t)<=68))
    ev=[(int(25*SEC-1),"up","a",None),(int(25*SEC-1),"up","b",None)]
    q=overlap(ev,np.arange(20,30)*SEC,np.array([4,5]))
    assert q["archived_rows"]==2 and q["eligible_event_seconds"]==1 and q["exact"]==1 and q["preceding5s"]==1
    assert episode_starts(np.arange(20)*SEC,np.array([0,1,6,12])).tolist()==[0,12]
    x=np.arange(100,dtype=float).reshape(50,2)
    assert np.isfinite(shift_scores({"a":x},{"a":metric(moments(x))})["a_mahal"]).all()
    print("PASS: adjacency, exact archive bucket and strict lead, episode starts and regularized metric.",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--one-dir",type=Path,default=ROOT/"outputs/shockfm_training_v2/pilot03_1s_e30/dense_scores_best")
    p.add_argument("--quarter-dir",type=Path,default=ROOT/"outputs/shockfm_training_v2/pilot03_250ms_e30/dense_scores_best_1s_aligned")
    p.add_argument("--out",type=Path,default=ROOT/"outputs/shockfm_transitions_pilot03")
    p.add_argument("--archive",type=Path,help="Optional V9 parquet or existing comparator CSV")
    p.add_argument("--heads",action="store_true",help="Also reconstruct native-step output distributions")
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--one-checkpoint",type=Path);p.add_argument("--quarter-checkpoint",type=Path)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    if a.out.exists():raise FileExistsError(a.out)
    s,r,train,val=read_meta(a.one_dir,a.quarter_dir)
    events,archive=archive_data(a.archive,{d[0] for d in train+val})
    heads=None
    if a.heads:
        import torch
        if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable; use --device cpu")
        device=torch.device(a.device)
        heads=[load_heads(s,a.one_dir,torch,device,a.one_checkpoint),load_heads(r,a.quarter_dir,torch,device,a.quarter_checkpoint)]
    totals={};tails=[];activity=[];pastact=[]
    def read(spec):
        day,_,n=spec;t,x,h,sur,mark=read_day(a.one_dir,a.quarter_dir,day,n);j=indices(t)
        if not len(j):raise ValueError(f"No eligible rows: {day}")
        d,tail,y,past=parts(t,x,h,j)
        return t,x,h,sur,mark,j,d,tail,y,past
    for spec in train:
        t,x,h,sur,mark,j,d,tail,y,past=read(spec)
        for k,z in d.items():
            m=moments(z);totals[k]=m if k not in totals else tuple(b+c for b,c in zip(totals[k],m))
        tails.append(tail);activity.append(x[j,2]);pastact.append(past)
        print("FIT",spec[0],len(j),flush=True)
    models={k:metric(m) for k,m in totals.items()}
    rawtrain=np.sort(np.concatenate(tails),axis=0)
    cuts=np.quantile(np.concatenate(activity),[.25,.5,.75])
    pcuts=np.quantile(np.concatenate(pastact),[1/3,2/3])
    def scores(h,sur,mark,j,d,tail,x):
        z=shift_scores(d,models)
        z.update(shockfm_1s=sur[0][j],shockfm_250ms=sur[1][j],markov_1s=mark[0][j],markov_250ms=mark[1][j],
                 raw_tail=tail_score(tail,rawtrain),event_count=x[j,2],absolute_return=abs(x[j,1]))
        if heads:
            for name,k in [("1s",0),("250ms",1)]:
                ent,js=head_metrics_torch(h[k],j,heads[k],torch,device)
                z["entropy_"+name]=ent;z["predictive_js_"+name]=js
        if any(not np.isfinite(v).all() for v in z.values()):raise ValueError("Nonfinite score")
        return z
    train_scores=defaultdict(list)
    for spec in train:
        t,x,h,sur,mark,j,d,tail,y,past=read(spec)
        for k,z in scores(h,sur,mark,j,d,tail,x).items():train_scores[k].append(z)
        print("CALIBRATE",spec[0],flush=True)
    threshold={k:float(np.quantile(np.concatenate(v),.99)) for k,v in train_scores.items()}
    reports=[];peaks=[];cov=[]
    for spec in val:
        day=spec[0];t,x,h,sur,mark,j,d,tail,y,past=read(spec);tt=t[j]
        z=scores(h,sur,mark,j,d,tail,x)
        # Current absolute return bins: zero, one tick, > one tick.
        strata=((tt//(3600*SEC)%24)*36+np.searchsorted(cuts,x[j,2],side="right")*9+
                 np.searchsorted(pcuts,past,side="right")*3+np.where(abs(x[j,1])==0,0,np.where(abs(x[j,1])<=.25,1,2)))
        k=max(1,len(j)//100);top={name:np.argsort(-v,kind="stable")[:k] for name,v in z.items()}
        summary=lambda ix:dict(zip(OUTCOMES,y[ix].mean(0).tolist())) if len(ix) else None
        report={"day":day,"eligible_n":len(j),"all":summary(np.arange(len(j))),"methods":{}}
        for name,v in z.items():
            ix=top[name];ex=np.flatnonzero(v>threshold[name]);starts=episode_starts(tt,ex)
            report["methods"][name]={"top_n":len(ix),"top":summary(ix),"matched_top":matched(y,ix,strata),
                "fixed_train99_count":len(ex),"episode_count_gap5s":len(starts),"episode_start_outcomes":summary(starts),
                "overlap_with_raw_tail":len(np.intersect1d(ix,top["raw_tail"])),
                "current_mean_abs_return":float(abs(x[j[ix],1]).mean()),"current_mean_messages":float(x[j[ix],2].mean())}
            if archive:
                report["methods"][name]["archive_top_overlap"]=overlap(events.get(day,[]),tt,ix)
                report["methods"][name]["archive_episode_start_overlap"]=overlap(events.get(day,[]),tt,starts)
            for rank,i in enumerate(ix[:30],1):
                peaks.append({"day":day,"method":name,"rank":rank,"close_ts_raw":str(np.datetime64(int(tt[i]),"us")),
                    "score":float(v[i]),"current_return":float(x[j[i],1]),"messages":float(x[j[i],2]),**dict(zip(OUTCOMES,y[i].tolist()))})
        reports.append(report)
        print("VALIDATE",day,len(j),"methods",len(z),flush=True)
    if archive:
        for day,split,n in train+val:
            t,*_=read_day(a.one_dir,a.quarter_dir,day,n);tt=t[indices(t)]
            cov.append({"day":day,"split":split,**overlap(events.get(day,[]),tt,np.array([],int))})
    result={"scope":"Development only; validation used for checkpoint selection; correlated observations; no test, no refit. Retrospective common coverage.",
        "time_origin":"close t: hidden row j+1 minus row j; rolling context adds current second and drops oldest second; no future data in score",
        "heads_enabled":bool(heads),"head_metrics":"sum marginal entropy and symmetric JS in nats; next native step at same phase, not joint path distribution",
        "raw_control":"19-bin raw history difference; 9 observed covariates, earliest returns zeroed; not all tokenizer channels or native 250ms history",
        "metric":"training-only centered standardized differences; root mean square L2 and correlation Mahalanobis RMS, ridge .05",
        "match":"same date and raw-clock hour, train quartile current message count, train tertile preceding five-second mean messages, current abs return bins 0/<=.25/>.25; >=20 nonselected controls per stratum",
        "outcomes":"20-second max absolute last-trade excursion; absolute change in mean spread/OBI and log1p(mean message count/depth) between five seconds strictly before and five seconds strictly after t",
        "train_eligible_n":len(rawtrain),"train_dates":[d[0] for d in train],"validation_dates":[d[0] for d in val],
        "activity_cuts":cuts.tolist(),"past_activity_cuts":pcuts.tolist(),"threshold_train99":threshold,
        "alert_policy":"retrospective eligible rows; strict train99 exceedance, episode starts separated by >5s between exceedances; no cross-day joins",
        "archive":archive,"archive_coverage":cov,"validation":reports,
        "source_hashes":{"one":sha(a.one_dir/"score_summary.json"),"quarter":sha(a.quarter_dir/"score_summary.json"),"script":sha(Path(__file__))}}
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"transition_summary.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    with (a.out/"transition_top30.csv").open("x",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(peaks[0]));w.writeheader();w.writerows(peaks)
    if archive:
        with (a.out/"archived_event_extract.csv").open("x",newline="",encoding="utf-8") as f:
            w=csv.writer(f);w.writerow(["day","split","ts_us","direction","model_name","shock_anchor_ts_us","event_price","shock_anchor_price","candidate_close_us"])
            for day,split,_ in train+val:
                for z in events.get(day,[]):w.writerow([day,split,*z,(z[0]//SEC+1)*SEC])
    print("COMPLETE",a.out,flush=True)

if __name__=="__main__":
    with threadpool_limits(limits=2):main()
