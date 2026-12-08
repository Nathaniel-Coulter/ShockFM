"""Canonical I: nested fivefold data scaling with the Pilot03 vocabulary frozen.

Put in futures_research/src alongside the unchanged V2/V3 scripts.
--plan reads metadata and partition names only; --prepare builds both grids
and encodes using Pilot03 train-fitted bins; --train trains from scratch.
No latent event test evaluation, detector labels, or production edits.
"""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, sys
from datetime import date, datetime, timezone
from pathlib import Path
import numpy as np
import build_shockfm_sequence_dataset_v2 as builder
import prepare_shockfm_1s_dataset_v2 as one
import fit_shockfm_tokenizer_v3 as tok

ROOT=Path(__file__).resolve().parent.parent
SRC=Path(__file__).resolve().parent
DATA=ROOT/"data/processed/shockfm_dataset_v2"
RAW=ROOT/"data/processed/es_t2_parquet"
OUT=ROOT/"outputs/shockfm_canonical01"
TRAINOUT=ROOT/"outputs/shockfm_training_v2"
HOLD=ROOT/"outputs/shockfm_pilot03_holdout_v1"
NAME="canonical01"
NTRAIN,NVAL,NTEST=120,20,20
BEGIN="2024-04-01"
SEEDS=(2026,17,29)
RES=("250ms","1s")

def require(ok,msg):
    if not ok:raise ValueError(msg)

def read(p):return json.loads(p.read_text(encoding="utf-8"))

def write(p,obj):
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
    os.replace(tmp,p)

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for a in iter(lambda:f.read(1024*1024),b""):h.update(a)
    return h.hexdigest()

def script_paths():
    return [Path(__file__),Path(builder.__file__),Path(one.__file__),Path(tok.__file__),
            SRC/"train_shockfm_v2.py",SRC/"shockfm_model.py"]

def dirs(res,canonical=True):
    return DATA/((NAME if canonical else "pilot03")+("_1s" if res=="1s" else ""))

def spec_path(res,canonical=True):return dirs(res,canonical)/f"tokens_{res}_v2/token_schema.json"

def pick_dates(raw):
    days={}
    for p in raw.glob("year=*/month=*/day=*/part-000.parquet"):
        try:
            y=int(p.parent.parent.parent.name.split("=")[1])
            m=int(p.parent.parent.name.split("=")[1])
            d=int(p.parent.name.split("=")[1])
            day=date(y,m,d)
        except (ValueError,IndexError):continue
        if day.isoformat()>=BEGIN and day.weekday()<5 and p.stat().st_size>0:
            require(day.isoformat() not in days,"Duplicate partition")
            days[day.isoformat()]=p
    chosen=sorted(days)[:NTRAIN+NVAL+NTEST]
    require(len(chosen)==NTRAIN+NVAL+NTEST,f"Only {len(chosen)} available weekday partitions after {BEGIN}; do not silently shorten.")
    return chosen,days

def make_plan():
    require(not OUT.exists(),"Canonical01 plan already exists; do not overwrite.")
    pilot=read(dirs("250ms",False)/"shockfm_schema.json")
    reference=read(dirs("1s",False)/"shockfm_schema.json")
    hold=read(HOLD/"holdout_summary.json");freeze=read(HOLD/"freeze_manifest.json")
    require(hold["test_scored"] and hold["no_training_or_refit_on_test"]
            and hold["freeze_sha256"]==sha(HOLD/"freeze_manifest.json")
            and hold["protocol"]==freeze["protocol"],"Pilot03 holdout provenance mismatch")
    dates=[r["day"] for r in pilot["per_day"]]
    require(len(dates)==40 and dates==[r["day"] for r in reference["per_day"]],"Pilot03 split mismatch")
    require([r["day"] for r in pilot["per_day"] if r["split"]=="test"]==hold["test_dates"],"Pilot03 test list mismatch")
    require(pilot["clock_bounds"]==["12:00","20:00"] and pilot["seq_len"]==80 and pilot["step_ms"]==250
            and pilot["stride_s"]==10 and pilot["warmup_s"]==60 and pilot["max_gap_s"]==60
            and pilot["max_rows_per_day"]==0,"Unexpected Pilot03 data parameters; do not silently change")
    days,files=pick_dates(RAW)
    tr,va,te=days[:NTRAIN],days[NTRAIN:NTRAIN+NVAL],days[NTRAIN+NVAL:]
    require(set(dates)<=set(tr),"Canonical training must contain all 40 retired Pilot03 dates")
    require(max(dates)<min(va),"Old pilot dates must not enter new validation/test")
    require(all(not dirs(r).exists() for r in RES),"Canonical output dataset already exists")
    params={};source={};model_hash=sha(SRC/"shockfm_model.py")
    for r in RES:
        sp=read(spec_path(r,False))
        cfgpath=TRAINOUT/f"pilot03_{r}_e30"/"run_config.json"
        cfg=read(cfgpath)
        require(cfg["token_schema"]==sp and cfg["model_source_sha256"]==model_hash,"Pilot03 model/token provenance mismatch")
        require(cfg["args"]["epochs"]==30 and cfg["args"]["batch_size"]==64 and cfg["args"]["lr"]==3e-4
                 and cfg["args"]["seed"]==2026 and cfg["args"]["device"]=="cuda"
                 and not cfg["args"]["no_amp"],"Pilot03 training setting mismatch")
        require(cfg["config"]["d_model"]==128 and cfg["config"]["n_layers"]==3 and cfg["config"]["n_heads"]==4
                and cfg["config"]["d_ff"]==512 and cfg["config"]["seq_len"]==(79 if r=="250ms" else 19),"Architecture mismatch")
        require(sp["group_features"]==tok.GROUPS and sp["groups"]==list(tok.GROUPS),"Tokenizer grouping mismatch")
        # Frozen holdout verified this exact checkpoint and tokenizer.
        require(cfg["config"]==freeze["environment"]["model_info"][r]["config"],"Holdout model configuration mismatch")
        require(sp["source_schema_sha256"]==sha(dirs(r,False)/"shockfm_schema.json"),"Pilot03 token schema ancestry mismatch")
        for p in (cfgpath,spec_path(r,False),dirs(r,False)/"shockfm_schema.json"):
            source[str(p.resolve())]=sha(p)
        params[r]={"config":cfg["config"],"n_params":cfg["n_params"],"pilot_token_schema_sha256":sha(spec_path(r,False)),
                   "pilot_token_sha256":sp["token_sha256"]}
    # Plan by partition metadata only; never inspect reserved test raw contents.
    info={d:{"path":str(files[d].resolve()),"size_bytes":files[d].stat().st_size,
             "mtime_ns":files[d].stat().st_mtime_ns} for d in days}
    for p in (HOLD/"holdout_summary.json",HOLD/"freeze_manifest.json"):source[str(p.resolve())]=sha(p)
    result={"version":"canonical01-data-scale-v1","created_utc":datetime.now(timezone.utc).isoformat(),
            "scope":"Fivefold planned training date count, same architecture/vocabulary, both native resolutions. Pilot03 holdout retired into development; new test dates reserved for future one-time evaluation. Test bars/tokens may be materialized by original builder, but no test NLL, alerts, or outcomes in this runner.",
            "sampling":"First 160 existing nonempty weekday partition files on/after 2024-04-01, chronological; not an exchange calendar; no data/outcome screening or replacement. Nonempty means file bytes, not verified rows.",
            "dates":{"train":tr,"val":va,"test":te},"pilot03_dates_now_development":dates,
            "clock_bounds":pilot["clock_bounds"],"warmup_s":pilot["warmup_s"],"max_gap_s":pilot["max_gap_s"],
            "lookback_s":20,"stride_s":10,"raw_partition_metadata":info,
            "source_hashes":source,"script_hashes":{str(p.resolve()):sha(p) for p in script_paths()},
            "model_configs":params,"train_parameters":{"epochs":30,"batch_size":64,"lr":.0003,"seeds":list(SEEDS),"device":"cuda"},
            "interpretation":"Same model dimensions, exact Pilot03 fitted token bins and IDs, same epochs; number of optimizer updates grows with corpus. A fixed-update-budget comparison and separate train-refitted tokenization can be studied later. New holdout is untouched by ShockFM evaluation, not claimed unseen by all historical engineered-strategy research.",
            "test_scored":False}
    OUT.mkdir(parents=True,exist_ok=False);write(OUT/"canonical01_plan.json",result)
    for k,v in result["dates"].items():print(k,len(v),v[0],v[-1],flush=True)
    print("PLAN COMPLETE",OUT/"canonical01_plan.json",flush=True)
    print("No raw rows opened; inspect planned dates before --prepare.",flush=True)

def plan():
    p=read(OUT/"canonical01_plan.json")
    require(p["version"]=="canonical01-data-scale-v1" and not p["test_scored"],"Plan mismatch")
    for f,h in {**p["script_hashes"],**p["source_hashes"]}.items():
        require(sha(Path(f))==h,f"Frozen file changed: {f}")
    require([len(p["dates"][k]) for k in ("train","val","test")]==[NTRAIN,NVAL,NTEST],"Split count mismatch")
    days=sum([p["dates"][k] for k in ("train","val","test")],[])
    require(days==sorted(set(days)),"Nonchronological plan")
    for d in days:
        row=p["raw_partition_metadata"][d];f=Path(row["path"])
        require(f.resolve()==builder.day_path(RAW,d).resolve(),"Raw path changed")
        st=f.stat()
        require(st.st_size==row["size_bytes"] and st.st_mtime_ns==row["mtime_ns"],f"Raw partition metadata changed: {d}")
    return p

def run(script,args):
    cmd=[sys.executable,str(SRC/script),*map(str,args)]
    print("RUN",subprocess.list2cmdline(cmd),flush=True)
    subprocess.run(cmd,cwd=ROOT.parent,check=True)

def verify_dataset(res,p):
    folder=dirs(res);s=read(folder/"shockfm_schema.json")
    require(s["clock_bounds"]==p["clock_bounds"] and s["warmup_s"]==p["warmup_s"] and s["max_gap_s"]==p["max_gap_s"]
             and s["lookback_s"]==20 and s["stride_s"]==10 and s["max_rows_per_day"]==0,"Dataset settings differ")
    for split,days in p["dates"].items():
        require([r["day"] for r in s["per_day"] if r["split"]==split]==days,f"{res} {split} split mismatch")
    require(all(r["windows"]>0 for r in s["per_day"]),"Zero-window planned date. Stop; do not replace based on outcomes.")
    require(s["step_ms"]==(250 if res=="250ms" else 1000) and s["seq_len"]==(80 if res=="250ms" else 20),"Grid mismatch")
    with (folder/"shockfm_sequences.npy").open("rb") as f:
        # mmap checks shape without materializing tensor
        x=np.load(folder/"shockfm_sequences.npy",mmap_mode="r",allow_pickle=False)
        require(list(x.shape)==s["shape"],"Sequence shape mismatch")
        del x
    return s

def encode_batch(x,schema,fixed,res):
    d=tok.regrid(x,schema["sequence_features"],res=="1s")
    ids=[]
    for g in fixed["groups"]:
        z=np.zeros(d[fixed["group_features"][g][0]].shape,np.int32)
        for f in fixed["group_features"][g]:
            fs=fixed["feature_specs"][f];z=z*fs["base"]+tok.encode(d[f],fs)
        require(np.all((z>=0)&(z<fixed["group_vocab_sizes"][g])),"Encoded ID outside frozen vocabulary")
        ids.append(z)
    return np.stack(ids,axis=-1),d["event_count"]>0

def occ(counts):
    n=counts.sum();require(n>0,"Empty token split")
    p=counts[counts>0]/n
    return {"occupied":int(len(p)),"vocab":int(len(counts)),"dominant_fraction":float(p.max()),
            "entropy_nats":float(-(p*np.log(p)).sum())}

def tokenize_frozen(res,p,s):
    folder=dirs(res);out=folder/f"tokens_{res}_v2"
    if out.exists():
        sp=read(out/"token_schema.json")
        require(sp["source_schema_sha256"]==sha(folder/"shockfm_schema.json")
                and sp["pilot_token_schema_sha256"]==sha(spec_path(res,False))
                and sp["token_sha256"]==sha(out/"tokens.npy")
                and sp["active_mask_sha256"]==sha(out/"active_mask.npy"),"Existing token output differs; preserve it.")
        return sp
    fixed=read(spec_path(res,False));x=np.load(folder/"shockfm_sequences.npy",mmap_mode="r",allow_pickle=False)
    a,b=s["splits"]["train"];c,d=s["splits"]["val"];e,f=s["splits"]["test"]
    require(a==0<b==c<d==e<f==len(x),"Invalid split ranges")
    # Verify the new tokenization path reproduces actual old training tensor IDs.
    old_x=np.load(dirs(res,False)/"shockfm_sequences.npy",mmap_mode="r",allow_pickle=False)
    old_t=np.load(spec_path(res,False).parent/"tokens.npy",mmap_mode="r",allow_pickle=False)
    old_s=read(dirs(res,False)/"shockfm_schema.json")
    old_mask=np.load(spec_path(res,False).parent/"active_mask.npy",mmap_mode="r",allow_pickle=False)
    n=min(512,old_s["splits"]["train"][1])
    z,mask=encode_batch(old_x[:n],old_s,fixed,res)
    np.testing.assert_array_equal(z,old_t[:n]);np.testing.assert_array_equal(mask,old_mask[:n])
    del old_x,old_t,old_mask
    out.mkdir(exist_ok=False)
    shape=(len(x),x.shape[1],len(fixed["groups"]))
    tokens=np.lib.format.open_memmap(out/"tokens.npy",mode="w+",dtype=np.int32,shape=shape)
    active=np.lib.format.open_memmap(out/"active_mask.npy",mode="w+",dtype=bool,shape=shape[:2])
    counts={split:{g:np.zeros(fixed["group_vocab_sizes"][g],np.int64) for g in fixed["groups"]} for split in ("train","val")}
    activity={split:[0,0] for split in counts}
    # Test token materialization is allowed; no test occupancy, outcomes or NLL.
    for split in ("train","val","test"):
        lo,hi=s["splits"][split]
        for j in range(lo,hi,1024):
            k=min(j+1024,hi);z,m=encode_batch(x[j:k],s,fixed,res)
            tokens[j:k]=z;active[j:k]=m
            if split!="test":
                for i,g in enumerate(fixed["groups"]):counts[split][g]+=np.bincount(z[:,:,i].ravel(),minlength=len(counts[split][g]))
                activity[split][0]+=int(m.sum());activity[split][1]+=m.size
        print("ENCODED",res,split,hi-lo,"windows",flush=True)
    tokens.flush();active.flush();del tokens,active
    occupancy={g:{split:occ(counts[split][g]) for split in counts} for g in fixed["groups"]}
    require(all(v["train"]["occupied"]>1 for v in occupancy.values()),"Constant training token group")
    sp={**fixed,"shape":list(shape),"splits":s["splits"],"occupancy":occupancy,
        "active_fraction_train":activity["train"][0]/activity["train"][1],
        "active_fraction_val":activity["val"][0]/activity["val"][1],
        "source_schema_sha256":sha(folder/"shockfm_schema.json"),"token_sha256":sha(out/"tokens.npy"),
        "active_mask_sha256":sha(out/"active_mask.npy"),
        "script_sha256":sha(Path(__file__)),"pilot_token_schema_sha256":sha(spec_path(res,False)),
        "fit_scope":"No refit. Exact Pilot03 training-only token edges/vocabulary. Expanded train/val occupancy reported. Test encoded, not scored."}
    write(out/"token_schema.json",sp)
    return sp

def prepare():
    p=plan()
    if (OUT/"prepared_manifest.json").exists():
        verify_prepared(p);print("ALREADY PREPARED",flush=True);return
    require(shutil.disk_usage(DATA).free>=25*1024**3,"At least 25 GiB free required before preparation")
    # Each old builder is a stage; existing incomplete outputs are never overwritten.
    if not dirs("250ms").exists():
        days=sum([p["dates"][k] for k in ("train","val","test")],[])
        run("build_shockfm_sequence_dataset_v2.py",["--root",ROOT,"--run-name",NAME,
           "--start-clock",p["clock_bounds"][0],"--end-clock",p["clock_bounds"][1],
           "--warmup-s",p["warmup_s"],"--max-gap-s",p["max_gap_s"],"--train-days",NTRAIN,"--val-days",NVAL,"--days",*days])
    s4=verify_dataset("250ms",p)
    if not dirs("1s").exists():
        run("prepare_shockfm_1s_dataset_v2.py",["--dataset",dirs("250ms"),"--out",dirs("1s")])
    s1=verify_dataset("1s",p)
    require(s4["splits"]==s1["splits"] and [r["windows"] for r in s4["per_day"]]==[r["windows"] for r in s1["per_day"]],"Native windows differ")
    info={};hashes={}
    for res,s in (("250ms",s4),("1s",s1)):
        sp=tokenize_frozen(res,p,s)
        fixed=read(spec_path(res,False))
        for key in ("groups","group_features","feature_specs","group_vocab_sizes"):
            require(sp[key]==fixed[key],"Tokenizer vocabulary changed")
        info[res]={"shape":sp["shape"],"splits":sp["splits"],
                   "occupancy":sp["occupancy"],"active_fraction_train":sp["active_fraction_train"],"active_fraction_val":sp["active_fraction_val"]}
        for f in (dirs(res)/"shockfm_schema.json",spec_path(res),spec_path(res).parent/"tokens.npy",spec_path(res).parent/"active_mask.npy"):
            hashes[str(f.resolve())]=sha(f)
    write(OUT/"prepared_manifest.json",{"plan_sha256":sha(OUT/"canonical01_plan.json"),"datasets":info,
                                       "file_hashes":hashes,"test_scored":False})
    print("PREPARED",OUT/"prepared_manifest.json",flush=True)

def verify_prepared(p):
    m=read(OUT/"prepared_manifest.json")
    require(m["plan_sha256"]==sha(OUT/"canonical01_plan.json") and not m["test_scored"],"Preparation manifest mismatch")
    for f,h in m["file_hashes"].items():require(sha(Path(f))==h,f"Prepared artifact changed: {f}")
    return m

def train(seed,resolution):
    p=plan();verify_prepared(p)
    reslist=RES if resolution=="both" else (resolution,)
    for res in reslist:
        name=f"{NAME}_{res}_e30_s{seed}";out=TRAINOUT/name
        if not out.exists():
            run("train_shockfm_v2.py",["--dataset",dirs(res),"--resolution",res,"--run-name",name,
                "--epochs",30,"--batch-size",64,"--lr",.0003,"--seed",seed,"--device","cuda"])
        cfg=read(out/"run_config.json")
        require(cfg["config"]==p["model_configs"][res]["config"] and cfg["n_params"]==p["model_configs"][res]["n_params"],
                "Architecture or parameter count differs from Pilot03")
        require(cfg["token_schema"]==read(spec_path(res)) and cfg["args"]["seed"]==seed
                and cfg["args"]["epochs"]==30 and cfg["args"]["batch_size"]==64
                and cfg["args"]["lr"]==.0003,"Training configuration mismatch")
        logs=[json.loads(l) for l in (out/"training_log.jsonl").read_text(encoding="utf-8").splitlines() if l]
        require([r["epoch"] for r in logs]==list(range(1,31)) and (out/"shockfm_best.pt").is_file()
                and (out/"shockfm_last.pt").is_file(),"Incomplete training output. Keep it; original trainer does not resume.")
        print("TRAIN COMPLETE",res,seed,"best validation NLL",min(r["val"]["sum_group_nll"] for r in logs),flush=True)
    print("No test NLL or latent events evaluated. Send training configs/logs.",flush=True)

def self_test():
    builder.self_test();one.self_test()
    # Token encoding equivalence on a synthetic tensor using original v3 operations.
    rng=np.random.default_rng(3)
    x=np.abs(rng.normal(size=(4,80,len(builder.FEATURES)))).astype(np.float32)
    d=tok.regrid(x,builder.FEATURES,False);specs={}
    for g,fs in tok.GROUPS.items():
        for f in fs:specs[f]=tok.calibrate(d[f].ravel(),f in tok.SIGNED,tok.BINS[f])
    fixed={"groups":list(tok.GROUPS),"group_features":tok.GROUPS,"feature_specs":specs,
           "group_vocab_sizes":{g:int(np.prod([specs[f]["base"] for f in fs])) for g,fs in tok.GROUPS.items()}}
    z,m=encode_batch(x,{"sequence_features":builder.FEATURES},fixed,"250ms")
    z1,m1=encode_batch(x[:2],{"sequence_features":builder.FEATURES},fixed,"250ms")
    np.testing.assert_array_equal(z[:2],z1);np.testing.assert_array_equal(m[:2],m1)
    print("PASS: frozen tokenizer batch invariance.",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for n in ("plan","prepare","train","self-test"):g.add_argument("--"+n,action="store_true")
    p.add_argument("--seed",type=int,choices=SEEDS,default=2026);p.add_argument("--resolution",choices=("both",*RES),default="both")
    a=p.parse_args();self_test()
    if a.plan:make_plan()
    elif a.prepare:prepare()
    elif a.train:train(a.seed,a.resolution)

if __name__=="__main__":main()
