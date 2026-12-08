"""Canonical02 width-256 representation ablation, development only.

Derived from the existing dimension-128 ablation. Reuses the Canonical01
native comparator and matching calibration only after verifying source hashes
and exact shared state/timestamp grids. Re-fits all dimension-matched controls
and metrics at 256 dimensions. Compares the two trained widths on the same dates.
No test evaluation, training, or edits to prior runs. Resumable delta cache.
"""
from __future__ import annotations
import argparse, csv, json, os, time, shutil
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import analyze_shockfm_transitions_v2 as v2
import analyze_shockfm_native_events_v1 as native
from fit_shockfm_tokenizer_v3 import regrid, encode

ROOT = Path(__file__).resolve().parent.parent
SEEDS = (2026, 17, 29)
DIM = 256
SEC = 1_000_000
OUT = v2.OUTCOMES
POLICIES = ("train_calibrated", "retrospective_equal_budget")


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(p, x):
    temp = p.with_suffix(p.suffix + ".tmp")
    temp.write_text(json.dumps(x, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temp, p)


def prefix_tokens(bars, ends, schema, spec):
    """Only bars available at the context end; target-second padding unused."""
    q = 1000 // schema["step_ms"]
    n = 19*q
    x = bars[ends[:,None] + np.arange(1-n,1)].copy()
    ix = {f:i for i,f in enumerate(schema["sequence_features"])}
    x[:,0,ix["ret_1"]] = x[:,0,ix["abs_ret_1"]] = 0
    px = x[:,:,ix["price_last"]]
    x[:,:,ix["ret_from_start"]] = px-px[:,:1]
    x = np.concatenate((x,np.repeat(x[:,-1:],q,axis=1)),axis=1)
    d = regrid(x.astype(np.float32),schema["sequence_features"],q==1)
    zz = []
    for g in spec["groups"]:
        z = np.zeros((len(ends),n),np.int32)
        for f in spec["group_features"][g]:
            fs = spec["feature_specs"][f]
            z = z*fs["base"]+encode(d[f][:,:n],fs)
        if np.any((z<0)|(z>=spec["group_vocab_sizes"][g])):
            raise ValueError("Invalid token ID")
        zz.append(z)
    return np.stack(zz,axis=-1)


def fit_linear(x):
    # Both controls use identical per-coordinate train-only scale.
    mu = x.mean(0); sd = x.std(0)
    sd[sd<1e-10] = 1.
    z = (x-mu)/sd
    cov = z.T@z/len(z)
    eig,u = np.linalg.eigh((cov+cov.T)/2)
    basis = {}
    basis["pca"] = u[:,-DIM:][:,::-1].copy()
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        basis[f"rp_{seed}"] = np.linalg.qr(rng.standard_normal((x.shape[1],DIM)),mode="reduced")[0]
    for b in basis.values():
        np.testing.assert_allclose(b.T@b,np.eye(DIM),atol=1e-9)
    return mu,sd,basis,eig


def self_test():
    native.self_test()
    rng = np.random.default_rng(1)
    x = rng.normal(size=(384,320)); x[:,0]=0
    mu,sd,basis,eig = fit_linear(x)
    for b in basis.values():
        lhs = ((x[1:]-x[:-1])/sd)@b
        rhs = ((x[1:]-mu)/sd)@b-((x[:-1]-mu)/sd)@b
        np.testing.assert_allclose(lhs,rhs,atol=1e-12)
    print("PASS: training standardization, orthonormal PCA/RP, level/delta equivalence.",flush=True)


def load_models(a,folder,meta,spec,res):
    import torch
    import shockfm_model
    from shockfm_model import ShockFM,ShockFMConfig
    if a.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu")
    device = torch.device(a.device)
    manifest = read_json(folder.parent/"run_config.json")
    cp = folder.parent/"shockfm_best.pt"
    if (v2.sha(cp)!=meta["checkpoint_sha256"] or manifest["token_schema"]!=spec
        or v2.sha(Path(shockfm_model.__file__))!=manifest["model_source_sha256"]):
        raise ValueError("Checkpoint/model/token provenance mismatch")
    ck = torch.load(cp,map_location="cpu",weights_only=True)
    config = ck["config"]
    if (config!=manifest["config"] or ck["token_sha256"]!=meta["token_sha256"]
        or ck["epoch"]!=meta["epoch"] or config["d_model"]!=DIM
        or config["seq_len"]!=(19 if res=="1s" else 79)
        or config["groups"]!=spec["groups"] or config["group_vocab_sizes"]!=spec["group_vocab_sizes"]):
        raise ValueError("Invalid model configuration")
    trained = ShockFM(ShockFMConfig(**config))
    trained.load_state_dict(ck["model_state_dict"],strict=True)
    trained = trained.to(device).eval()
    random = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        random[f"random_transformer_{seed}"] = ShockFM(ShockFMConfig(**config)).to(device).eval()
    return torch,device,trained,random,{"config":config,"checkpoint_sha256":v2.sha(cp),
        "model_source_sha256":manifest["model_source_sha256"],"torch":torch.__version__,
        "training_seed":manifest["args"]["seed"],"device":str(device),
        "device_name":torch.cuda.get_device_name(device) if device.type=="cuda" else "cpu"}


def infer(z,model,torch,device,groups):
    with torch.inference_mode():
        inp = torch.from_numpy(z.astype(np.int64)).to(device)
        out = model.extract_last_hidden({g:inp[:,:,i] for i,g in enumerate(groups)})
        h = out.float().cpu().numpy()
    if h.shape!=(len(z),DIM) or not np.isfinite(h).all():
        raise ValueError("Invalid hidden representation")
    return h


def read_wide_day(a,b,day,n):
    # Identical checks to V2 read_day, with width 256 instead of 128.
    with np.load(a/f"scores_{day}.npz",allow_pickle=False) as f,np.load(b/f"scores_{day}.npz",allow_pickle=False) as g:
        t=f["close_us"];x=f["state"].astype(float)
        np.testing.assert_array_equal(t,g["close_us"])
        np.testing.assert_array_equal(x,g["state"])
        h=[f["pre_event_hidden"],g["pre_event_hidden"]]
        sur=[f["surprisal"].sum(1),g["surprisal"].sum(1)]
        mark=[f["markov_nll"].sum(1),g["markov_nll"].sum(1)]
    if len(t)!=n or x.shape!=(n,9) or any(z.shape!=(n,DIM) for z in h):
        raise ValueError(f"{day}: shape mismatch")
    if np.any(t%SEC) or np.any(np.diff(t)<=0) or any(not np.isfinite(z).all() for z in [x,*h,*sur,*mark]):
        raise ValueError(f"{day}: timestamp or finite-value failure")
    if np.any(t.astype("datetime64[us]").astype("datetime64[D]")!=np.datetime64(day)):
        raise ValueError(f"{day}: unexpected raw date")
    if np.any(x[:,[2,3,4,5,7,8]]<0): raise ValueError("Negative raw state")
    return t,x,h,sur,mark


def data(a,s):
    day,_,n=s
    t,x,h,_,_=read_wide_day(a.one_dir,a.quarter_dir,day,n)
    j=v2.indices(t)
    if not len(j):
        raise ValueError(f"No common eligible rows: {day}")
    return t,x,h,j


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--one-dir",type=Path,default=ROOT/"outputs/shockfm_training_v2/canonical02_width256_1s_e30_s2026/dense_scores_best")
    p.add_argument("--quarter-dir",type=Path,default=ROOT/"outputs/shockfm_training_v2/canonical02_width256_250ms_e30_s2026/dense_scores_best_1s_aligned")
    p.add_argument("--one-data",type=Path,default=ROOT/"data/processed/shockfm_dataset_v2/canonical01_1s")
    p.add_argument("--quarter-data",type=Path,default=ROOT/"data/processed/shockfm_dataset_v2/canonical01")
    p.add_argument("--native-summary",type=Path,default=ROOT/"outputs/shockfm_native_events_canonical01/native_event_summary.json")
    p.add_argument("--out",type=Path,default=ROOT/"outputs/shockfm_representation_ablation_canonical02_width256")
    p.add_argument("--prior-ablation",type=Path,default=ROOT/"outputs/shockfm_representation_ablation_canonical01")
    p.add_argument("--prior-one-dir",type=Path,default=ROOT/"outputs/shockfm_training_v2/canonical01_1s_e30_s2026/dense_scores_best")
    p.add_argument("--prior-quarter-dir",type=Path,default=ROOT/"outputs/shockfm_training_v2/canonical01_250ms_e30_s2026/dense_scores_best_1s_aligned")
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--pca-per-day",type=int,default=1024)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--verify-only",action="store_true",help="Check provenance and models without writing output.")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    a.linear_only=False
    if min(a.batch_size,a.threads,a.pca_per_day)<1: p.error("Positive batch, thread and sample sizes required")
    with threadpool_limits(limits=a.threads):
        self_test()
        if not a.self_test: run(a)


def run(a):
    m1,m4,train,val=v2.read_meta(a.one_dir,a.quarter_dir)
    p1,p4,ptr,pva=v2.read_meta(a.prior_one_dir,a.prior_quarter_dir)
    if train!=ptr or val!=pva or len(train)!=120 or len(val)!=20:
        raise ValueError("Canonical01/02 development universe mismatch")
    if train[0][0]!="2024-04-01" or train[-1][0]!="2024-09-16" or val[0][0]!="2024-09-17" or val[-1][0]!="2024-10-14":
        raise ValueError("Unexpected canonical date range")
    old=read_json(a.native_summary)
    prior_path=a.prior_ablation/"representation_ablation_summary.json"
    prior=read_json(prior_path)
    pm=read_json(a.prior_ablation/"manifest.json")
    if prior["manifest"]!=pm or pm["dim"]!=128 or pm["linear_only"] or pm["seeds"]!=list(SEEDS):
        raise ValueError("Prior ablation manifest mismatch")
    if pm["native_summary_sha256"]!=v2.sha(a.native_summary) or pm["numpy"]!=np.__version__:
        raise ValueError("Prior native summary or NumPy version mismatch")
    if pm["ablation_script_sha256"]!=v2.sha(Path(__file__).with_name("analyze_shockfm_representation_ablation_v1.py")):
        raise ValueError("Prior ablation implementation changed")
    if any(pm[k]!=getattr(a,k) for k in ("pca_per_day","batch_size","threads")):
        raise ValueError("Preserve prior sampling/batch/thread settings")
    days=train+val
    metas={}
    for res,folder,score_folder,meta,step in [
        ("1s",a.one_data,a.one_dir,m1,1000),("250ms",a.quarter_data,a.quarter_dir,m4,250)]:
        schema,prov=native.load_source(folder,meta,days,step)
        spec=read_json(folder/f"tokens_{res}_v2/token_schema.json")
        metas[res]=(folder,score_folder,meta,schema,spec,prov)
        for k in ("schema_sha256","token_schema_sha256","token_sha256"):
            if prov[k]!=old["source_datasets"][res][k]:
                raise ValueError("Prior native source hash mismatch")
    hashes={"one":v2.sha(a.one_dir/"score_summary.json"),"quarter":v2.sha(a.quarter_dir/"score_summary.json"),
        "transition_v2":v2.sha(Path(v2.__file__)),"script":v2.sha(Path(native.__file__))}
    prior_hashes={**hashes,"one":v2.sha(a.prior_one_dir/"score_summary.json"),
                  "quarter":v2.sha(a.prior_quarter_dir/"score_summary.json")}
    if (old["version"]!="native-events-v1" or old["source_hashes"]!=prior_hashes
        or pm["source_hashes"]!=prior_hashes
        or pm["train_dates"]!=old["train_dates"] or pm["validation_dates"]!=old["validation_dates"]
        or old["train_dates"]!=[s[0] for s in train] or old["validation_dates"]!=[s[0] for s in val]
        or old["channels"]!=list(native.CHANNELS) or old["outcome_columns"]!=list(OUT)
        or old["cooldown_seconds"]!=20 or old["events_per_hour_target"]!=12.5):
        raise ValueError("Prior native study does not match this evaluation framework")
    # Verify old inputs and new checkpoints; then verify exact equality of
    # the shared observed state and timestamp arrays before reusing matching.
    for res,oldsf in (("1s",a.prior_one_dir),("250ms",a.prior_quarter_dir)):
        folder,sf,meta,schema,spec,prov=metas[res]
        parent=oldsf.parent/"run_config.json"
        oldcfg=read_json(parent);newcfg=read_json(sf.parent/"run_config.json")
        log=[json.loads(line) for line in (sf.parent/"training_log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        if [r["epoch"] for r in log]!=list(range(1,31)):
            raise ValueError("Incomplete width training log: "+res)
        best=min(log,key=lambda r:r["val"]["sum_group_nll"])
        if best["epoch"]!=meta["epoch"]:
            raise ValueError("Dense scorer did not use validation-best checkpoint: "+res)
        if (newcfg["parent_run_config_sha256"]!=v2.sha(parent)
            or newcfg["token_schema"]!=oldcfg["token_schema"]
            or newcfg["baselines"]!=oldcfg["baselines"]
            or newcfg["config"]!={**oldcfg["config"],"d_model":DIM,"n_heads":8,"d_ff":1024}
            or oldcfg["config"]!=pm["model_info"][res]["config"]
            or newcfg["model_source_sha256"]!=oldcfg["model_source_sha256"]
            or v2.sha(oldsf.parent/"shockfm_best.pt")!=pm["model_info"][res]["checkpoint_sha256"]
            or newcfg["args"]["seed"]!=2026 or oldcfg["args"]["seed"]!=2026
            or any(newcfg["args"][k]!=oldcfg["args"][k] for k in ("epochs","batch_size","lr","device","no_amp"))):
            raise ValueError("Width experiment ancestry mismatch: "+res)
    inputs={}
    for day,_,n in days:
        known=pm["inputs"][day]
        for f in (a.prior_one_dir/f"scores_{day}.npz",a.prior_quarter_dir/f"scores_{day}.npz",
                  a.one_data/f"bars_{day}.npz",a.quarter_data/f"bars_{day}.npz"):
            if v2.sha(f)!=known[str(f.resolve())]:
                raise ValueError("Prior development input changed: "+str(f))
        t0,x0,_,_,m0=v2.read_day(a.prior_one_dir,a.prior_quarter_dir,day,n)
        t,x,_,_,m=read_wide_day(a.one_dir,a.quarter_dir,day,n)
        np.testing.assert_array_equal(t,t0)
        np.testing.assert_array_equal(x,x0)
        for u,v in zip(m,m0):np.testing.assert_array_equal(u,v)
        inputs[day]={str(f.resolve()):v2.sha(f) for f in [
            a.one_dir/f"scores_{day}.npz",a.quarter_dir/f"scores_{day}.npz",
            a.one_data/f"bars_{day}.npz",a.quarter_data/f"bars_{day}.npz"]}
        print("PROVENANCE",day,"PASS",flush=True)
    models={}; model_info={}
    if not a.linear_only:
        for res,(_,sf,meta,_,spec,_) in metas.items():
            models[res]=load_models(a,sf,meta,spec,res)
            model_info[res]=models[res][-1]
    import fit_shockfm_tokenizer_v3 as tok
    import score_shockfm_v3 as sc1
    import score_shockfm_250ms_v4 as sc4
    code_hashes={Path(mod.__file__).name:v2.sha(Path(mod.__file__)) for mod in (tok,sc1,sc4)}
    if pm["code_hashes"]!=code_hashes:
        raise ValueError("Prior scorer/tokenizer source changed")
    manifest={"version":"representation-ablation-width256-v1","source_hashes":hashes,
        "prior_ablation_summary_sha256":v2.sha(prior_path),
        "prior_ablation_manifest_sha256":v2.sha(a.prior_ablation/"manifest.json"),
        "prior_source_hashes":prior_hashes,
        "ablation_script_sha256":v2.sha(Path(__file__)),"native_summary_sha256":v2.sha(a.native_summary),
        "code_hashes":{Path(mod.__file__).name:v2.sha(Path(mod.__file__)) for mod in (tok,sc1,sc4)},
        "inputs":inputs,"model_info":model_info,"train_dates":old["train_dates"],"validation_dates":old["validation_dates"],
        "seeds":list(SEEDS),"pca_per_day":a.pca_per_day,"batch_size":a.batch_size,"threads":a.threads,
        "numpy":np.__version__,"linear_only":a.linear_only,"dim":DIM}
    if a.verify_only:
        print("PASS: width comparison provenance, exact shared development grids, checkpoint and model checks. No outputs written.",flush=True)
        return
    if a.out.exists():
        if not a.resume or read_json(a.out/"manifest.json")!=manifest:
            raise FileExistsError("Output exists; --resume requires exactly matching manifest")
        if (a.out/"representation_ablation_summary.json").exists():
            print("ALREADY COMPLETE",a.out,flush=True);return
    else:
        a.out.mkdir(parents=True)
        write_json(a.out/"manifest.json",manifest)
    cache=a.out/"cache";cache.mkdir(exist_ok=True)
    # Reserve room for the newly computed float32 deltas, not raw histories.
    remaining=sum(n*DIM*4*(4 if a.linear_only else 7)
        for day,_,n in days for res in metas if not (cache/f"{res}_{day}.npz").exists())
    if shutil.disk_usage(cache).free < remaining+512*1024**2:
        raise RuntimeError(f"Insufficient cache disk space: need about {remaining/1e9:.2f} GB plus margin")
    print(f"Remaining cache upper bound: {remaining/1e9:.2f} GB",flush=True)
    old_reports={r["day"]:r for r in old["validation"]}
    reports={s[0]:{"day":s[0],"eligible_n":old_reports[s[0]]["eligible_n"],
        "retrospective_budget":old_reports[s[0]]["retrospective_budget"],
        "all":old_reports[s[0]]["all"],"methods":{}} for s in val}
    thresholds={};counts={};linear_info={}; row_output=[]
    cuts=np.array(old["activity_cuts"]);pcuts=np.array(old["past_activity_cuts"])
    scale=np.array(old["prechange_scale"]);precuts=np.array(old["prechange_cuts"])
    for res,k in [("1s",0),("250ms",1)]:
        folder,sf,meta,schema,spec,prov=metas[res]
        q=1000//schema["step_ms"];raw_dim=19*q*len(native.CHANNELS)
        sample=[]; sample_count={}
        # Equal-size per-date samples of levels, independent of market values.
        for day_spec in train:
            day=day_spec[0];t,x,h,j=data(a,day_spec)
            bars,c=native.read_native(folder,schema,day,t,x)
            rng=np.random.default_rng(2026+int(day.replace("-","")))
            ii=np.sort(rng.choice(j,min(a.pca_per_day,len(j)),replace=False))
            sample_count[day]=len(ii)
            for lo in range(0,len(ii),a.batch_size):
                sample.append(native.native_context(bars,c[ii[lo:lo+a.batch_size]],schema).reshape(-1,raw_dim))
        sample=np.concatenate(sample)
        if len(sample)<=DIM:raise ValueError("Insufficient train PCA contexts")
        mu,sd,bases,eig=fit_linear(sample); del sample
        linear_info[res]={"raw_dim":raw_dim,"fit_samples_per_day":sample_count,
            "pca_explained_variance_fraction":float(np.maximum(eig[-DIM:],0).sum()/np.maximum(eig,0).sum())}
        fitfile=a.out/f"linear_basis_{res}.npz"
        if fitfile.exists():
            with np.load(fitfile,allow_pickle=False) as f:
                np.testing.assert_array_equal(f["mu"],mu);np.testing.assert_array_equal(f["sd"],sd)
                for name,b in bases.items():np.testing.assert_array_equal(f[name],b)
        else:
            tmp=fitfile.with_suffix(".tmp.npz")
            np.savez(tmp,mu=mu,sd=sd,eigenvalues=eig,**bases);os.replace(tmp,fitfile)
        print("LINEAR FIT",res,linear_info[res],flush=True)
        keys=list(bases)+([] if a.linear_only else list(models[res][3]))
        projection=np.concatenate([b/sd[:,None] for b in bases.values()],axis=1).astype(np.float32)
        # Cache new deltas only. Trained differences stay float64, as in V2.
        def generate(day_spec,t,x,h,j):
            day=day_spec[0];fp=cache/f"{res}_{day}.npz"
            if fp.exists():
                with np.load(fp,allow_pickle=False) as f:
                    np.testing.assert_array_equal(f["t"],t[j])
                    z=f["delta"]
                if z.shape!=(len(j),len(keys),DIM) or not np.isfinite(z).all():
                    raise ValueError("Damaged cache")
                return z
            start=time.perf_counter()
            bars,c=native.read_native(folder,schema,day,t,x)
            z=np.empty((len(j),len(keys),DIM),np.float32)
            lo=0
            for d in native.native_deltas(bars,c,j,schema,a.batch_size):
                n=len(d)
                z[lo:lo+n,:len(bases)]=(d.reshape(n,raw_dim).astype(np.float32)@projection).reshape(n,len(bases),DIM)
                lo+=n
            if not a.linear_only:
                torch,device,trained,random,_=models[res]
                idx=np.union1d(j,j+1)
                # Hidden at dense row i ends one second BEFORE t[i].
                u=np.searchsorted(idx,j);v=np.searchsorted(idx,j+1)
                hidden=np.empty((len(idx),len(random),DIM),np.float32)
                for lo in range(0,len(idx),a.batch_size):
                    sub=idx[lo:lo+a.batch_size]
                    ends=c[sub]-q
                    tokens=prefix_tokens(bars,ends,schema,spec)
                    if lo==0:
                        starts=c[sub]-20*q+1
                        exact=(sc1.window_tokens(bars,starts,schema,spec)[0] if q==1 else
                               sc4.window_tokens(bars,starts,schema,spec))
                        np.testing.assert_array_equal(tokens,exact[:,:19*q])
                        predicted=infer(tokens,trained,torch,device,spec["groups"])
                        np.testing.assert_allclose(predicted,h[k][sub],rtol=1e-3,atol=2e-4,
                                                   err_msg=f"{res} {day}: stored trained hidden mismatch")
                    for l,model in enumerate(random.values()):
                        hidden[lo:lo+len(sub),l]=infer(tokens,model,torch,device,spec["groups"])
                    if lo and lo//a.batch_size%100==0:
                        print("  RANDOM FORWARD",res,day,lo,"/",len(idx),flush=True)
                z[:,len(bases):]=hidden[v]-hidden[u]
            if not np.isfinite(z).all():raise ValueError("Nonfinite new deltas")
            temp=fp.with_suffix(".tmp.npz")
            np.savez(temp,t=t[j],delta=z);os.replace(temp,fp)
            print("CACHE",res,day,len(j),f"{time.perf_counter()-start:.1f}s",flush=True)
            return z
        names=[f"{res}_{name}" for name in keys]+[f"{res}_trained"]
        def deltas(spec_day,t,x,h,j):
            z=generate(spec_day,t,x,h,j)
            d={name:z[:,i,:].astype(float) for i,name in enumerate(names[:-1])}
            d[names[-1]]=h[k][j+1].astype(float)-h[k][j]
            return d
        moments={};total=0
        for s in train:
            t,x,h,j=data(a,s);total+=len(j)
            for name,d in deltas(s,t,x,h,j).items():
                if name==names[-1]:
                    with threadpool_limits(limits=2): m=v2.moments(d)
                else: m=v2.moments(d)
                moments[name]=m if name not in moments else tuple(b+c for b,c in zip(moments[name],m))
            print("METRIC FIT",res,s[0],flush=True)
        if total!=old["train_eligible_n"]:raise ValueError("Training coverage mismatch")
        fits={name:v2.metric(m) for name,m in moments.items() if name!=names[-1]}
        with threadpool_limits(limits=2): fits[names[-1]]=v2.metric(moments[names[-1]])
        np.savez(a.out/f"metric_{res}.npz",**{f"{name}_{key}":v for name,fit in fits.items()
                 for key,v in zip(("mu","sd","invsqrt"),fit)})
        def scores(s,t,x,h,j):
            d=deltas(s,t,x,h,j)
            trained_d=d.pop(names[-1])
            out=v2.shift_scores(d,fits)
            with threadpool_limits(limits=2):
                out.update(v2.shift_scores({names[-1]:trained_d},fits))
            return {name:v for name,v in out.items() if name.endswith("_mahal")}
        all_train={}
        for s in train:
            t,x,h,j=data(a,s)
            for name,z in scores(s,t,x,h,j).items():all_train.setdefault(name,[]).append((t[j],z))
        for name,z in all_train.items():
            thresholds[name],counts[name]=native.calibrate_event_threshold(z,old["train_target_events"])
            print("THRESHOLD",name,counts[name],"/",old["train_target_events"],flush=True)
        del all_train
        trained_name=f"{res}_trained_mahal"
        raw_name=f"{res}_native_block_mahal";prev_raw=f"raw_native_{res}_block_mahal"
        thresholds[raw_name]=old["training_thresholds"][prev_raw];counts[raw_name]=old["training_event_counts"][prev_raw]
        for s in val:
            day=s[0];t,x,h,j=data(a,s);_,_,y,past=v2.parts(t,x,h,j);tt=t[j];xx=x[j]
            r=reports[day];budget=r["retrospective_budget"]
            if len(j)!=r["eligible_n"] or budget!=round(len(j)/3600*12.5):raise ValueError("Validation coverage mismatch")
            strata=((tt//(3600*SEC)%24)*36+np.searchsorted(cuts,xx[:,2],side="right")*9+
                np.searchsorted(pcuts,past,side="right")*3+np.where(abs(xx[:,1])==0,0,np.where(abs(xx[:,1])<=.25,1,2)))
            strata=strata*3+np.searchsorted(precuts,v2.prechange_strength(y[:,v2.PRECHANGE_SLICE],scale),side="right")
            def means(ix):return dict(zip(OUT,y[ix].mean(0).tolist())) if len(ix) else None
            r["methods"][raw_name]=old_reports[day]["methods"][prev_raw]
            for name,z in scores(s,t,x,h,j).items():
                top=np.argsort(-z,kind="stable")[:max(1,len(z)//100)]
                method={"top1_n":len(top),"top1":means(top),"top1_matched_refined":v2.matched(y,top,strata),"events":{}}
                for policy,ix in zip(POLICIES,(native.chronological(tt,z,thresholds[name]),native.ranked_events(tt,z,budget))):
                    native.check_spacing(tt,ix)
                    method["events"][policy]={"n":len(ix),"events_per_eligible_hour":len(ix)*3600/len(tt),
                        "outcome":means(ix),"matched_refined":native.matched_events(y,tt,ix,strata)}
                    for i in ix:row_output.append({"day":day,"method":name,"policy":policy,
                        "close_ts_raw":str(np.datetime64(int(tt[i]),"us")),"score":float(z[i]),**dict(zip(OUT,y[i].tolist()))})
                r["methods"][name]=method
            print("VALIDATE",res,day,"budget",budget,"shared grid verified",flush=True)
    # Day-level paired contrasts: equal weight per common day, no iid inference.
    monthly=[]; contrasts=[]
    for res in metas:
        trained=f"{res}_trained_mahal";raw=f"{res}_native_block_mahal"
        selected=[n for n in thresholds if n.startswith(res+"_")]
        for policy in POLICIES:
            for name in selected:
                r=[v["methods"][name]["events"][policy] for v in reports.values()]
                for outcome in OUT:
                    matched=[e["matched_refined"] for e in r]
                    vals=[m["difference"][outcome] for m in matched if m["difference"] is not None]
                    monthly.append({"resolution":res,"method":name,"policy":policy,"outcome":outcome,
                        "events":sum(e["n"] for e in r),"matched_events":sum(m["matched_n"] for m in matched),
                        "days_matched":len(vals),"mean_day_matched_difference":float(np.mean(vals)) if vals else None})
            families={"native_block":[raw],"pca":[f"{res}_pca_mahal"],
                "random_projection":[f"{res}_rp_{seed}_mahal" for seed in SEEDS]}
            if not a.linear_only:families["random_transformer"]=[f"{res}_random_transformer_{seed}_mahal" for seed in SEEDS]
            for family,controls in families.items():
                for outcome in OUT:
                    differences={}
                    for day,r in reports.items():
                        t=r["methods"][trained]["events"][policy]["matched_refined"]["difference"]
                        cs=[r["methods"][n]["events"][policy]["matched_refined"]["difference"] for n in controls]
                        if t is not None and all(c is not None for c in cs):
                            differences[day]=float(t[outcome]-np.mean([c[outcome] for c in cs]))
                    ds=list(differences.values())
                    contrasts.append({"resolution":res,"policy":policy,"control_family":family,"outcome":outcome,
                        "days":len(ds),"mean_paired_day_difference":float(np.mean(ds)) if ds else None,
                        "positive_days":sum(d>0 for d in ds),"day_differences":differences})
    def write_csv(path,rows):
        tmp=path.with_suffix(".tmp")
        with tmp.open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        os.replace(tmp,path)
    write_csv(a.out/"representation_ablation_metrics.csv",monthly)
    write_csv(a.out/"representation_ablation_alerts.csv",row_output)
    result={"scope":"Development only; validation used in prior checkpoint selection; no reserved test partitions accessed.",
        "manifest":manifest,"linear_fit":linear_info,
        "methods":"Native block comparator and matching calibration reused from hash-verified Canonical01 on identical state/time grids. All other representations use train-only full 256-D V2 centered correlation ridge .05 Mahalanobis RMS of adjacent 19s representation changes.",
        "linear":"PCA on uniformly sampled training context levels (standardized position/channel); random orthonormal Gaussian subspaces use identical scale, all fixed seeds retained. Float32 projections; float64 metric fits.",
        "random_transformer":"Exact trained architecture and tokenizer, fresh initialization only, eval mode; same 19s causal prefixes. Three seeds, no optimization. Random delta stored float32.",
        "events":"Identical prior eligibility, refined strata, strict threshold and 20s cooldown; equal-budget retrospective policy is not a live detector. Raw baseline alerts remain in prior CSV; archive overlaps not recomputed.",
        "contrasts":"Trained minus arithmetic mean of fixed-seed control family matched differences, paired by day; descriptive, not independent-event inference. All individual seed results retained.",
        "thresholds":thresholds,"training_event_counts":counts,"train_target_events":old["train_target_events"],
        "validation":list(reports.values()),"mean_day_metrics":monthly,"paired_day_contrasts":contrasts}
    old_width={r["day"]:r for r in prior["validation"]}
    if set(old_width)!=set(reports):raise ValueError("Prior validation date mismatch")
    old_contrasts={(r["resolution"],r["policy"],r["control_family"],r["outcome"]):r
                   for r in prior["paired_day_contrasts"]}
    width_rows=[];width_details=[]
    def record(res,policy,kind,outcome,diffs):
        ds=np.asarray(list(diffs.values()),dtype=float)
        # Date bootstrap is descriptive; dates may be serially dependent.
        rng=np.random.default_rng(2026)
        ci=np.quantile(ds[rng.integers(0,len(ds),(10000,len(ds)))].mean(1),[.025,.975]) if len(ds) else [None,None]
        row={"resolution":res,"policy":policy,"comparison":kind,"outcome":outcome,
             "days":len(ds),"mean_paired_day_difference":float(ds.mean()) if len(ds) else None,
             "positive_days":int((ds>0).sum()),"bootstrap_low":float(ci[0]) if len(ds) else None,
             "bootstrap_high":float(ci[1]) if len(ds) else None}
        width_rows.append(row);width_details.append({**row,"day_differences":diffs})
    for res in metas:
        name=f"{res}_trained_mahal"
        for policy in POLICIES:
            for outcome in OUT:
                diffs={}
                for day,r in reports.items():
                    wide=r["methods"][name]["events"][policy]["matched_refined"]["difference"]
                    narrow=old_width[day]["methods"][name]["events"][policy]["matched_refined"]["difference"]
                    if wide is not None and narrow is not None:
                        diffs[day]=float(wide[outcome]-narrow[outcome])
                record(res,policy,"trained256_minus_trained128",outcome,diffs)
    for row in contrasts:
        res,policy,family,outcome=(row[k] for k in ("resolution","policy","control_family","outcome"))
        oldrow=old_contrasts[(res,policy,family,outcome)]
        diffs={day:float(d-oldrow["day_differences"][day]) for day,d in row["day_differences"].items()
               if day in oldrow["day_differences"]}
        record(res,policy,"change_in_advantage_vs_"+family,outcome,diffs)
    result["width_comparison"]=width_details
    result["width_comparison_note"]="Same-date paired differences, width256 minus width128. Change in advantage uses each width's own dimension-matched controls (except shared native block). Descriptive date bootstrap; no independent-seed inference."
    write_csv(a.out/"width_comparison_metrics.csv",width_rows)
    write_json(a.out/"representation_ablation_summary.json",result)
    print("COMPLETE",a.out,flush=True)


if __name__=="__main__":
    main()
