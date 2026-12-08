"""Dense causal group surprisal and pre-event embeddings for Pilot-01A.
Detector-independent development scoring for train/val dates only.
Requires existing fit_shockfm_tokenizer_v2.py and shockfm_model.py.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from fit_shockfm_tokenizer_v2 import regrid, encode

ROOT=Path(__file__).resolve().parent.parent
STEP=250_000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def window_tokens(bars, starts, schema, spec):
    indices=starts[:,None]+np.arange(80)[None,:]
    x=bars[indices].copy()
    ix={f:i for i,f in enumerate(schema["sequence_features"])}
    x[:,0,ix["ret_1"]]=x[:,0,ix["abs_ret_1"]]=0
    px=x[:,:,ix["price_last"]]
    x[:,:,ix["ret_from_start"]]=px-px[:,:1]
    d=regrid(x.astype(np.float32),schema["sequence_features"],True)
    z=[]
    for g in spec["groups"]:
        token=np.zeros(d[spec["group_features"][g][0]].shape,dtype=np.int32)
        for feature in spec["group_features"][g]:
            f=spec["feature_specs"][feature]
            token=token*f["base"]+encode(d[feature],f)
        z.append(token)
    return np.stack(z,axis=-1),d


def valid_starts(valid,warmup):
    # Original 10s grid begins at its first warmup-aligned boundary.
    first=int(np.ceil(warmup/10))*40
    starts=np.arange(first,len(valid)-79,4,dtype=np.int64)
    bad=np.concatenate(([0],np.cumsum(~valid)))
    return starts[(bad[starts+80]-bad[starts])==0]


def markov_tables(tokens,spec):
    a,b=spec["splits"]["train"]
    tables=[]
    for i,g in enumerate(spec["groups"]):
        v=spec["group_vocab_sizes"][g]
        x=tokens[a:b,:-1,i].ravel()
        y=tokens[a:b,1:,i].ravel()
        prior=(np.bincount(y,minlength=v)+.5)/(len(y)+.5*v)
        counts=np.bincount(x.astype(np.int64)*v+y,minlength=v*v).reshape(v,v)
        tables.append((counts+prior[None,:])/(counts.sum(axis=1,keepdims=True)+1))
    return tables


def print_quantiles(score):
    return np.quantile(score,[.5,.9,.95,.99,.999,1]).tolist()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=ROOT/"data/processed/shockfm_dataset_v2/pilot01")
    p.add_argument("--run-name",default="pilot01a_e30")
    p.add_argument("--checkpoint",choices=["best","last"],default="best")
    p.add_argument("--batch-size",type=int,default=512)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--verify-only",action="store_true")
    args=p.parse_args()
    if args.batch_size<1 or not args.run_name or not all(c.isalnum() or c in "_-" for c in args.run_name):
        p.error("Invalid batch size or run name")
    source=args.dataset
    schema=json.loads((source/"shockfm_schema.json").read_text(encoding="utf-8"))
    folder=source/"tokens_1s_v2"
    spec=json.loads((folder/"token_schema.json").read_text(encoding="utf-8"))
    if spec["resolution"]!="1s" or sha(source/"shockfm_schema.json")!=spec["source_schema_sha256"]:
        raise ValueError("Source schema mismatch")
    if sha(folder/"tokens.npy")!=spec["token_sha256"]:
        raise ValueError("Token hash mismatch")
    tokens=np.load(folder/"tokens.npy",allow_pickle=False)
    if list(tokens.shape)!=spec["shape"] or tokens.shape[1]!=20:
        raise ValueError("Invalid token tensor")
    groups=spec["groups"]
    tables=markov_tables(tokens,spec)
    if not args.verify_only:
        import torch
        import torch.nn.functional as F
        from shockfm_model import ShockFM,ShockFMConfig
        import shockfm_model
        device=torch.device(args.device)
        if device.type=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        model_dir=ROOT/"outputs/shockfm_training_v2"/args.run_name
        manifest=json.loads((model_dir/"run_config.json").read_text(encoding="utf-8"))
        if manifest["token_schema"]!=spec or sha(Path(shockfm_model.__file__))!=manifest["model_source_sha256"]:
            raise ValueError("Training tokenizer/model source mismatch")
        cp=model_dir/f"shockfm_{args.checkpoint}.pt"
        # Only load the locally generated checkpoint, using restricted weights loader.
        checkpoint=torch.load(cp,map_location="cpu",weights_only=True)
        if checkpoint["token_sha256"]!=spec["token_sha256"] or checkpoint["config"]!=manifest["config"]:
            raise ValueError("Checkpoint configuration mismatch")
        model=ShockFM(ShockFMConfig(**checkpoint["config"])).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        out=model_dir/f"dense_scores_{args.checkpoint}"
        if out.exists():
            raise FileExistsError(out)
    # Verify reconstructed regular samples for every train/val day prior to writing.
    day_specs=[]; offset=0
    for r in schema["per_day"]:
        n=r["windows"]
        if r["split"]=="test":
            offset+=n;continue
        day=r["day"]
        with np.load(source/f"bars_{day}.npz",allow_pickle=False) as f:
            bars=f["bars"];valid=f["valid"];close=f["close_us"]
        if np.any(np.diff(close)!=STEP) or (int(close[0])-STEP)%1_000_000:
            raise ValueError("Nonaligned source clock")
        starts=valid_starts(valid,schema["warmup_s"])
        regular=starts[starts%40==0]
        if len(regular)!=n:
            raise ValueError(f"{day}: regular sample count mismatch")
        for i in range(0,n,args.batch_size):
            z,_=window_tokens(bars,regular[i:i+args.batch_size],schema,spec)
            np.testing.assert_array_equal(z,tokens[offset+i:offset+min(i+args.batch_size,n)])
        day_specs.append({"day":day,"split":r["split"],"dense_windows":len(starts)})
        print(f"{day}: exact match for {n:,} original windows; {len(starts):,} dense windows",flush=True)
        offset+=n
    if args.verify_only:
        print("PASS: entire train/val original token tensors reproduced from dense source.")
        return
    out.mkdir(exist_ok=False)
    rows=[]; report=[]; checked=False
    for day_spec in day_specs:
        day=day_spec["day"];split=day_spec["split"]
        with np.load(source/f"bars_{day}.npz",allow_pickle=False) as f:
            bars=f["bars"];valid=f["valid"];close=f["close_us"]
        starts=valid_starts(valid,schema["warmup_s"])
        times=close[starts+79]
        surprises=[];markovs=[];hidden=[];states=[]
        for i in range(0,len(starts),args.batch_size):
            z,d=window_tokens(bars,starts[i:i+args.batch_size],schema,spec)
            t=torch.from_numpy(z.astype(np.int64)).to(device)
            inp={g:t[:,:-1,j] for j,g in enumerate(groups)}
            with torch.inference_mode():
                h=model.extract_last_hidden(inp)
                logits={g:model.heads[g](h) for g in groups}
                if not checked:
                    full=model(inp)
                    for g in groups:
                        torch.testing.assert_close(logits[g],full[g][:,-1,:],rtol=1e-4,atol=1e-5)
                    checked=True
                nn=torch.stack([F.cross_entropy(logits[g].float(),t[:,-1,j],reduction="none")
                                for j,g in enumerate(groups)],dim=1)
            surprises.append(nn.cpu().numpy())
            hidden.append(h.cpu().numpy().astype(np.float32))
            markovs.append(np.stack([-np.log(tables[j][z[:,-2,j],z[:,-1,j]])
                                     for j in range(len(groups))],axis=1))
            states.append(np.stack([d[f][:,-1] for f in ("price_last","ret_1","event_count",
                     "volume_sum","trade_event_count","spread","l1_obi","l1_bid_size","l1_ask_size")],axis=1))
        s=np.concatenate(surprises);m=np.concatenate(markovs);h=np.concatenate(hidden)
        state=np.concatenate(states); total=s.sum(axis=1);delta=(s-m).sum(axis=1)
        if not np.isfinite(s).all() or not np.isfinite(h).all():
            raise RuntimeError("Nonfinite output")
        np.savez(out/f"scores_{day}.npz",close_us=times,surprisal=s,markov_nll=m,
                 pre_event_hidden=h,state=state)
        report.append({**day_spec,"mean_nll":float(total.mean()),"markov_mean_nll":float(m.sum(axis=1).mean()),
                       "group_mean_nll":dict(zip(groups,s.mean(axis=0).astype(float).tolist())),
                       "total_quantiles_50_90_95_99_999_100":print_quantiles(total),
                       "excess_nll_quantiles_50_90_95_99_999_100":print_quantiles(delta)})
        # Exploratory peak list on validation only, no labels or post-event returns.
        if split=="val":
            for name,score in (("shockfm_sum",total),("shockfm_minus_markov",delta)):
                picked=[]
                for j in np.argsort(-score,kind="stable"):
                    if any(abs(int(times[j])-int(times[k]))<15_000_000 for k in picked):
                        continue
                    picked.append(j)
                    rows.append({"ranking":name,"rank":len(picked),"day":day,
                                 "close_ts_raw":str(np.datetime64(int(times[j]),"us")),
                                 "sum_nll":float(total[j]),"markov_sum_nll":float(m[j].sum()),
                                 "excess_nll":float(delta[j]),**{f"nll_{g}":float(s[j,k]) for k,g in enumerate(groups)},
                                 **dict(zip(("price_last","ret_1","event_count","volume_sum","trade_event_count",
                                             "spread","l1_obi","l1_bid_size","l1_ask_size"),state[j].tolist()))})
                    if len(picked)==30:break
        print(day,split,"windows",len(times),"mean",float(total.mean()),"Markov",float(m.sum(axis=1).mean()),flush=True)
    with (out/"validation_peaks.csv").open("w",newline="",encoding="utf-8") as f:
        if rows:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result={"version":"pilot01a-dense-causal-v1","groups":groups,
            "state_columns":["price_last","ret_1","event_count","volume_sum","trade_event_count",
                             "spread","l1_obi","l1_bid_size","l1_ask_size"],
            "checkpoint":str(cp),"checkpoint_sha256":sha(cp),"epoch":checkpoint["epoch"],
            "token_sha256":spec["token_sha256"],"script_sha256":sha(Path(__file__)),
            "timing":"time is close of observed target second; prediction/hidden uses previous 19 one-second bins only",
            "hidden":"pre-event context, not embedding of the observed target",
            "quantile_scope":"descriptive by day; train in-sample and validation used for checkpoint selection",
            "peak_separation_seconds":15,"peak_count_per_ranking_per_validation_day":30,
            "test_scored":False,"per_day":report}
    (out/"score_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("COMPLETE",out,"Send score_summary.json and validation_peaks.csv.")

if __name__=="__main__":
    main()
