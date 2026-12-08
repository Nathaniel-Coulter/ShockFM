"""Phase-aligned 250ms ShockFM scoring on the SAME one-second grid as Pilot02A.
Each 20s window starts on a whole second, matching training positional phase.
Score last four quarters separately and sum over the target second.
The stored hidden vector is before the entire target second.
Only train and validation dates, no detector, no test scores, no retraining.
"""
from __future__ import annotations
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from fit_shockfm_tokenizer_v3 import regrid,encode

ROOT=Path(__file__).resolve().parent.parent

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def window_tokens(bars,starts,schema,spec):
    x=bars[starts[:,None]+np.arange(80)].copy()
    ix={f:i for i,f in enumerate(schema["sequence_features"])}
    x[:,0,ix["ret_1"]]=x[:,0,ix["abs_ret_1"]]=0
    px=x[:,:,ix["price_last"]];x[:,:,ix["ret_from_start"]]=px-px[:,:1]
    d=regrid(x.astype(np.float32),schema["sequence_features"],False)
    zs=[]
    for g in spec["groups"]:
        z=np.zeros((len(starts),80),np.int32)
        for f in spec["group_features"][g]:
            fs=spec["feature_specs"][f];z=z*fs["base"]+encode(d[f],fs)
        zs.append(z)
    return np.stack(zs,axis=-1)

def valid_starts(valid,warmup):
    first=int(np.ceil(warmup/10))*40
    starts=np.arange(first,len(valid)-79,4,dtype=np.int64)
    bad=np.r_[0,np.cumsum(~valid)]
    return starts[(bad[starts+80]-bad[starts])==0]

def markov_tables(tokens,spec):
    """Exactly the phase-conditioned smoothing used by train_shockfm_v2."""
    a,b=spec["splits"]["train"];positions=np.arange(1,80)%4
    tables=[]
    for j,g in enumerate(spec["groups"]):
        v=spec["group_vocab_sizes"][g];tr=tokens[a:b,:,j]
        group=[]
        for phase in range(4):
            mask=positions==phase;x=tr[:,:-1][:,mask].ravel();y=tr[:,1:][:,mask].ravel()
            prior=(np.bincount(y,minlength=v)+.5)/(len(y)+.5*v)
            mat=np.bincount(x.astype(np.int64)*v+y,minlength=v*v).reshape(v,v)
            group.append((mat+prior[None,:])/(mat.sum(axis=1,keepdims=True)+1))
        tables.append(group)
    return tables

def markov_last4(z,tables):
    # Target tokens 76,77,78,79. Phase is target token index mod 4.
    return np.stack([np.stack([-np.log(tables[g][p][z[:,75+p,g],z[:,76+p,g]])
                       for g in range(z.shape[2])],axis=1) for p in range(4)],axis=1)

def verify_baseline(tokens,spec,tables,manifest):
    a,b=spec["splits"]["val"];ts=tokens[a:b]; sums=np.zeros(len(tables))
    for g in range(len(tables)):
        for phase in range(4):
            mask=np.arange(1,80)%4==phase
            sums[g]+=(-np.log(tables[g][phase][ts[:,:-1,g][:,mask],ts[:,1:,g][:,mask]])).sum()
    actual=sums/(len(ts)*79)
    expected=[manifest["baselines"]["markov"][g]["nll"] for g in spec["groups"]]
    np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-10)
    print("PASS: all phase-conditioned Markov validation losses match training baseline.",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=ROOT/"data/processed/shockfm_dataset_v2/pilot02")
    p.add_argument("--run-name",default="pilot02b_250ms_e30")
    p.add_argument("--reference-run",default="pilot02_e30")
    p.add_argument("--reference-score-dir",type=Path)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--verify-only",action="store_true")
    args=p.parse_args()
    if args.batch_size<1 or any(not n or not all(c.isalnum() or c in "_-" for c in n) for n in (args.run_name,args.reference_run)):
        p.error("Invalid run name or batch size")
    source=args.dataset;schema=json.loads((source/"shockfm_schema.json").read_text(encoding="utf-8"))
    if (schema["step_ms"],schema["seq_len"],schema["lookback_s"],schema["stride_s"])!=(250,80,20,10):
        raise ValueError("Expected native 250ms 20s windows at 10s training stride")
    folder=source/"tokens_250ms_v2";spec=json.loads((folder/"token_schema.json").read_text(encoding="utf-8"))
    if spec["resolution"]!="250ms" or sha(source/"shockfm_schema.json")!=spec["source_schema_sha256"] or sha(folder/"tokens.npy")!=spec["token_sha256"]:
        raise ValueError("Source/token provenance mismatch")
    tokens=np.load(folder/"tokens.npy",allow_pickle=False)
    groups=spec["groups"]
    if list(tokens.shape)!=spec["shape"] or tokens.shape[1:]!=(80,len(groups)) or spec["splits"]!=schema["splits"]:
        raise ValueError("Token shape/split mismatch")
    # Reconstruct every regular training/validation window before inference.
    days=[];offset=0
    for r in schema["per_day"]:
        n=r["windows"];day=r["day"]
        if r["split"]=="test":offset+=n;continue
        if r["split"] not in ("train","val"):raise ValueError("Unexpected split")
        with np.load(source/f"bars_{day}.npz",allow_pickle=False) as a:
            bars=a["bars"];valid=a["valid"];close=a["close_us"]
        if np.any(np.diff(close)!=250_000) or (int(close[0])-250_000)%1_000_000:
            raise ValueError("Nonaligned clock")
        starts=valid_starts(valid,schema["warmup_s"]);regular=starts[starts%40==0]
        if len(regular)!=n:raise ValueError("Regular window count mismatch")
        for i in range(0,n,args.batch_size):
            z=window_tokens(bars,regular[i:i+args.batch_size],schema,spec)
            np.testing.assert_array_equal(z,tokens[offset+i:offset+min(i+args.batch_size,n)])
        days.append({"day":day,"split":r["split"],"dense_windows":len(starts)})
        offset+=n
        print(day,"exact token match",n,"whole-second windows",len(starts),flush=True)
    if offset!=len(tokens):raise ValueError("Source total mismatch")
    tables=markov_tables(tokens,spec)
    # Verify last-four phase indexing also on actual regular validation samples.
    aa,bb=spec["splits"]["val"]
    m=markov_last4(tokens[aa:min(aa+128,bb)],tables)
    assert m.shape==(min(128,bb-aa),4,len(groups)) and np.isfinite(m).all()
    if args.verify_only:
        print("PASS: train/validation tokens and last-four phase indexing.");return
    import torch
    import torch.nn.functional as F
    from shockfm_model import ShockFM,ShockFMConfig
    import shockfm_model
    model_dir=ROOT/"outputs/shockfm_training_v2"/args.run_name
    manifest=json.loads((model_dir/"run_config.json").read_text(encoding="utf-8"))
    if manifest["token_schema"]!=spec or sha(Path(shockfm_model.__file__))!=manifest["model_source_sha256"]:
        raise ValueError("Training provenance mismatch")
    verify_baseline(tokens,spec,tables,manifest)
    cp=model_dir/"shockfm_best.pt"; ck=torch.load(cp,map_location="cpu",weights_only=True)
    if ck["config"]!=manifest["config"] or ck["token_sha256"]!=spec["token_sha256"] or ck["config"]["seq_len"]!=79:
        raise ValueError("Checkpoint provenance mismatch")
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    model=ShockFM(ShockFMConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model_state_dict"]);model.eval()
    ref_dir=args.reference_score_dir or ROOT/"outputs/shockfm_training_v2"/args.reference_run/"dense_scores_best"
    ref=json.loads((ref_dir/"score_summary.json").read_text(encoding="utf-8"))
    if ref["test_scored"] or ref["groups"]!=groups or [(r["day"],r["split"]) for r in ref["per_day"]]!=[(r["day"],r["split"]) for r in days]:
        raise ValueError("Reference score universe mismatch")
    out=model_dir/"dense_scores_best_1s_aligned"
    out.mkdir(exist_ok=False)
    # final_norm is immediately upstream of the output heads. Index 75 predicts
    # target 76, i.e. the first quarter of the target second. Hook avoids a second forward.
    captured=[]
    hook=model.final_norm.register_forward_hook(lambda mod,inp,output:captured.append(output[:,75,:].detach()))
    checked=False;reports=[];rows=[]
    for r in days:
        day=r["day"]
        with np.load(source/f"bars_{day}.npz",allow_pickle=False) as a:
            bars=a["bars"];valid=a["valid"];close=a["close_us"]
        starts=valid_starts(valid,schema["warmup_s"]);times=close[starts+79]
        with np.load(ref_dir/f"scores_{day}.npz",allow_pickle=False) as a:
            rt=a["close_us"];state=a["state"]
        # Fail rather than quietly compare non-identical time universes.
        np.testing.assert_array_equal(times,rt,err_msg=f"{day} one-second timestamps")
        ix={f:i for i,f in enumerate(schema["sequence_features"])}
        np.testing.assert_array_equal(bars[starts+79,ix["price_last"]].astype(np.float32),state[:,0])
        # Also verify summed activity counts and final depth/spread against 1s reference.
        quarter=bars[starts[:,None]+np.arange(76,80)]
        for col,f in ((2,"event_count"),(3,"volume_sum"),(4,"trade_event_count")):
            np.testing.assert_array_equal(quarter[:,:,ix[f]].sum(1),state[:,col])
        for col,f in ((5,"spread"),(6,"l1_obi"),(7,"l1_bid_size"),(8,"l1_ask_size")):
            np.testing.assert_allclose(quarter[:,-1,ix[f]],state[:,col],rtol=1e-6,atol=1e-7)
        nn=[];mm=[];hh=[]
        for i in range(0,len(starts),args.batch_size):
            z=window_tokens(bars,starts[i:i+args.batch_size],schema,spec)
            t=torch.from_numpy(z.astype(np.int64)).to(device); inp={g:t[:,:-1,j] for j,g in enumerate(groups)}
            with torch.inference_mode():
                captured.clear();logits=model(inp);h=captured.pop()
                if not checked:
                    # Confirm prefix-only extraction agrees with the full causal pass.
                    hp=model.extract_last_hidden({g:inp[g][:,:76] for g in groups})
                    torch.testing.assert_close(h,hp,rtol=1e-4,atol=1e-5)
                    for g in groups:torch.testing.assert_close(model.heads[g](h),logits[g][:,75],rtol=1e-4,atol=1e-5)
                    captured.clear();checked=True
                    print("PASS: pre-second latent prefix and logits agree.",flush=True)
                losses=torch.stack([F.cross_entropy(logits[g][:,-4:,:].float().reshape(-1,logits[g].shape[-1]),
                          t[:,-4:,j].reshape(-1),reduction="none").reshape(len(z),4)
                          for j,g in enumerate(groups)],dim=2)
            nn.append(losses.cpu().numpy());hh.append(h.cpu().numpy().astype(np.float32));mm.append(markov_last4(z,tables))
            if (i//args.batch_size+1)%100==0:print(day,i+len(z),"/",len(starts),flush=True)
        s4=np.concatenate(nn);m4=np.concatenate(mm);h=np.concatenate(hh)
        s=s4.sum(1);m=m4.sum(1)
        if not all(np.isfinite(a).all() for a in (s,m,h)):raise ValueError("Nonfinite outputs")
        np.savez(out/f"scores_{day}.npz",close_us=times,surprisal=s,markov_nll=m,pre_event_hidden=h,state=state,
                 quarter_surprisal=s4,quarter_markov_nll=m4)
        reports.append({**r,"mean_nll":float(s.sum(1).mean()),"markov_mean_nll":float(m.sum(1).mean()),
            "mean_nll_per_quarter":float(s.sum(1).mean()/4),"markov_mean_nll_per_quarter":float(m.sum(1).mean()/4),
            "per_phase_mean_nll":s4.sum(2).mean(0).astype(float).tolist(),
            "per_phase_markov_mean_nll":m4.sum(2).mean(0).tolist(),"group_mean_nll":dict(zip(groups,s.mean(0).astype(float).tolist()))})
        if r["split"]=="val":
            for name,score in (("shockfm_sum",s.sum(1)),("shockfm_minus_markov",(s-m).sum(1))):
                picked=[]
                for j in np.argsort(-score,kind="stable"):
                    if any(abs(int(times[j])-int(times[k]))<15_000_000 for k in picked):continue
                    picked.append(j);rows.append({"day":day,"ranking":name,"rank":len(picked),"close_ts_raw":str(np.datetime64(int(times[j]),"us")),"score":float(score[j]),"sum_nll":float(s[j].sum()),"markov_sum_nll":float(m[j].sum())})
                    if len(picked)==30:break
        print(day,r["split"],"per-quarter NLL",reports[-1]["mean_nll_per_quarter"],"Markov",reports[-1]["markov_mean_nll_per_quarter"],flush=True)
    hook.remove()
    with (out/"validation_peaks.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result={"version":"pilot-250ms-phase-aligned-v4","groups":groups,"state_columns":ref["state_columns"],"checkpoint":str(cp),
        "checkpoint_sha256":sha(cp),"epoch":ck["epoch"],"token_sha256":spec["token_sha256"],"script_sha256":sha(Path(__file__)),
        "reference_score_summary_sha256":sha(ref_dir/"score_summary.json"),"step_ms":1000,"source_step_ms":250,
        "timing":"whole-second target close; four causal next-quarter losses summed; initial hidden before all target quarters",
        "hidden":"position 75, observed context 19 seconds; no target-second data in hidden",
        "test_scored":False,"per_day":reports}
    (out/"score_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("COMPLETE",out,"Send score_summary.json, validation_peaks.csv, analysis/probe outputs.",flush=True)
if __name__=="__main__":main()
