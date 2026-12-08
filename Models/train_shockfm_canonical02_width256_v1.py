"""Canonical02 width-only experiment on the exact Canonical01 frozen corpus.
Separate output; seed 2026, 30 epochs, same optimizer and batch size.
No detector labels, test loss, holdout scoring or production edits.
Derived from exact Canonical01 trainer (SHA-256 checked before use).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def metrics(nll, correct, active):
    return {"nll":float(nll.mean()), "accuracy":float(correct.mean()),
            "active_nll":float(nll[active].mean()) if active.any() else None,
            "quiet_nll":float(nll[~active].mean()) if (~active).any() else None}


def baselines(tokens, mask, spec):
    """Train-calibrated unigram and first-order Markov predictors.
    For 250ms, condition both on target clock phase; 1s has one phase.
    Markov uses one unit of prior mass distributed as the smoothed unigram.
    Each group modeled separately, consistent with the Transformer heads.
    """
    a,b=spec["splits"]["train"]; c,d=spec["splits"]["val"]
    phases=4 if spec["resolution"]=="250ms" else 1
    positions=np.arange(1,tokens.shape[1])%phases
    valid_active=mask[c:d,1:]
    out={"unigram":{}, "markov":{}, "persistence_accuracy":{}}
    for i,g in enumerate(spec["groups"]):
        v=spec["group_vocab_sizes"][g]
        train=tokens[a:b,:,i]; val=tokens[c:d,:,i]
        nll={m:np.empty(val[:,1:].shape,float) for m in ("unigram","markov")}
        correct={m:np.empty(val[:,1:].shape,bool) for m in nll}
        for phase in range(phases):
            k=positions==phase
            x=train[:,:-1][:,k].ravel(); y=train[:,1:][:,k].ravel()
            vx=val[:,:-1][:,k]; vy=val[:,1:][:,k]
            prior=(np.bincount(y,minlength=v)+0.5)/(len(y)+0.5*v)
            mat=np.bincount(x.astype(np.int64)*v+y,minlength=v*v).reshape(v,v)
            denom=mat.sum(axis=1)+1
            prob=(mat[vx,vy]+prior[vy])/denom[vx]
            nll["unigram"][:,k]=-np.log(prior[vy])
            nll["markov"][:,k]=-np.log(prob)
            correct["unigram"][:,k]=vy==prior.argmax()
            correct["markov"][:,k]=vy==(mat+prior[None,:]).argmax(axis=1)[vx]
        for method in nll:
            out[method][g]=metrics(nll[method],correct[method],valid_active)
        out["persistence_accuracy"][g]=float(np.mean(val[:,1:]==val[:,:-1]))
    for method in ("unigram","markov"):
        out[method]["sum_group_nll"]=sum(out[method][g]["nll"] for g in spec["groups"])
    return out


def atomic_checkpoint(torch, obj, path):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resolution",choices=["1s","250ms"],required=True)
    p.add_argument("--verify-only",action="store_true")
    args=p.parse_args()
    import run_shockfm_canonical01_v1 as canonical
    plan=canonical.plan()
    canonical.verify_prepared(plan)
    args.dataset=canonical.dirs(args.resolution)
    args.run_name=f"canonical02_width256_{args.resolution}_e30_s2026"
    args.epochs=30; args.batch_size=64; args.lr=3e-4; args.seed=2026
    args.device="cuda"; args.no_amp=False; args.baseline_only=False
    original=Path(__file__).with_name("train_shockfm_v2.py")
    original_hash=canonical.sha(original)
    if original_hash!="942107af4537019f7eca72dbebc72d83a2b5b3791f7826224607f9b0f7046001":
        raise ValueError("Original trainer differs from the verified Canonical01 version")
    prior=canonical.read(ROOT/"outputs/shockfm_training_v2"/f"canonical01_{args.resolution}_e30_s2026"/"run_config.json")
    expected=plan["model_configs"][args.resolution]["config"]
    if prior["config"]!=expected or prior["train_script_sha256"]!=original_hash:
        raise ValueError("Original training configuration mismatch")
    if any(prior["args"][k]!=getattr(args,k) for k in ("epochs","batch_size","lr","seed","device","no_amp")):
        raise ValueError("Original optimization settings mismatch")
    out=ROOT/"outputs/shockfm_training_v2"/args.run_name
    if out.exists():raise FileExistsError(out)
    if args.epochs<1 or args.batch_size<1 or args.lr<=0:
        p.error("Invalid training arguments")
    if not args.run_name or not all(c.isalnum() or c in "_-" for c in args.run_name):
        p.error("Invalid run name")
    folder=args.dataset/f"tokens_{args.resolution}_v2"
    spec=json.loads((folder/"token_schema.json").read_text(encoding="utf-8"))
    if spec["resolution"]!=args.resolution:
        raise ValueError("Resolution mismatch")
    if hashlib.sha256((folder/"tokens.npy").read_bytes()).hexdigest()!=spec["token_sha256"]:
        raise ValueError("Token hash mismatch")
    if hashlib.sha256((args.dataset/"shockfm_schema.json").read_bytes()).hexdigest()!=spec["source_schema_sha256"]:
        raise ValueError("Source schema hash mismatch")
    if prior["token_schema"]!=spec:
        raise ValueError("Frozen token schema differs from Canonical01")
    tokens=np.load(folder/"tokens.npy",allow_pickle=False,mmap_mode="r")
    mask=np.load(folder/"active_mask.npy",allow_pickle=False,mmap_mode="r")
    groups=spec["groups"]; vocab=spec["group_vocab_sizes"]
    a,b=spec["splits"]["train"]; c,d=spec["splits"]["val"]; e,f=spec["splits"]["test"]
    if not (a==0<b==c<d==e<f==len(tokens)):
        raise ValueError("Invalid split")
    if list(tokens.shape)!=spec["shape"] or tokens.shape[2]!=len(groups) or mask.shape!=tokens.shape[:2] or mask.dtype!=bool:
        raise ValueError("Token/mask shape mismatch")
    for i,g in enumerate(groups):
        if tokens[:d,:,i].min()<0 or tokens[:d,:,i].max()>=vocab[g]:
            raise ValueError(f"Token outside vocabulary for {g}")
    base=baselines(tokens,mask,spec)
    print("VALIDATION BASELINES (nats per token, sum over groups):",flush=True)
    for method in ("unigram","markov"):
        print(method, json.dumps(base[method]), flush=True)
    if base!=prior["baselines"]:
        raise ValueError("Train/validation baseline changed from Canonical01")

    import torch
    import torch.nn.functional as F
    from torch.utils.data import TensorDataset, DataLoader
    from shockfm_model import ShockFM, ShockFMConfig  # unchanged original architecture
    import shockfm_model
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in this environment. Check PyTorch CUDA install or use --device cpu.")
    device=torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type=="cuda":
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    cfg=ShockFMConfig(group_vocab_sizes=vocab,groups=groups,seq_len=tokens.shape[1]-1,
                      d_model=256,n_layers=3,n_heads=8,d_ff=1024,dropout=.1)
    if cfg.__dict__!={**expected,"d_model":256,"n_heads":8,"d_ff":1024}:
        raise ValueError("Unexpected architecture change")
    model=ShockFM(cfg).to(device)
    n_params=sum(p.numel() for p in model.parameters())
    print("Width-256 preflight passed:",args.resolution,n_params,"parameters",flush=True)
    if args.verify_only:
        print("VERIFY COMPLETE: no training or output writes.",flush=True)
        return
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01,betas=(.9,.95))
    amp=device.type=="cuda" and not args.no_amp
    scaler=torch.cuda.amp.GradScaler(enabled=amp)
    def loader(lo,hi,shuffle):
        # Slice before tensor conversion; never load evaluation/test windows into a loader.
        ds=TensorDataset(torch.from_numpy(tokens[lo:hi].astype(np.int64)),
                         torch.from_numpy(mask[lo:hi].copy()))
        return DataLoader(ds,batch_size=args.batch_size,shuffle=shuffle,num_workers=0,
                          pin_memory=device.type=="cuda",generator=torch.Generator().manual_seed(args.seed))
    train_loader=loader(a,b,True); val_loader=loader(c,d,False)
    out=ROOT/"outputs/shockfm_training_v2"/args.run_name
    out.mkdir(parents=True,exist_ok=False)
    manifest={"config":cfg.__dict__,"args":{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
              "token_schema":spec,"device":str(device),"torch_version":str(torch.__version__),
              "gpu":torch.cuda.get_device_name(0) if device.type=="cuda" else None,
              "n_params":n_params,"amp":amp,"baselines":base,
              "model_source_sha256":hashlib.sha256(Path(shockfm_model.__file__).read_bytes()).hexdigest(),
              "train_script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "selection":"lowest validation sum group NLL; test not used",
              "parent_trainer_sha256":original_hash,
              "parent_run_config_sha256":canonical.sha(ROOT/"outputs/shockfm_training_v2"/f"canonical01_{args.resolution}_e30_s2026"/"run_config.json"),
              "canonical01_plan_sha256":canonical.sha(canonical.OUT/"canonical01_plan.json"),
              "prepared_manifest_sha256":canonical.sha(canonical.OUT/"prepared_manifest.json"),
              "experiment":"width/head-count/FF width scale; head dimension and depth unchanged"}
    (out/"run_config.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("Device",device,manifest["gpu"],"parameters",n_params,"train/val windows",b-a,d-c,flush=True)
    print("Output",out,flush=True)

    def epoch(dl,training):
        model.train(training)
        # [total loss, correct count, active loss, quiet loss] per group.
        sums=torch.zeros((len(groups),4),device=device,dtype=torch.float64)
        n=na=nq=0
        begun=time.perf_counter()
        for j,(z,m) in enumerate(dl,1):
            z=z.to(device,non_blocking=True); m=m[:,1:].to(device,non_blocking=True)
            inp={g:z[:,:-1,i] for i,g in enumerate(groups)}
            target={g:z[:,1:,i] for i,g in enumerate(groups)}
            if training:
                opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                with torch.cuda.amp.autocast(enabled=amp):
                    pred=model(inp)
                    losses=[F.cross_entropy(pred[g].reshape(-1,vocab[g]),target[g].reshape(-1),
                                             reduction="none").reshape_as(m) for g in groups]
                    loss=sum(l.mean() for l in losses)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss")
                if training:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    scaler.step(opt);scaler.update()
            with torch.no_grad():
                for i,g in enumerate(groups):
                    l=losses[i].detach().float()
                    sums[i,0]+=l.sum(dtype=torch.float64)
                    sums[i,1]+=(pred[g].argmax(dim=-1)==target[g]).sum()
                    sums[i,2]+=(l*m).sum(dtype=torch.float64)
                    sums[i,3]+=(l*~m).sum(dtype=torch.float64)
                n+=m.numel(); na+=int(m.sum().item()); nq+=m.numel()-int(m.sum().item())
            if training and (j%20==0 or j==len(dl)):
                print(f"  {j:4}/{len(dl)} train_sum_nll={float(sums[:,0].sum().item())/n:.4f}",flush=True)
        if device.type=="cuda":
            torch.cuda.synchronize()
        elapsed=time.perf_counter()-begun
        sums=sums.cpu().numpy()
        result={g:{"nll":float(sums[i,0]/n),"accuracy":float(sums[i,1]/n),
                   "active_nll":float(sums[i,2]/na) if na else None,
                   "quiet_nll":float(sums[i,3]/nq) if nq else None} for i,g in enumerate(groups)}
        result.update(sum_group_nll=float(sums[:,0].sum()/n),positions=n,active_positions=na,
                      seconds=elapsed,positions_per_second=n/elapsed)
        return result

    best=float("inf")
    for ep in range(1,args.epochs+1):
        print(f"Epoch {ep}/{args.epochs}",flush=True)
        tr=epoch(train_loader,True);va=epoch(val_loader,False)
        improved=va["sum_group_nll"]<best
        if improved: best=va["sum_group_nll"]
        log={"epoch":ep,"train":tr,"val":va,"best_val_sum_nll":best}
        with (out/"training_log.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(log)+"\n")
        ckpt={"model_state_dict":model.state_dict(),"optimizer_state_dict":opt.state_dict(),
              "scaler_state_dict":scaler.state_dict(),"config":cfg.__dict__,
              "epoch":ep,"best_val_sum_nll":best,"token_sha256":spec["token_sha256"],
              "token_schema":spec}
        atomic_checkpoint(torch,ckpt,out/"shockfm_last.pt")
        if improved: atomic_checkpoint(torch,ckpt,out/"shockfm_best.pt")
        print(f"  train {tr['sum_group_nll']:.5f} | val {va['sum_group_nll']:.5f} | "
              f"Markov {base['markov']['sum_group_nll']:.5f} | "
              f"train {tr['seconds']:.1f}s | val {va['seconds']:.1f}s | best={improved}",flush=True)
        for g in groups:
            print(f"  {g:20s} val={va[g]['nll']:.4f} markov={base['markov'][g]['nll']:.4f} "
                  f"acc={va[g]['accuracy']:.3f}",flush=True)
    print("COMPLETE; send run_config.json and training_log.jsonl. Test split not evaluated.",flush=True)


if __name__=="__main__":
    main()
