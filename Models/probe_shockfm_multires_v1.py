"""Paired frozen multi-resolution ridge probe. Development-only, no test dates.
Uses identical 19-second raw control as prior probe. Fixed ridge penalty .01.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from analyze_shockfm_latent_regimes_v1 import read_day,digest
ROOT=Path(__file__).resolve().parent.parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--one-dir",type=Path,default=ROOT/"outputs/shockfm_training_v2/pilot02_e30/dense_scores_best")
    p.add_argument("--quarter-dir",type=Path,default=ROOT/"outputs/shockfm_training_v2/pilot02b_250ms_e30/dense_scores_best_1s_aligned")
    p.add_argument("--out",type=Path,default=ROOT/"outputs/shockfm_multires_probe_v1.json")
    a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    s1=json.loads((a.one_dir/"score_summary.json").read_text());s2=json.loads((a.quarter_dir/"score_summary.json").read_text())
    assert not s1["test_scored"] and not s2["test_scored"]
    assert s2["reference_score_summary_sha256"]==digest(a.one_dir/"score_summary.json")
    assert [(r["day"],r["split"]) for r in s1["per_day"]]==[(r["day"],r["split"]) for r in s2["per_day"]]
    train=[r["day"] for r in s1["per_day"] if r["split"]=="train"]
    val=[r["day"] for r in s1["per_day"] if r["split"]=="val"]
    keys=["raw_history","latent_1s","latent_250ms"]
    def load(day):
        d,prof,names,_=read_day(a.one_dir,a.quarter_dir,day)
        x=np.column_stack([d[k] for k in keys]).astype(float)
        y=prof[:,names.index("future_excursion")]
        return x,y
    totals=None
    for day in train:
        x,y=load(day);z=np.log1p(y)
        t=(len(z),x.sum(0),x.T@x,x.T@z,z.sum())
        totals=t if totals is None else tuple(i+j for i,j in zip(totals,t))
    n,sx,xx,xy,sy=totals;mu=sx/n;my=sy/n;cov=xx/n-np.outer(mu,mu)
    sd=np.sqrt(np.maximum(cov.diagonal(),0));sd[sd<1e-10]=1
    cov=cov/sd[:,None]/sd[None,:];rhs=(xy/n-mu*my)/sd
    idx0=np.arange(199);idx1=np.arange(199,327);idx2=np.arange(327,455)
    inds={"raw":idx0,"latent_1s":idx1,"latent_250ms":idx2,"both_latents":np.r_[idx1,idx2],
          "raw_plus_1s":np.r_[idx0,idx1],"raw_plus_250ms":np.r_[idx0,idx2],"raw_plus_both":np.r_[idx0,idx1,idx2]}
    models={k:np.linalg.solve(cov[np.ix_(i,i)]+.01*np.eye(len(i)),rhs[i]) for k,i in inds.items()}
    reports=[]
    for day in val:
        x,y=load(day);z=np.log1p(y);x=(x-mu)/sd;results={}
        for k,i in inds.items():
            pred=x[:,i]@models[k]+my;e=z-pred;top=np.argsort(-pred,kind="stable")[:len(z)//100]
            results[k]={"log_rmse":float(np.sqrt(np.mean(e**2))),"log_r2":float(1-(e@e)/np.sum((z-z.mean())**2)),
                "top1_mean_excursion":float(y[top].mean()),"dimensions":len(i)}
        reports.append({"day":day,"n":len(z),"models":results})
    result={"scope":"exploratory; frozen representations, training-only fit, development validation; no test",
        "raw_control":"19s raw history; not all original tokenizer inputs; float32 raw features then float64 regression",
        "ridge_penalty":.01,"train_n":int(n),"validation":reports,
        "source_hashes":{"one":digest(a.one_dir/"score_summary.json"),"quarter":digest(a.quarter_dir/"score_summary.json")}}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    with threadpool_limits(limits=2):main()
