"""Exploratory paired latent regime study on development data only.
Training-only scaling/PCA/kmeans. No outcome used in clustering. Both latent
resolutions and a raw-history control use identical timestamps and 19s context.
Outputs descriptive regime profiles, stability and novelty comparisons.
Requires numpy, scikit-learn, threadpoolctl. No model retraining.
"""
from __future__ import annotations
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
os.environ.setdefault("OMP_NUM_THREADS","2")
import argparse,json,csv,hashlib
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent.parent

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def read_day(a,b,day):
    with np.load(a/f"scores_{day}.npz",allow_pickle=False) as f,np.load(b/f"scores_{day}.npz",allow_pickle=False) as g:
        t=f["close_us"];x=f["state"];h1=f["pre_event_hidden"];h2=g["pre_event_hidden"]
        np.testing.assert_array_equal(t,g["close_us"]);np.testing.assert_array_equal(x,g["state"])
    j=np.arange(19,len(t)-19)
    j=j[(t[j+19]-t[j-19])==38_000_000]
    hist=x[j[:,None]+np.arange(-19,0)]
    raw0=np.stack((hist[:,:,1],abs(hist[:,:,1]),np.log1p(hist[:,:,2]),np.log1p(hist[:,:,3]),
        np.log1p(hist[:,:,4]),hist[:,:,5],hist[:,:,6],np.log1p(hist[:,:,7]),np.log1p(hist[:,:,8])),axis=2)
    raw0[:,0,:2]=0
    raw=np.column_stack((raw0.reshape(len(j),-1),raw0.mean(1),raw0.std(1),raw0[:,-3:].mean(1),hist[:,-1,0]-hist[:,0,0]))
    future=x[j[:,None]+np.arange(20),0]-hist[:,-1,0,None]
    excursion=np.max(abs(future),axis=1)
    signed_past=hist[:,-1,0]-hist[:,0,0]
    # Context only: profiles characterizing information used to assign a regime.
    prof=np.column_stack((hist[:,:,2].mean(1),hist[:,:,3].mean(1),abs(hist[:,1:,1]).mean(1),
          signed_past,hist[:,:,5].mean(1),hist[:,:,6].mean(1),
          abs(hist[:,:,6]).mean(1),(hist[:,:,7]+hist[:,:,8]).mean(1),
          hist[:,-1,7]+hist[:,-1,8]-hist[:,0,7]-hist[:,0,8],
          excursion, future[:,-1], signed_past*future[:,-1],
          abs(future[:,-1])/np.maximum(excursion,1e-12)))
    names=["past_message_mean","past_volume_mean","past_abs_return_mean","past_displacement","past_spread_mean",
           "past_signed_obi_mean","past_abs_obi_mean","past_depth_mean","past_depth_change",
           "future_excursion","future_signed_return","past_times_future_displacement","future_directional_efficiency"]
    return {"raw_history":raw.astype(np.float32),"latent_1s":h1[j],"latent_250ms":h2[j]},prof,names,t[j]-1_000_000

def fit(x,k,dim,seed):
    scaler=StandardScaler().fit(x);z=scaler.transform(x)
    pca=PCA(n_components=dim,svd_solver="randomized",random_state=seed).fit(z)
    z=pca.transform(z)
    km=KMeans(n_clusters=k,random_state=seed,n_init=10).fit(z)
    km2=KMeans(n_clusters=k,random_state=seed+1,n_init=10).fit(z)
    return scaler,pca,km,km2

def assign(m,x):
    sc,pca,km,km2=m;z=pca.transform(sc.transform(x))
    d=km.transform(z);labels=d.argmin(1);dist=d[np.arange(len(d)),labels]
    return labels,dist,km2.predict(z)

def js(p,q):
    p=p/p.sum();q=q/q.sum();m=(p+q)/2
    f=lambda a:np.sum(a[a>0]*np.log(a[a>0]/m[a>0]))
    return float((f(p)+f(q))/2)

def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument("--one-dir",type=Path,default=ROOT/"outputs/shockfm_training_v2/pilot02_e30/dense_scores_best")
    pa.add_argument("--quarter-dir",type=Path,default=ROOT/"outputs/shockfm_training_v2/pilot02b_250ms_e30/dense_scores_best_1s_aligned")
    pa.add_argument("--out",type=Path,default=ROOT/"outputs/shockfm_latent_regimes_v1")
    a=pa.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    s1=json.loads((a.one_dir/"score_summary.json").read_text());s2=json.loads((a.quarter_dir/"score_summary.json").read_text())
    assert not s1["test_scored"] and not s2["test_scored"]
    assert s2["reference_score_summary_sha256"]==digest(a.one_dir/"score_summary.json")
    assert [(r["day"],r["split"]) for r in s1["per_day"]]==[(r["day"],r["split"]) for r in s2["per_day"]]
    train=[r["day"] for r in s1["per_day"] if r["split"]=="train"]
    val=[r["day"] for r in s1["per_day"] if r["split"]=="val"]
    keys=["raw_history","latent_1s","latent_250ms"];k=8;dim=16;seed=2026
    sample={key:[] for key in keys}
    for day in train:
        d,_,_,_=read_day(a.one_dir,a.quarter_dir,day)
        for key in keys:sample[key].append(d[key][::10])
    models={key:fit(np.concatenate(sample[key]),k,dim,seed) for key in keys}
    # Use all train timestamps for descriptive profiles/calibration, not fit.
    summaries={key:{"pca_explained_variance_16":float(models[key][1].explained_variance_ratio_.sum()),
        "train_counts":np.zeros(k,int),"train_sums":None,"train_dist":[],"train_labels":[]} for key in keys}
    for day in train:
        d,prof,names,t=read_day(a.one_dir,a.quarter_dir,day)
        for key in keys:
            l,dist,alt=assign(models[key],d[key]);s=summaries[key]
            cnt=np.bincount(l,minlength=k);s["train_counts"]+=cnt
            sums=np.stack([prof[l==i].sum(0) for i in range(k)])
            s["train_sums"]=sums if s["train_sums"] is None else s["train_sums"]+sums
            s["train_dist"].append(dist);s["train_labels"].append(l)
    rows=[];reports=[];pairs=[]
    for key in keys:
        s=summaries[key];s["train_means"]=s["train_sums"]/s["train_counts"][:,None]
        s["novelty_train99"]=float(np.quantile(np.concatenate(s["train_dist"]),.99))
    for day in val:
        d,prof,names,t=read_day(a.one_dir,a.quarter_dir,day);labels={};y=prof[:,names.index("future_excursion")]
        for key in keys:
            l,dist,alt=assign(models[key],d[key]);labels[key]=l;s=summaries[key]
            cnt=np.bincount(l,minlength=k)
            prediction=s["train_means"][l,names.index("future_excursion")]
            top=np.argsort(-dist,kind="stable")[:len(y)//100]
            reports.append({"day":day,"representation":key,"n":len(y),
                  "train_to_val_occupancy_js_nats":js(s["train_counts"],cnt),
                  "alternate_seed_ari":float(adjusted_rand_score(l,alt)),
                  "min_cluster_count":int(cnt.min()),"max_cluster_count":int(cnt.max()),
                  "cluster_mean_forecast_r2":float(1-((y-prediction)**2).sum()/((y-y.mean())**2).sum()),
                  "unconditional_mean_future_excursion":float(y.mean()),
                  "novelty_top1_future_excursion":float(y[top].mean()),
                  "novelty_train99_exceedance_fraction":float(np.mean(dist>s["novelty_train99"]))})
            for i in range(k):
                mask=l==i;vals=prof[mask].mean(0) if mask.any() else np.full(len(names),np.nan)
                rows.append({"day":day,"representation":key,"cluster":i,"n":int(cnt[i]),"share":float(cnt[i]/len(l)),
                   **{name:float(v) if np.isfinite(v) else None for name,v in zip(names,vals)}})
        for i,key in enumerate(keys):
            for key2 in keys[i+1:]:
                pairs.append({"day":day,"a":key,"b":key2,"ari":float(adjusted_rand_score(labels[key],labels[key2]))})
    info={"scope":"development exploratory; overlapping timestamps, two validation dates; not independent test; clusters not shock mechanisms by themselves",
          "train_sample_stride_seconds":10,"train_fit_count":len(np.concatenate(sample[keys[0]])),
          "cluster_count":k,"pca_dimensions":dim,"seed":seed,"fit":"train-only StandardScaler, randomized PCA, unwhitened Euclidean KMeans, 10 restarts",
          "forecast_timing":"context ends at previous second; next 20 second closes used for outcome; no current/future info in clustering",
          "raw_control":"199-dimensional raw history control; not all original token inputs",
          "training":{},"validation":reports,"cross_representation_ari":pairs,
          "score_summary_sha256":{"one":digest(a.one_dir/"score_summary.json"),"quarter":digest(a.quarter_dir/"score_summary.json")}}
    for key in keys:
        s=summaries[key];info["training"][key]={"pca_explained_variance_16":s["pca_explained_variance_16"],
            "train_counts":s["train_counts"].tolist(),"novelty_train99":s["novelty_train99"]}
        for i in range(k):
            vals=s["train_means"][i];rows.append({"day":"train_pooled","representation":key,"cluster":i,"n":int(s["train_counts"][i]),
                "share":float(s["train_counts"][i]/s["train_counts"].sum()),**dict(zip(names,map(float,vals)))})
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"regime_summary.json").write_text(json.dumps(info,indent=2))
    with (a.out/"regime_profiles.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps(info,indent=2))
if __name__=="__main__":
    with threadpool_limits(limits=2):main()
