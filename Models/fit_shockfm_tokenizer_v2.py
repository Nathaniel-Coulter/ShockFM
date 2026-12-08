"""ShockFM detector-independent pilot: train-only, zero-aware group tokenization.
Run from the project venv; place in futures_research/src. Requires NumPy only.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GROUPS = {
    "price_activity": ["ret_1", "ret_from_start", "abs_ret_1", "bar_range"],
    "event_intensity": ["event_count", "volume_sum", "avg_size", "trade_event_count"],
    "flow": ["buy_count", "sell_count", "side_imbalance"],
    "book_activity": ["bid_event_count", "ask_event_count", "book_event_count"],
    "spread_microprice": ["spread", "mid_rel", "microprice_offset"],
    "l1_depth": ["l1_bid_size", "l1_ask_size", "l1_obi"],
}
SIGNED = {"ret_1", "ret_from_start", "side_imbalance", "mid_rel", "microprice_offset", "l1_obi"}
BINS = {f: 4 for fs in GROUPS.values() for f in fs}
BINS.update(mid_rel=3, microprice_offset=4, l1_bid_size=8, l1_ask_size=8, l1_obi=4)


def regrid(x, features, seconds):
    """Only valid for the measured first-quarter-second concentration.
    No unseen messages are inferred; all windows must begin on whole seconds.
    In 1s mode, counts are summed, quote/trade state is last, and range is
    exactly the first-quarter range because subsequent quarters have no trades.
    """
    ix = {f: i for i, f in enumerate(features)}
    if x.shape[1:] != (80, len(features)):
        raise ValueError(f"Unexpected input shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite sequences")
    # 250ms control retains original channels, except relative quote price below.
    if not seconds:
        b = x.astype(np.float64)
    else:
        q = x.reshape(len(x), 20, 4, len(features))
        counts = ["event_count", "volume_sum", "buy_count", "sell_count",
                  "bid_event_count", "ask_event_count", "book_event_count", "trade_event_count"]
        if np.any(q[:, :, 1:, ix["event_count"]] != 0):
            raise ValueError("Subsecond activity outside phase zero! Do not collapse using this pilot method.")
        if any(np.any(q[:, :, 1:, ix[f]] != 0) for f in counts+["bar_range"]):
            raise ValueError("Unexpected nonzero activity in inactive quarters")
        states = ["price_last", "best_bid", "best_ask", "spread", "mid", "microprice",
                  "l1_bid_size", "l1_ask_size", "l1_obi"]
        if any(np.any(q[:, :, :, ix[f]] != q[:, :, :1, ix[f]]) for f in states):
            raise ValueError("State changed in an inactive quarter")
        b = q[:, :, -1, :].astype(np.float64)
        for f in counts:
            b[:, :, ix[f]] = q[:, :, :, ix[f]].sum(axis=2, dtype=np.float64)
        b[:, :, ix["bar_range"]] = q[:, :, 0, ix["bar_range"]]
        vol, nt = b[:, :, ix["volume_sum"]], b[:, :, ix["trade_event_count"]]
        b[:, :, ix["avg_size"]] = np.divide(vol, nt, out=np.zeros_like(vol), where=nt>0)
        buys, sells = b[:, :, ix["buy_count"]], b[:, :, ix["sell_count"]]
        b[:, :, ix["side_imbalance"]] = np.divide(buys-sells, buys+sells, out=np.zeros_like(buys), where=buys+sells>0)
        px = b[:, :, ix["price_last"]]
        ret = np.diff(px, axis=1, prepend=px[:, :1])
        b[:, :, ix["ret_1"]] = ret
        b[:, :, ix["abs_ret_1"]] = np.abs(ret)
        b[:, :, ix["ret_from_start"]] = px-px[:, :1]
    d = {f: b[:, :, ix[f]] for f in features}
    d["mid_rel"] = d["mid"]-d["mid"][:, :1]
    # Compute from quote sizes/prices rather than subtract two rounded float32 prices.
    # Equal to (microprice-mid), in price points.
    d["microprice_offset"] = 0.5*d["spread"]*d["l1_obi"]
    return d


def edges(z, n):
    """Interior quantiles on strictly positive magnitudes. Preserve observed
    minimum as a split when it has mass; omit maximum and duplicate cuts."""
    z = z[z>0]
    if not z.size:
        return []
    q = np.unique(np.quantile(z, np.arange(1, n)/n))
    return q[q<z.max()].tolist()


def calibrate(z, signed, n):
    if not signed and (z<0).any():
        raise ValueError("Negative value in nonnegative feature")
    pos = edges(z[z>0], n)
    neg = edges(-z[z<0], n) if signed else []
    # Zero is distinct; reserve at least one bin for each allowed sign.
    return {"signed": signed, "positive_edges": pos, "negative_edges": neg,
            "base": 1+len(pos)+1+(len(neg)+1 if signed else 0)}


def encode(z, spec):
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite tokenizer feature")
    result = np.zeros(z.shape, dtype=np.int32)
    pos, neg = z>0, z<0
    result[pos] = 1+np.searchsorted(spec["positive_edges"], z[pos], side="left")
    if neg.any():
        if not spec["signed"]:
            raise ValueError("Negative value in nonnegative feature")
        result[neg] = 2+len(spec["positive_edges"])+np.searchsorted(spec["negative_edges"], -z[neg], side="left")
    assert result.max()<spec["base"]
    return result


def occupancy(v, vocab):
    counts = np.bincount(v.ravel(), minlength=vocab)
    p = counts[counts>0]/counts.sum()
    return {"occupied":int(len(p)), "vocab":int(vocab), "dominant_fraction":float(p.max()),
            "entropy_nats":float(-(p*np.log(p)).sum())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=ROOT/"data/processed/shockfm_dataset_v2/pilot01")
    p.add_argument("--resolution", choices=["1s","250ms"], default="1s")
    args = p.parse_args()
    source = args.dataset
    schema = json.loads((source/"shockfm_schema.json").read_text(encoding="utf-8"))
    if schema["step_ms"]!=250 or schema["stride_s"]!=10 or schema["lookback_s"]!=20:
        raise ValueError("Incompatible source time grid")
    x = np.load(source/"shockfm_sequences.npy", mmap_mode="r", allow_pickle=False)
    splits = schema["splits"]
    a,b = splits["train"]; c,d = splits["val"]; e,f = splits["test"]
    if not (a==0<b==c<d==e<f==len(x)) or list(x.shape)!=schema["shape"]:
        raise ValueError("Invalid chronological split/schema")
    # Verify window grid provenance from schema: whole-second bounds, stride=10s.
    for clock in schema["clock_bounds"]:
        assert int(np.datetime64("2024-01-01T"+clock,"us").astype(np.int64))%1_000_000==0
    features = regrid(x, schema["sequence_features"], args.resolution=="1s")
    names = list(GROUPS)
    out = source/f"tokens_{args.resolution}_v2"
    if out.exists():
        raise FileExistsError(f"{out} already exists; do not overwrite.")
    specs, vocab, occ, ids = {}, {}, {}, []
    for g, fs in GROUPS.items():
        z = np.zeros(features[fs[0]].shape, dtype=np.int32)
        size = 1
        for feature in fs:
            value = features[feature]
            spec = calibrate(value[a:b].ravel(), feature in SIGNED, BINS[feature])
            specs[feature] = spec
            z = z*spec["base"] + encode(value, spec)
            size *= spec["base"]
        vocab[g] = size
        occ[g] = {"train":occupancy(z[a:b],size),"val":occupancy(z[c:d],size)}
        if occ[g]["train"]["occupied"]<=1:
            raise ValueError(f"Constant token group {g}")
        print(g, json.dumps(occ[g]), flush=True)
        ids.append(z)
    tokens = np.stack(ids, axis=-1)
    mask = features["event_count"]>0
    out.mkdir(exist_ok=False)
    np.save(out/"tokens.npy", tokens)
    np.save(out/"active_mask.npy", mask)
    manifest = {"version":"v2-zero-aware-relative", "resolution":args.resolution,
                "step_ms":1000 if args.resolution=="1s" else 250,
                "shape": list(tokens.shape), "groups":names, "group_features":GROUPS,
                "feature_specs":specs, "group_vocab_sizes":vocab, "splits":splits,
                "occupancy":occ, "active_fraction_train":float(mask[a:b].mean()),
                "active_fraction_val":float(mask[c:d].mean()),
                "source_schema_sha256":hashlib.sha256((source/"shockfm_schema.json").read_bytes()).hexdigest(),
                "token_sha256":hashlib.sha256((out/"tokens.npy").read_bytes()).hexdigest(),
                "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "fit_scope":"train only; val occupancy reported; test encoded but not scored",
                "zero_code":0, "mixed_radix":"left to right; first feature most significant",
                "edges":"positive magnitudes, conditional quantiles, left search; tails retained in terminal bins"}
    (out/"token_schema.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("COMPLETE", tokens.shape, "vocab", vocab)
    print("Active fraction train/val",manifest["active_fraction_train"],manifest["active_fraction_val"])
    print(out)

if __name__=="__main__":
    main()
