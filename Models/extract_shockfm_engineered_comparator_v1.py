"""Read-only V9 event extraction for ShockFM Pilot-02 development comparison.

Preserves detector variants, directions, exact raw-clock microseconds, and duplicates.
Exports only 12 already-scored training/validation dates, all raw-clock hours for
coverage audit. Does not read rows from the two reserved test dates into an output.
No production edits, no detector changes, no threshold fitting or P&L calculations.
Requires Polars (already used by the project).
"""
from __future__ import annotations
import argparse,csv,json,hashlib
from collections import Counter
from datetime import datetime,timedelta
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
TRAIN=("2024-02-12","2024-02-13","2024-02-14","2024-02-15","2024-02-16",
       "2024-02-20","2024-02-21","2024-02-22","2024-02-23","2024-02-26")
VAL=("2024-02-27","2024-02-28")
DAYS=TRAIN+VAL
FIELDS=["date_ymd","ts","model_name","direction","shock_window_s",
        "shock_move_pts","abs_shock_move_pts","shock_velocity_pts_per_s",
        "n_trades_in_window","trade_rate_per_s","normalized_intensity","short_vol_pts",
        "vol_normalized_score","vel_int_score","event_price","model_trigger_score",
        "shock_anchor_ts","shock_anchor_price","shock_size_bucket","shock_size_floor_pts",
        "shock_duration_s","entry_price","session_bucket"]
OUTCOMES=[f"future_{m}_{h}s" for h in (1,3,5,10,20,30,60)
          for m in ("mfe","mae","end_ret")]
EPOCH=datetime(1970,1,1)
SECOND=1_000_000

def us(dt):
    d=dt-EPOCH
    return (d.days*86400+d.seconds)*SECOND+d.microseconds

def raw_dt(t):
    return EPOCH+timedelta(microseconds=int(t))

def bucket_close(t):
    # Raw bucket [k,k+1s): a message exactly at k+1s goes into next bucket.
    return (int(t)//SECOND+1)*SECOND

def coverage(rows):
    result=[]
    for day in DAYS:
        r=[z for z in rows if z["date_ymd"]==day]
        first=us(datetime.fromisoformat(day+"T12:01:20"))
        last=us(datetime.fromisoformat(day+"T19:59:59"))
        valid=[z for z in r if z["ts_us"] is not None]
        eligible=[z for z in valid if first<=bucket_close(z["ts_us"])<=last]
        def counts(z):
            return [dict(model_name=m,direction=d,rows=n) for (m,d),n in
                    sorted(Counter((str(e["model_name"]),str(e["direction"])) for e in z).items())]
        t=[e["ts_us"] for e in valid]
        result.append({"day":day,"split":"train" if day in TRAIN else "val",
            "all_clock_rows":len(r),"null_ts_rows":len(r)-len(valid),
            "date_vs_timestamp_mismatch_rows":sum(raw_dt(e["ts_us"]).date().isoformat()!=day for e in valid),
            "first_event_raw":raw_dt(min(t)).isoformat() if t else None,
            "last_event_raw":raw_dt(max(t)).isoformat() if t else None,
            "unique_timestamp_direction_pairs":len({(e["ts_us"],e["direction"]) for e in valid}),
            "unique_timestamps":len(set(t)),
            "candidate_aligned_rows":len(eligible),
            "candidate_aligned_timestamp_direction_pairs":len({(e["ts_us"],e["direction"]) for e in eligible}),
            "candidate_aligned_seconds":len({bucket_close(e["ts_us"]) for e in eligible}),
            "all_model_direction_counts":counts(r),"candidate_aligned_model_direction_counts":counts(eligible)})
    return result

def self_test():
    t=us(datetime.fromisoformat(DAYS[0]+"T12:01:19"))
    end=us(datetime.fromisoformat(DAYS[0]+"T19:59:59"))
    assert bucket_close(t)==t+SECOND
    assert bucket_close(t+SECOND-1)==t+SECOND
    assert bucket_close(end)==end+SECOND
    base={"date_ymd":DAYS[0],"model_name":"a","direction":"up","ts_us":t}
    rows=[base,{**base,"model_name":"b"},{**base,"ts_us":t+1},{**base,"ts_us":end}]
    r=coverage(rows)[0]
    assert r["all_clock_rows"]==4 and r["candidate_aligned_rows"]==3
    assert r["candidate_aligned_timestamp_direction_pairs"]==2 and r["candidate_aligned_seconds"]==1
    assert r["date_vs_timestamp_mismatch_rows"]==0
    print("PASS: exact boundary convention, variant duplicates, date coverage, distinct timestamps/seconds.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=ROOT/"data/processed/shock_events/shock_event_features_v9.parquet")
    p.add_argument("--out",type=Path,default=ROOT/"outputs/shockfm_engineered_comparator_v1")
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    import polars as pl
    if a.out.exists():raise FileExistsError(f"{a.out} already exists; use --out with a new directory.")
    f=a.source;stat=f.stat()
    lf=pl.scan_parquet(f);schema=lf.collect_schema()
    cols=FIELDS+OUTCOMES
    missing=[c for c in cols if c not in schema]
    if missing:raise ValueError(f"Missing required fields: {missing}")
    if schema["ts"]!=pl.Datetime("us") or schema["shock_anchor_ts"]!=pl.Datetime("us"):
        raise ValueError("Unexpected timestamp unit/time zone; do not reinterpret clock.")
    frame=(lf.filter(pl.col("date_ymd").is_in(list(DAYS))).select(cols)
          .with_columns(pl.col("ts").cast(pl.Int64).alias("ts_us"),
                        pl.col("shock_anchor_ts").cast(pl.Int64).alias("shock_anchor_ts_us")).collect())
    # All variants/duplicates survive. Original physical source order is retained.
    rows=frame.to_dicts()
    if any(r["date_ymd"] not in DAYS for r in rows):raise ValueError("Unexpected date in extract")
    for i,r in enumerate(rows):
        r["export_row_id"]=i
        r["split"]="train" if r["date_ymd"] in TRAIN else "val"
        r["candidate_close_us"]=bucket_close(r["ts_us"]) if r["ts_us"] is not None else None
        for key in ("ts","shock_anchor_ts"):
            if r[key] is not None:r[key]=r[key].isoformat(timespec="microseconds")
    reports=coverage(rows)
    if f.stat().st_size!=stat.st_size or f.stat().st_mtime_ns!=stat.st_mtime_ns:
        raise RuntimeError("Source size or timestamp changed during extraction.")
    a.out.mkdir(parents=True,exist_ok=False)
    csvpath=a.out/"engineered_events_pilot02.csv"
    columns=["export_row_id","split",*cols,"ts_us","shock_anchor_ts_us","candidate_close_us"]
    with csvpath.open("x",newline="",encoding="utf-8") as h:
        w=csv.DictWriter(h,fieldnames=columns);w.writeheader();w.writerows(rows)
    manifest={"version":"pilot02-engineered-comparator-v1","source_path":str(f.resolve()),
        "source_size":stat.st_size,"source_mtime_ns":stat.st_mtime_ns,
        "source_column_count":len(schema),"exported_columns":columns,
        "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "csv_sha256":hashlib.sha256(csvpath.read_bytes()).hexdigest(),
        "polars_version":pl.__version__,"rows":len(rows),
        "train_dates":list(TRAIN),"validation_dates":list(VAL),"test_dates_exported":False,
        "clock":"raw source naive microseconds; timezone/contract/session compatibility not yet confirmed",
        "candidate_alignment":"floor(event_us/1e6)*1e6+1e6; half-open message buckets; closes 12:01:20..19:59:59 inclusive; provisional only",
        "duplicates":"preserved; export_row_id identifies row within extraction, not permanent source ID",
        "outcomes":"archived labels only; anchor/sign conventions not verified; never included in causal detector fitting; no test-date outcomes",
        "per_day":reports}
    (a.out/"engineered_coverage_pilot02.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("Exported",len(rows),"rows; no source modification.")
    for r in reports:
        print(r["day"],r["split"],"all",r["all_clock_rows"],"candidate aligned",r["candidate_aligned_rows"],
              "distinct seconds",r["candidate_aligned_seconds"],"clock",r["first_event_raw"],r["last_event_raw"])
    print("COMPLETE",a.out)
    if not rows:print("No overlapping dates; do not interpret as absence of engineered shocks.")
if __name__=="__main__":main()
