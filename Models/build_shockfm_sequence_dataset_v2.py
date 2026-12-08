"""ShockFM Pilot-01: detector-independent, causal fixed-clock sequences.

Place in futures_research/src. No original files are modified.
This is an experimental L1 quote-state decoder, not a full L2 book reconstruction.
Run --self-test before reading raw files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

STEP_US = 250_000
SEQ_LEN = 80
STRIDE = 40
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DAYS = ["2024-02-01", "2024-02-02", "2024-02-05", "2024-02-06",
                "2024-02-07", "2024-02-08", "2024-02-09"]
FEATURES = [
    "price_last", "ret_1", "ret_from_start", "abs_ret_1", "bar_range",
    "event_count", "volume_sum", "avg_size", "buy_count", "sell_count",
    "side_imbalance", "bid_event_count", "ask_event_count", "book_event_count",
    "trade_event_count", "best_bid", "best_ask", "spread", "mid", "microprice",
    "l1_bid_size", "l1_ask_size", "l1_obi",
]
FI = {f: i for i, f in enumerate(FEATURES)}
COLS = ["ts", "level", "type", "price", "volume", "depth", "action"]


def us(value: str) -> int:
    # Preserve the raw, timezone-naive clock. Do not reinterpret it as UTC/ET.
    return int(np.datetime64(value, "us").astype(np.int64))


def iso(t: int) -> str:
    return str(np.datetime64(int(t), "us"))


def day_path(root: Path, day: str) -> Path:
    y, m, d = day.split("-")
    return root / f"year={y}" / f"month={m}" / f"day={d}" / "part-000.parquet"


def read_raw(path, start, end, max_rows):
    import polars as pl
    scan = pl.scan_parquet(path)
    schema = scan.collect_schema()
    if not set(COLS).issubset(schema.names()):
        raise ValueError(f"Unexpected raw columns in {path}: {schema}")
    if schema["ts"] != pl.Datetime("us"):
        raise ValueError(f"Unexpected timestamp type: {schema['ts']}")
    # Filtering preserves physical order, including ties. No sort/dedup.
    # Keep null timestamps in scan to fail explicitly if present.
    expr = pl.col("ts")
    epoch = datetime(1970, 1, 1)
    start_dt = epoch + timedelta(microseconds=start)
    end_dt = epoch + timedelta(microseconds=end)
    lf = scan.filter(
        expr.is_null() | ((expr >= pl.lit(start_dt)) & (expr < pl.lit(end_dt)))
    ).select(COLS)
    if max_rows:
        lf = lf.head(max_rows)
    df = lf.collect()
    if df["ts"].null_count():
        raise ValueError(f"Null timestamps in selected input: {path}")
    t = df["ts"].cast(pl.Int64).to_numpy()
    a = df.select([pl.col(c).cast(pl.Float64) for c in COLS[1:]]).to_numpy()
    return t, a


def build_bars(t, a, start, end, max_gap_s=60.0):
    """Rows in [bucket_start, bucket_close), state visible at bucket_close.

    Only bins whose closing edge precedes/equal last observed timestamp
    are emitted, even for row-capped data. Empty bins have zero aggregates
    and past-only carried state. Invalid quote updates invalidate that side.
    """
    if not len(t):
        raise ValueError("No raw rows in requested interval")
    if np.any(t[1:] < t[:-1]):
        raise ValueError("Raw timestamps decrease; inspect physical ordering")
    if t[0] < start or t[-1] >= end or start % STEP_US:
        raise ValueError("Input outside aligned bounds")
    n = min((end - start) // STEP_US, (int(t[-1]) - start) // STEP_US)
    if n <= 0:
        raise ValueError("No complete observed buckets")
    bars = np.full((n, len(FEATURES)), np.nan, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    ages = np.full((n, 3), np.nan)
    counts = dict(raw_rows=int(len(t)), l1_bid=0, l1_ask=0, l1_invalid=0,
                  l2_bid=0, l2_ask=0, l2_invalid=0, trades=0, invalid_trades=0,
                  unknown_aggressor=0, other_rows=0)
    bid = ask = bsize = asize = last = np.nan
    last_bid_ts = last_ask_ts = last_event_ts = None
    last_side = 0
    k = 0
    for i in range(n):
        close = start + (i + 1) * STEP_US
        ev = vol = nbuy = nsell = nbid = nask = nt = 0
        high, low = -np.inf, np.inf
        while k < len(t) and t[k] < close:
            ts = int(t[k])
            lev, typ, price, qty, depth, action = a[k]
            k += 1
            if lev == 1 and typ in (0, 1):
                counts["l1_bid" if typ == 0 else "l1_ask"] += 1
                ev += 1
                last_event_ts = ts
                good = np.isfinite(price) and price > 0 and np.isfinite(qty) and qty > 0
                if not good:
                    counts["l1_invalid"] += 1
                p, q = (price, qty) if good else (np.nan, np.nan)
                if typ == 0:
                    bid, bsize, last_bid_ts = p, q, ts
                else:
                    ask, asize, last_ask_ts = p, q, ts
            elif lev == 2 and typ in (0, 1):
                if not (depth in range(1, 11) and action in (0, 1, 2)):
                    counts["l2_invalid"] += 1
                    continue
                counts["l2_bid" if typ == 0 else "l2_ask"] += 1
                ev += 1
                nbid += int(typ == 0)
                nask += int(typ == 1)
                last_event_ts = ts
            elif lev == 1 and typ == 2:
                if not (np.isfinite(price) and price > 0 and np.isfinite(qty) and qty > 0):
                    counts["invalid_trades"] += 1
                    continue
                counts["trades"] += 1
                ev += 1
                nt += 1
                vol += qty
                last_event_ts = ts
                # Quote-touch inference uses only quotes already processed.
                # Crossed/absent quotes do not participate in quote-touch.
                if np.isfinite(bid) and np.isfinite(ask) and ask > bid and price >= ask:
                    side = 1
                elif np.isfinite(bid) and np.isfinite(ask) and ask > bid and price <= bid:
                    side = -1
                elif np.isfinite(last):
                    side = 1 if price > last else -1 if price < last else last_side
                else:
                    side = 0
                nbuy += int(side == 1)
                nsell += int(side == -1)
                counts["unknown_aggressor"] += int(side == 0)
                last, last_side = price, side
                high, low = max(high, price), min(low, price)
            else:
                counts["other_rows"] += 1
        mid = (bid + ask) / 2
        size = bsize + asize
        micro = (ask * bsize + bid * asize) / size if size > 0 else np.nan
        obi = (bsize - asize) / size if size > 0 else np.nan
        ret = last - bars[i-1, FI["price_last"]] if i else np.nan
        bars[i] = [last, ret, np.nan, abs(ret), high-low if nt else 0, ev,
                   vol, vol/nt if nt else 0, nbuy, nsell,
                   (nbuy-nsell)/(nbuy+nsell) if nbuy+nsell else 0,
                   nbid, nask, nbid+nask, nt, bid, ask, ask-bid, mid, micro,
                   bsize, asize, obi]
        for j, stamp in enumerate((last_bid_ts, last_ask_ts, last_event_ts)):
            if stamp is not None:
                ages[i, j] = (close - stamp) / 1e6
        valid[i] = (np.isfinite(last) and np.isfinite(mid) and ask > bid
                    and bsize > 0 and asize > 0
                    and np.isfinite(micro) and np.isfinite(obi)
                    and np.isfinite(ages[i, 2]) and ages[i, 2] <= max_gap_s)
    counts["processed_rows"] = k
    counts["excluded_partial_tail_rows"] = len(t) - k
    return bars, valid, ages, counts


def make_windows(bars, valid, start, warmup_s):
    xs, starts = [], []
    first = int(np.ceil(warmup_s * 1e6 / (STEP_US * STRIDE))) * STRIDE
    candidates = 0
    for i in range(first, len(bars) - SEQ_LEN + 1, STRIDE):
        candidates += 1
        if not valid[i:i + SEQ_LEN].all():
            continue
        x = bars[i:i + SEQ_LEN].copy()
        # Reset relative-price features per window. No future anchor.
        x[0, FI["ret_1"]] = x[0, FI["abs_ret_1"]] = 0
        x[:, FI["ret_from_start"]] = x[:, FI["price_last"]] - x[0, FI["price_last"]]
        if not np.isfinite(x).all():
            raise AssertionError("Nonfinite values in otherwise valid window")
        xs.append(x.astype(np.float32))
        starts.append(start + i * STEP_US)
    return (np.stack(xs) if xs else np.empty((0, SEQ_LEN, len(FEATURES)), np.float32),
            starts, candidates)


def self_test():
    # Tuple columns: level, type, price, volume, depth, action.
    rows = [
        (0, 1, 0, 100., 20, np.nan, np.nan),
        (1, 1, 1, 100.25, 10, np.nan, np.nan),
        (2, 1, 2, 100.25, 2, np.nan, np.nan),
        (3, 2, 0, 100., 20, 1, 0),
        (250000, 1, 2, 100., 3, np.nan, np.nan),  # next bucket
        (750000, 1, 0, 99.75, 5, np.nan, np.nan),
        (1000000, 1, 1, 101., 11, np.nan, np.nan),  # unclosed tail
    ]
    t = np.array([r[0] for r in rows], dtype=np.int64)
    a = np.array([r[1:] for r in rows], dtype=float)
    b, v, age, c = build_bars(t, a, 0, 1250000)
    assert len(b) == 4 and v.all()
    assert b[0, FI["trade_event_count"]] == 1 and b[0, FI["buy_count"]] == 1
    assert b[1, FI["sell_count"]] == 1 and b[1, FI["volume_sum"]] == 3
    assert b[2, FI["event_count"]] == b[2, FI["volume_sum"]] == 0
    assert b[2, FI["price_last"]] == 100 and b[0, FI["best_ask"]] == 100.25
    assert np.isclose(b[0, FI["microprice"]], (100.25*20+100*10)/30)
    b2, *_ = build_bars(t[:-1], a[:-1], 0, 1250000)
    np.testing.assert_equal(b[:len(b2)], b2)
    assert c["excluded_partial_tail_rows"] == 1
    # Absent initial quote is never filled from the future.
    t2 = np.array([0, 250001, 500001, 750001], dtype=np.int64)
    a2 = np.array([[1, 2, 100, 1, np.nan, np.nan],
                   [1, 0, 99.75, 3, np.nan, np.nan],
                   [1, 1, 100.25, 4, np.nan, np.nan],
                   [1, 2, 100, 1, np.nan, np.nan]], float)
    b3, v3, *_ = build_bars(t2, a2, 0, 1000000)
    assert v3.tolist() == [False, False, True] and np.isnan(b3[0, FI["best_bid"]])
    # Regular 10s stride, first-step reset, and invalid-window rejection.
    bb = np.tile(b[1], (120, 1))
    bb[:, FI["price_last"]] = 100 + np.arange(120) * .25
    x, ss, nc = make_windows(bb, np.ones(120, bool), 0, 0)
    assert x.shape == (2, 80, 23) and ss == [0, 10000000] and nc == 2
    assert x[0, 0, FI["ret_1"]] == 0 and x[1, -1, FI["ret_from_start"]] == 19.75
    vv = np.ones(120, bool); vv[40] = False
    assert len(make_windows(bb, vv, 0, 0)[0]) == 0
    print("PASS: causal bucket boundary, prefix invariance, empty bucket, quote state, "
          "aggressor inference, no backward fill, window stride and invalid-state gating.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--days", nargs="+", default=DEFAULT_DAYS)
    p.add_argument("--train-days", type=int, default=5)
    p.add_argument("--val-days", type=int, default=1)
    p.add_argument("--start-clock", default="05:00")
    p.add_argument("--end-clock", default="08:00")
    p.add_argument("--warmup-s", type=float, default=60)
    p.add_argument("--max-gap-s", type=float, default=60)
    p.add_argument("--max-rows", type=int, default=0, help="0 = no cap; debug only")
    p.add_argument("--run-name", default="pilot01")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    self_test()
    if args.self_test:
        return
    import polars as pl
    days = [date.fromisoformat(d).isoformat() for d in args.days]
    if days != sorted(set(days)):
        p.error("--days must be unique and chronological")
    if not (args.train_days >= 1 and args.val_days >= 1
            and args.train_days + args.val_days < len(days)):
        p.error("Need at least one partition each for train, validation, test")
    if not args.run_name or not all(c.isalnum() or c in "_-" for c in args.run_name):
        p.error("run-name must contain only letters, digits, underscores and hyphens")
    if args.max_rows < 0 or args.warmup_s < 0 or args.max_gap_s <= 0:
        p.error("Invalid cap/warmup/gap")
    raw = args.root / "data/processed/es_t2_parquet"
    paths = [day_path(raw, day) for day in days]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    bounds = [(us(f"{d}T{args.start_clock}"), us(f"{d}T{args.end_clock}")) for d in days]
    if any(e <= s or s % STEP_US or e % STEP_US or e-s > 24*3600*1e6 for s, e in bounds):
        p.error("Require aligned increasing same-partition clock bounds")
    out = args.root / "data/processed/shockfm_dataset_v2" / args.run_name
    out.mkdir(parents=True, exist_ok=False)  # never overwrite an existing run
    all_x, meta, reports = [], [], []
    print(f"Output: {out}\nRaw timezone: naive/unresolved. Polars {pl.__version__}", flush=True)
    for j, (day, path, (start, end)) in enumerate(zip(days, paths, bounds)):
        timer = time.perf_counter()
        split = "train" if j < args.train_days else "val" if j < args.train_days+args.val_days else "test"
        t, a = read_raw(path, start, end, args.max_rows)
        print(f"{day} {split}: loaded {len(t):,} rows in {time.perf_counter()-timer:.2f}s", flush=True)
        bars, valid, ages, counts = build_bars(t, a, start, end, args.max_gap_s)
        x, starts, candidates = make_windows(bars, valid, start, args.warmup_s)
        # Keep per-bin data for later dense scoring and quality diagnostics.
        # ret_from_start is not defined on standalone bins; computed per window.
        np.savez(out / f"bars_{day}.npz", bars=bars, valid=valid, age_seconds=ages,
                 close_us=start+STEP_US*np.arange(1, len(bars)+1, dtype=np.int64))
        all_x.append(x)
        for s in starts:
            meta.append({"sample_id": len(meta), "date_ymd": day, "split": split,
                         "start_us": s, "end_us": s+STEP_US*SEQ_LEN,
                         "start_ts_raw": iso(s), "end_ts_raw": iso(s+STEP_US*SEQ_LEN)})
        report = {**counts, "day": day, "split": split, "raw_first": iso(t[0]),
                  "raw_last": iso(t[-1]), "bars": len(bars), "valid_bars": int(valid.sum()),
                  "empty_bars": int((bars[:, FI["event_count"]] == 0).sum()),
                  "candidate_windows": candidates, "windows": len(x),
                  "elapsed_s": round(time.perf_counter()-timer, 3),
                  "source_size": path.stat().st_size}
        reports.append(report)
        print(json.dumps(report), flush=True)
        del t, a, bars, valid, ages
    for split in ("train", "val", "test"):
        if not any(r["split"] == split and r["windows"] > 0 for r in reports):
            raise RuntimeError(f"No valid windows in {split}; inspect day reports and quote semantics.")
    X = np.concatenate(all_x)
    np.save(out / "shockfm_sequences.npy", X)
    pl.DataFrame(meta).write_parquet(out / "shockfm_meta.parquet")
    train_n = sum(r["windows"] for r in reports if r["split"] == "train")
    val_n = sum(r["windows"] for r in reports if r["split"] == "val")
    train_flat = X[:train_n].reshape(-1, len(FEATURES))
    stats = {}
    for i, f in enumerate(FEATURES):
        z = train_flat[:, i]
        stats[f] = {"min": float(z.min()), "max": float(z.max()),
                    "std": float(z.std(dtype=np.float64)),
                    "zero_fraction": float(np.mean(z == 0)),
                    "quantiles_01_50_99": np.quantile(z, [.01, .5, .99]).tolist()}
    summary = {
        "version": "pilot01-l1-direct-v2", "shape": list(X.shape),
        "dtype": str(X.dtype), "sequence_features": FEATURES, "seq_len": SEQ_LEN,
        "step_ms": STEP_US//1000, "lookback_s": 20, "stride_s": 10,
        "timezone": "raw clock naive; timezone and exchange session conventions unresolved",
        "clock_bounds": [args.start_clock, args.end_clock], "warmup_s": args.warmup_s,
        "max_gap_s": args.max_gap_s, "max_rows_per_day": args.max_rows,
        "splits": {"train": [0, train_n], "val": [train_n, train_n+val_n],
                   "test": [train_n+val_n, len(X)]},
        "split_index_semantics": "half-open contiguous row ranges",
        "raw_source": str(raw), "sequence_file": "shockfm_sequences.npy",
        "meta_file": "shockfm_meta.parquet",
        "book_state": "L1 numeric bid/ask rows only, latest valid or invalid quote replaces side",
        "book_activity": "L2 numeric bid/ask rows with recognized depth/action, not L1",
        "event_count": "recognized L1 quote, valid trade, recognized L2 book rows",
        "agg_side": "inferred from prior noncrossed quote-touch, then tick rule; unknown excluded from imbalance",
        "volume_sum": "trade volume only; avg_size per trade",
        "bar_range": "trade price range in closed bucket; zero without trades",
        "bar_validity": "finite last trade and noncrossed positive-size BBO and most recent message <= max_gap_s",
        "bar_age_columns": ["bid_quote_age", "ask_quote_age", "market_message_age"],
        "bar_ret_from_start": "NaN in standalone bars; computed per window",
        "training_feature_stats": stats, "per_day": reports,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out / "shockfm_schema.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nCOMPLETE {X.shape}, train={train_n:,}, val={val_n:,}, test={len(X)-train_n-val_n:,}")
    print(f"Send this JSON for our next step: {out / 'shockfm_schema.json'}")
    for key in ("buy_count", "sell_count", "book_event_count", "spread", "l1_obi"):
        print(f"{key:20s} {stats[key]}")
    print("No detector labels accessed; no old dataset or production files modified.")


if __name__ == "__main__":
    main()
