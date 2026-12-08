# build_shockfm_sequence_dataset.py

from __future__ import annotations

from pathlib import Path
from datetime import timedelta
from typing import Any, Dict, List, Optional, Tuple
import json
import math
import random

import numpy as np
import polars as pl


# ============================================================
# Paths
# ============================================================

V9_PATH = Path(
    r"C:\Users\hocke\Desktop\quant_portfolio_scaffold\futures_research\data\processed\shock_events\shock_event_features_v9.parquet"
)

FULL_TICK_ROOT = Path(
    r"C:\Users\hocke\Desktop\quant_portfolio_scaffold\futures_research\data\processed\es_t2_parquet"
)

OUT_DIR = Path(
    r"C:\Users\hocke\Desktop\quant_portfolio_scaffold\futures_research\data\processed\shockfm_dataset"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEQUENCES_OUT = OUT_DIR / "shockfm_sequences.npy"
META_OUT = OUT_DIR / "shockfm_meta.parquet"
SCHEMA_OUT = OUT_DIR / "shockfm_schema.json"


# ============================================================
# Config
# ============================================================

LOOKBACK_S = 20.0
STEP_MS = 250
SEQ_LEN = int((LOOKBACK_S * 1000) // STEP_MS)

MAX_POSITIVE_EVENTS: Optional[int] = None  # set e.g. 25000 for testing
ADD_NEGATIVE_WINDOWS = True
NEGATIVE_PER_POSITIVE = 1
NEGATIVE_EXCLUSION_S = 45.0

RANDOM_SEED = 42

# Optional: keep only rows where v9 sidecars matched
REQUIRE_VACUUM = True
REQUIRE_RESILIENCE = True


# ============================================================
# Output sequence features
# ============================================================

SEQUENCE_FEATURES = [
    "price_last",
    "ret_1",
    "ret_from_start",
    "abs_ret_1",
    "bar_range",
    "event_count",
    "volume_sum",
    "avg_size",
    "buy_count",
    "sell_count",
    "side_imbalance",
    "bid_event_count",
    "ask_event_count",
    "book_event_count",
    "trade_event_count",
    "best_bid",
    "best_ask",
    "spread",
    "mid",
    "microprice",
    "l1_bid_size",
    "l1_ask_size",
    "l1_obi",
]


LABEL_COLS = [
    "abs_shock_move_pts",
    "shock_velocity_pts_per_s",
    "normalized_intensity",
    "vel_int_score",
    "future_mfe_5s",
    "future_mae_5s",
    "future_end_ret_5s",
    "future_mfe_10s",
    "future_mae_10s",
    "future_end_ret_10s",
    "future_mfe_20s",
    "future_mae_20s",
    "future_end_ret_20s",
    "vac_vacuum_score",
    "vac_depth_collapse_ratio",
    "vac_queue_depletion_ratio",
    "res_resilience_score_1s",
    "res_resilience_score_3s",
    "res_resilience_composite",
]

CONTEXT_COLS = [
    "date_ymd",
    "ts",
    "model_name",
    "direction",
    "event_price",
    "shock_size_bucket",
    "seconds_since_open",
    "session_bucket",
    "has_options_data",
    "real_gex_sign",
    "real_abs_gex_z_20d",
    "real_dex_sign",
    "real_iv_30d",
    "real_iv_rank",
    "real_iv_rank_regime",
    "real_oi_put_call_ratio",
    "real_oi_put_call_ratio_z_20d",
    "has_vacuum_metrics",
    "has_resilience_metrics",
]


# ============================================================
# Helpers
# ============================================================

def day_path(day: str) -> Path:
    y, m, d = day.split("-")
    return FULL_TICK_ROOT / f"year={y}" / f"month={m}" / f"day={d}" / "part-000.parquet"


def first_existing(cols: List[str], candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in cols:
            return c
    return None


def normalize_timestamp_col(df: pl.DataFrame) -> Tuple[pl.DataFrame, str]:
    candidates = ["ts", "timestamp", "event_ts", "ts_event", "ts_event_ns"]

    for c in candidates:
        if c not in df.columns:
            continue

        dtype = df.schema[c]

        if dtype == pl.Datetime:
            return df, c

        if c.endswith("_ns") or dtype in (pl.Int64, pl.UInt64):
            df = df.with_columns(
                pl.from_epoch(pl.col(c), time_unit="ns").alias(c)
            )
            return df, c

        df = df.with_columns(
            pl.col(c).cast(pl.Datetime, strict=False).alias(c)
        )
        return df, c

    raise ValueError(f"No timestamp column found. Columns: {df.columns}")


def normalize_price_col(df: pl.DataFrame) -> Tuple[pl.DataFrame, str]:
    cols = df.columns
    px_col = first_existing(
        cols,
        ["price", "last_price", "trade_price", "px", "mid_price", "event_price"],
    )

    if px_col is None:
        raise ValueError(f"No price column found. Columns: {cols}")

    df = df.with_columns(pl.col(px_col).cast(pl.Float64, strict=False).alias("price__sfm"))
    return df, "price__sfm"


def normalize_size_col(df: pl.DataFrame) -> Tuple[pl.DataFrame, Optional[str]]:
    cols = df.columns
    sz_col = first_existing(cols, ["size", "qty", "quantity", "volume", "trade_size"])

    if sz_col is None:
        df = df.with_columns(pl.lit(1.0).alias("size__sfm"))
        return df, "size__sfm"

    df = df.with_columns(pl.col(sz_col).cast(pl.Float64, strict=False).fill_null(0.0).alias("size__sfm"))
    return df, "size__sfm"


def normalize_side_col(df: pl.DataFrame) -> Tuple[pl.DataFrame, Optional[str]]:
    cols = df.columns
    side_col = first_existing(cols, ["side", "aggressor_side", "buyer_maker", "action_side"])

    if side_col is None:
        df = df.with_columns(pl.lit("N").alias("side__sfm"))
        return df, "side__sfm"

    df = df.with_columns(
        pl.col(side_col)
        .cast(pl.Utf8)
        .str.to_uppercase()
        .fill_null("N")
        .alias("side__sfm")
    )
    return df, "side__sfm"


def normalize_kind_col(df: pl.DataFrame) -> Tuple[pl.DataFrame, Optional[str]]:
    cols = df.columns
    kind_col = first_existing(cols, ["kind", "type", "event_type", "rtype", "action"])

    if kind_col is None:
        df = df.with_columns(pl.lit("unknown").alias("kind__sfm"))
        return df, "kind__sfm"

    df = df.with_columns(
        pl.col(kind_col)
        .cast(pl.Utf8)
        .str.to_lowercase()
        .fill_null("unknown")
        .alias("kind__sfm")
    )
    return df, "kind__sfm"


def normalize_book_cols(df: pl.DataFrame) -> pl.DataFrame:
    cols = df.columns

    best_bid_col = first_existing(cols, ["best_bid", "bid", "bid_px", "bid_price"])
    best_ask_col = first_existing(cols, ["best_ask", "ask", "ask_px", "ask_price"])
    spread_col = first_existing(cols, ["spread"])
    microprice_col = first_existing(cols, ["microprice"])
    bid_sz_col = first_existing(cols, ["bid_sz_0", "bid_size_0", "best_bid_size", "bid_size", "bid_sz"])
    ask_sz_col = first_existing(cols, ["ask_sz_0", "ask_size_0", "best_ask_size", "ask_size", "ask_sz"])

    exprs = []

    if best_bid_col:
        exprs.append(pl.col(best_bid_col).cast(pl.Float64, strict=False).alias("best_bid__sfm"))
    else:
        exprs.append(pl.lit(None).cast(pl.Float64).alias("best_bid__sfm"))

    if best_ask_col:
        exprs.append(pl.col(best_ask_col).cast(pl.Float64, strict=False).alias("best_ask__sfm"))
    else:
        exprs.append(pl.lit(None).cast(pl.Float64).alias("best_ask__sfm"))

    if spread_col:
        exprs.append(pl.col(spread_col).cast(pl.Float64, strict=False).alias("spread__sfm"))
    else:
        exprs.append(pl.lit(None).cast(pl.Float64).alias("spread__sfm"))

    if microprice_col:
        exprs.append(pl.col(microprice_col).cast(pl.Float64, strict=False).alias("microprice__sfm"))
    else:
        exprs.append(pl.lit(None).cast(pl.Float64).alias("microprice__sfm"))

    if bid_sz_col:
        exprs.append(pl.col(bid_sz_col).cast(pl.Float64, strict=False).alias("l1_bid_size__sfm"))
    else:
        exprs.append(pl.lit(None).cast(pl.Float64).alias("l1_bid_size__sfm"))

    if ask_sz_col:
        exprs.append(pl.col(ask_sz_col).cast(pl.Float64, strict=False).alias("l1_ask_size__sfm"))
    else:
        exprs.append(pl.lit(None).cast(pl.Float64).alias("l1_ask_size__sfm"))

    return df.with_columns(exprs)


def load_day_ticks(day: str) -> Optional[pl.DataFrame]:
    path = day_path(day)
    if not path.exists():
        print(f"[WARN] missing day parquet: {path}")
        return None

    raw = pl.read_parquet(path)
    raw, ts_col = normalize_timestamp_col(raw)
    raw, px_col = normalize_price_col(raw)
    raw, size_col = normalize_size_col(raw)
    raw, side_col = normalize_side_col(raw)
    raw, kind_col = normalize_kind_col(raw)
    raw = normalize_book_cols(raw)

    raw = raw.with_columns([
        pl.col(ts_col).alias("ts"),
        pl.col(px_col).alias("price"),
        pl.col(size_col).alias("size"),
        pl.col(side_col).alias("side"),
        pl.col(kind_col).alias("kind"),
    ])

    # Normalize side buckets
    raw = raw.with_columns([
        pl.when(pl.col("side").is_in(["B", "BUY", "BID", "1"]))
        .then(pl.lit("B"))
        .when(pl.col("side").is_in(["A", "ASK", "S", "SELL", "2"]))
        .then(pl.lit("A"))
        .otherwise(pl.lit("N"))
        .alias("side_norm"),

        pl.when(pl.col("kind").str.contains("trade|last|fill"))
        .then(pl.lit(1))
        .otherwise(pl.lit(0))
        .alias("is_trade"),

        pl.when(pl.col("kind").str.contains("book|depth|quote|mbp|mbo|add|cancel|modify"))
        .then(pl.lit(1))
        .otherwise(pl.lit(0))
        .alias("is_book"),
    ])

    return (
        raw
        .select([
            "ts",
            "price",
            "size",
            "side_norm",
            "is_trade",
            "is_book",
            "best_bid__sfm",
            "best_ask__sfm",
            "spread__sfm",
            "microprice__sfm",
            "l1_bid_size__sfm",
            "l1_ask_size__sfm",
        ])
        .filter(pl.col("ts").is_not_null())
        .sort("ts")
    )


def make_empty_sequence() -> np.ndarray:
    return np.zeros((SEQ_LEN, len(SEQUENCE_FEATURES)), dtype=np.float32)


def build_window_sequence(day_df: pl.DataFrame, end_ts: Any) -> Optional[np.ndarray]:
    start_ts = end_ts - timedelta(seconds=LOOKBACK_S)

    window = day_df.filter(
        (pl.col("ts") >= start_ts) &
        (pl.col("ts") < end_ts)
    )

    if window.height == 0:
        return None

    bars = (
        window
        .group_by_dynamic(
            index_column="ts",
            every=f"{STEP_MS}ms",
            period=f"{STEP_MS}ms",
            closed="left",
            start_by="datapoint",
        )
        .agg([
            pl.col("price").last().alias("price_last"),
            pl.col("price").first().alias("price_first"),
            pl.col("price").max().alias("price_max"),
            pl.col("price").min().alias("price_min"),
            pl.len().alias("event_count"),
            pl.col("size").sum().alias("volume_sum"),
            pl.col("size").mean().alias("avg_size"),
            (pl.col("side_norm") == "B").sum().alias("buy_count"),
            (pl.col("side_norm") == "A").sum().alias("sell_count"),
            ((pl.col("side_norm") == "B") & (pl.col("is_book") == 1)).sum().alias("bid_event_count"),
            ((pl.col("side_norm") == "A") & (pl.col("is_book") == 1)).sum().alias("ask_event_count"),
            pl.col("is_book").sum().alias("book_event_count"),
            pl.col("is_trade").sum().alias("trade_event_count"),
            pl.col("best_bid__sfm").last().alias("best_bid"),
            pl.col("best_ask__sfm").last().alias("best_ask"),
            pl.col("spread__sfm").last().alias("spread"),
            pl.col("microprice__sfm").last().alias("microprice"),
            pl.col("l1_bid_size__sfm").last().alias("l1_bid_size"),
            pl.col("l1_ask_size__sfm").last().alias("l1_ask_size"),
        ])
        .sort("ts")
    )

    # Create fixed grid
    grid_times = [start_ts + timedelta(milliseconds=STEP_MS * i) for i in range(SEQ_LEN)]
    grid = pl.DataFrame({"ts": grid_times}).with_columns(pl.col("ts").cast(pl.Datetime))

    bars = grid.join_asof(
        bars.sort("ts"),
        on="ts",
        strategy="backward",
    )

    bars = bars.with_columns([
        pl.col("price_last").forward_fill().backward_fill(),
        pl.col("best_bid").forward_fill().backward_fill(),
        pl.col("best_ask").forward_fill().backward_fill(),
        pl.col("spread").forward_fill().backward_fill(),
        pl.col("microprice").forward_fill().backward_fill(),
        pl.col("l1_bid_size").forward_fill().backward_fill().fill_null(0.0),
        pl.col("l1_ask_size").forward_fill().backward_fill().fill_null(0.0),

        pl.col("event_count").fill_null(0),
        pl.col("volume_sum").fill_null(0.0),
        pl.col("avg_size").fill_null(0.0),
        pl.col("buy_count").fill_null(0),
        pl.col("sell_count").fill_null(0),
        pl.col("bid_event_count").fill_null(0),
        pl.col("ask_event_count").fill_null(0),
        pl.col("book_event_count").fill_null(0),
        pl.col("trade_event_count").fill_null(0),
    ])

    bars = bars.with_columns([
        (pl.col("price_last") - pl.col("price_last").shift(1)).fill_null(0.0).alias("ret_1"),
        (pl.col("price_last") - pl.col("price_last").first()).fill_null(0.0).alias("ret_from_start"),
        (pl.col("price_last") - pl.col("price_last").shift(1)).abs().fill_null(0.0).alias("abs_ret_1"),
        (pl.col("price_max") - pl.col("price_min")).fill_null(0.0).alias("bar_range"),

        (
            (pl.col("buy_count") - pl.col("sell_count")) /
            (pl.col("buy_count") + pl.col("sell_count") + 1e-9)
        ).fill_null(0.0).alias("side_imbalance"),

        pl.when(
            pl.col("best_bid").is_not_null() &
            pl.col("best_ask").is_not_null()
        )
        .then((pl.col("best_bid") + pl.col("best_ask")) / 2.0)
        .otherwise(pl.col("price_last"))
        .alias("mid"),

        (
            (pl.col("l1_bid_size") - pl.col("l1_ask_size")) /
            (pl.col("l1_bid_size") + pl.col("l1_ask_size") + 1e-9)
        ).fill_null(0.0).alias("l1_obi"),
    ])

    # Fall back spread/microprice if unavailable
    bars = bars.with_columns([
        pl.when(pl.col("spread").is_null())
        .then(pl.lit(0.0))
        .otherwise(pl.col("spread"))
        .alias("spread"),

        pl.when(pl.col("microprice").is_null())
        .then(pl.col("mid"))
        .otherwise(pl.col("microprice"))
        .alias("microprice"),
    ])

    arr = bars.select(SEQUENCE_FEATURES).to_numpy().astype(np.float32)

    if arr.shape != (SEQ_LEN, len(SEQUENCE_FEATURES)):
        return None

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def load_v9_index() -> pl.DataFrame:
    df = pl.read_parquet(V9_PATH)

    df = df.with_columns([
        pl.col("date_ymd").cast(pl.Utf8),
        pl.col("ts").cast(pl.Datetime, strict=False),
    ])

    if REQUIRE_VACUUM and "has_vacuum_metrics" in df.columns:
        df = df.filter(pl.col("has_vacuum_metrics") == True)

    if REQUIRE_RESILIENCE and "has_resilience_metrics" in df.columns:
        df = df.filter(pl.col("has_resilience_metrics") == True)

    # De-duplicate exact duplicate shock rows enough for sequence extraction.
    # Keep model_name/direction in metadata, but each row can still be separate label sample.
    df = df.sort(["date_ymd", "ts", "model_name", "direction"])

    if MAX_POSITIVE_EVENTS is not None:
        df = df.head(MAX_POSITIVE_EVENTS)

    return df


def safe_meta_value(row: Dict[str, Any], col: str) -> Any:
    return row.get(col, None)


def build_positive_meta(row: Dict[str, Any], sample_id: int) -> Dict[str, Any]:
    out = {
        "sample_id": sample_id,
        "sample_type": "positive_pre_shock",
        "label_shock_within_window": 1,
    }

    for c in CONTEXT_COLS:
        out[c] = safe_meta_value(row, c)

    for c in LABEL_COLS:
        out[c] = safe_meta_value(row, c)

    return out


def build_negative_meta(day: str, ts: Any, sample_id: int) -> Dict[str, Any]:
    out = {
        "sample_id": sample_id,
        "sample_type": "negative_normal_window",
        "label_shock_within_window": 0,
        "date_ymd": day,
        "ts": ts,
    }

    for c in CONTEXT_COLS:
        if c not in out:
            out[c] = None

    for c in LABEL_COLS:
        out[c] = None

    return out


def sample_negative_times(day_df: pl.DataFrame, positive_times: List[Any], n: int) -> List[Any]:
    if day_df.height == 0 or n <= 0:
        return []

    min_ts = day_df["ts"][0] + timedelta(seconds=LOOKBACK_S + 5)
    max_ts = day_df["ts"][-1] - timedelta(seconds=5)

    if min_ts >= max_ts:
        return []

    pos_ns = np.array([int(t.timestamp() * 1_000_000_000) for t in positive_times], dtype=np.int64)
    exclusion_ns = int(NEGATIVE_EXCLUSION_S * 1_000_000_000)

    out = []
    attempts = 0
    max_attempts = n * 100

    min_ns = int(min_ts.timestamp() * 1_000_000_000)
    max_ns = int(max_ts.timestamp() * 1_000_000_000)

    while len(out) < n and attempts < max_attempts:
        attempts += 1
        cand_ns = random.randint(min_ns, max_ns)

        if pos_ns.size > 0:
            if np.min(np.abs(pos_ns - cand_ns)) <= exclusion_ns:
                continue

        cand_ts = pl.from_epoch(pl.Series([cand_ns]), time_unit="ns")[0]
        out.append(cand_ts)

    return out


def main() -> None:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    print("\n------------------------------------------------------")
    print("Build ShockFM Sequence Dataset")
    print("------------------------------------------------------")
    print(f"V9_PATH        : {V9_PATH}")
    print(f"FULL_TICK_ROOT : {FULL_TICK_ROOT}")
    print(f"LOOKBACK_S     : {LOOKBACK_S}")
    print(f"STEP_MS        : {STEP_MS}")
    print(f"SEQ_LEN        : {SEQ_LEN}")

    events = load_v9_index()

    print(f"\nPositive event rows loaded: {events.height:,}")
    print(f"Date range: {events['date_ymd'].min()} -> {events['date_ymd'].max()}")

    sequences: List[np.ndarray] = []
    meta_rows: List[Dict[str, Any]] = []

    days = sorted(events["date_ymd"].unique().to_list())
    sample_id = 0

    for day_i, day in enumerate(days, start=1):
        day_events_df = events.filter(pl.col("date_ymd") == day)
        day_events = day_events_df.to_dicts()

        day_df = load_day_ticks(day)
        if day_df is None or day_df.height == 0:
            continue

        positive_times = [r["ts"] for r in day_events]

        # Positives
        for row in day_events:
            seq = build_window_sequence(day_df, row["ts"])
            if seq is None:
                continue

            sequences.append(seq)
            meta_rows.append(build_positive_meta(row, sample_id))
            sample_id += 1

        # Negatives
        if ADD_NEGATIVE_WINDOWS:
            n_neg = int(len(day_events) * NEGATIVE_PER_POSITIVE)
            neg_times = sample_negative_times(day_df, positive_times, n_neg)

            for neg_ts in neg_times:
                seq = build_window_sequence(day_df, neg_ts)
                if seq is None:
                    continue

                sequences.append(seq)
                meta_rows.append(build_negative_meta(day, neg_ts, sample_id))
                sample_id += 1

        if day_i % 10 == 0 or day_i == len(days):
            print(
                f"...processed {day_i}/{len(days)} days | "
                f"samples={len(sequences):,}"
            )

    if not sequences:
        raise ValueError("No sequences built.")

    X = np.stack(sequences, axis=0).astype(np.float32)
    meta = pl.from_dicts(meta_rows, infer_schema_length=max(1000, len(meta_rows)))

    np.save(SEQUENCES_OUT, X)
    meta.write_parquet(META_OUT)

    schema = {
        "sequence_file": str(SEQUENCES_OUT),
        "meta_file": str(META_OUT),
        "shape": list(X.shape),
        "lookback_s": LOOKBACK_S,
        "step_ms": STEP_MS,
        "seq_len": SEQ_LEN,
        "sequence_features": SEQUENCE_FEATURES,
        "label_cols": LABEL_COLS,
        "context_cols": CONTEXT_COLS,
        "positive_rows_source": str(V9_PATH),
        "full_tick_root": str(FULL_TICK_ROOT),
        "add_negative_windows": ADD_NEGATIVE_WINDOWS,
        "negative_per_positive": NEGATIVE_PER_POSITIVE,
        "negative_exclusion_s": NEGATIVE_EXCLUSION_S,
    }

    with open(SCHEMA_OUT, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2, default=str)

    print("\nDone.")
    print(f"Sequences: {SEQUENCES_OUT}")
    print(f"Meta     : {META_OUT}")
    print(f"Schema   : {SCHEMA_OUT}")
    print(f"X shape  : {X.shape}")
    print(f"Meta rows: {meta.height:,}")

    if "sample_type" in meta.columns:
        print("\nSample type counts:")
        print(meta.group_by("sample_type").len())


if __name__ == "__main__":
    main()