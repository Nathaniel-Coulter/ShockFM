# fit_shockfm_tokenizer.py

from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import polars as pl

# ✅ THIS is the only important change
from shockfm_tokenizer import ShockFMTokenizer


# ============================================================
# Paths
# ============================================================

DATASET_DIR = Path(
    r"C:\Users\hocke\Desktop\quant_portfolio_scaffold\futures_research\data\processed\shockfm_dataset"
)

SEQUENCES_PATH = DATASET_DIR / "shockfm_sequences.npy"
META_PATH = DATASET_DIR / "shockfm_meta.parquet"
SCHEMA_PATH = DATASET_DIR / "shockfm_schema.json"

TOKENIZER_OUT = DATASET_DIR / "shockfm_tokenizer.pkl"
TOKENS_OUT = DATASET_DIR / "shockfm_tokens.npz"
TOKEN_SCHEMA_OUT = DATASET_DIR / "shockfm_token_schema.json"


# ============================================================
# Config
# ============================================================

TRAIN_END_DATE = "2025-09-30"


# ============================================================
# Main
# ============================================================

def main() -> None:
    print("\n------------------------------------------------------")
    print("Fit ShockFM Tokenizer (v2)")
    print("------------------------------------------------------")

    if not SEQUENCES_PATH.exists():
        raise FileNotFoundError(SEQUENCES_PATH)
    if not META_PATH.exists():
        raise FileNotFoundError(META_PATH)
    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(SCHEMA_PATH)

    # Load schema
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)

    sequence_features = list(schema["sequence_features"])

    # Load data
    X = np.load(SEQUENCES_PATH, mmap_mode="r")
    meta = pl.read_parquet(META_PATH)

    print(f"X shape       : {X.shape}")
    print(f"Meta rows     : {meta.height:,}")
    print(f"Feature count : {len(sequence_features)}")

    # Train split for calibration
    meta = meta.with_columns(pl.col("date_ymd").cast(pl.Utf8))

    train_mask = (
        meta
        .select((pl.col("date_ymd") <= TRAIN_END_DATE).alias("is_train"))
        ["is_train"]
        .to_numpy()
        .astype(bool)
    )

    train_idx = np.where(train_mask)[0]

    if train_idx.size == 0:
        raise ValueError("No training rows found for tokenizer calibration.")

    print(f"Train calibration rows: {train_idx.size:,}")

    X_train = np.asarray(X[train_idx], dtype=np.float32)

    # ========================================================
    # Build tokenizer (uses new module)
    # ========================================================
    tokenizer = ShockFMTokenizer(sequence_features=sequence_features)

    tokenizer.calibrate(X_train)

    print("\nGroup vocab sizes:")
    for k, v in tokenizer.group_vocab_sizes.items():
        print(f"{k:20s}: {v:,}")

    # ========================================================
    # Encode full dataset
    # ========================================================
    print("\nEncoding full dataset...")

    X_full = np.asarray(X, dtype=np.float32)
    encoded = tokenizer.encode_all(X_full)

    np.savez_compressed(TOKENS_OUT, **encoded)
    tokenizer.save(TOKENIZER_OUT)

    # ========================================================
    # Save schema
    # ========================================================
    token_schema = {
        "tokens_file": str(TOKENS_OUT),
        "tokenizer_file": str(TOKENIZER_OUT),
        "groups": list(encoded.keys()),
        "group_vocab_sizes": tokenizer.group_vocab_sizes,
        "group_bases": tokenizer.group_bases,
        "sequence_features": sequence_features,
        "shape_by_group": {k: list(v.shape) for k, v in encoded.items()},
    }

    with open(TOKEN_SCHEMA_OUT, "w", encoding="utf-8") as f:
        json.dump(token_schema, f, indent=2)

    print("\nDone.")
    print(f"Tokenizer    : {TOKENIZER_OUT}")
    print(f"Tokens       : {TOKENS_OUT}")
    print(f"Token schema : {TOKEN_SCHEMA_OUT}")

    print("\nEncoded shapes:")
    for k, v in encoded.items():
        print(
            f"{k:20s}: {v.shape} | "
            f"min={v.min()} max={v.max()} "
            f"vocab={tokenizer.group_vocab_sizes[k]:,}"
        )


if __name__ == "__main__":
    main()