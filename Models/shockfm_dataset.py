# shockfm_dataset.py

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import json

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset


DATASET_DIR = Path(
    r"C:\Users\hocke\Desktop\quant_portfolio_scaffold\futures_research\data\processed\shockfm_dataset"
)

TOKENS_PATH = DATASET_DIR / "shockfm_tokens.npz"
META_PATH = DATASET_DIR / "shockfm_meta.parquet"
TOKEN_SCHEMA_PATH = DATASET_DIR / "shockfm_token_schema.json"


DEFAULT_GROUPS = [
    "price_activity",
    "event_intensity",
    "flow",
    "book_activity",
    "top_of_book",
]


TRAIN_END_DATE = "2025-09-30"
VALID_END_DATE = "2025-12-31"


class ShockFMTokensDataset(Dataset):
    """
    Decoder-only ShockFM dataset.

    Returns:
        x_tokens: dict[group] -> LongTensor [seq_len - 1]
        y_tokens: dict[group] -> LongTensor [seq_len - 1]
        labels  : dict of optional evaluation labels
        meta    : basic metadata
    """

    def __init__(
        self,
        split: str,
        tokens_path: Path = TOKENS_PATH,
        meta_path: Path = META_PATH,
        token_schema_path: Path = TOKEN_SCHEMA_PATH,
        groups: Optional[List[str]] = None,
        max_rows: Optional[int] = None,
        positive_only: bool = False,
    ) -> None:
        super().__init__()

        if split not in {"train", "valid", "test", "all"}:
            raise ValueError("split must be one of: train, valid, test, all")

        self.split = split
        self.groups = groups or DEFAULT_GROUPS

        if not tokens_path.exists():
            raise FileNotFoundError(tokens_path)
        if not meta_path.exists():
            raise FileNotFoundError(meta_path)
        if not token_schema_path.exists():
            raise FileNotFoundError(token_schema_path)

        with open(token_schema_path, "r", encoding="utf-8") as f:
            self.token_schema = json.load(f)

        self.group_vocab_sizes: Dict[str, int] = {
            k: int(v) for k, v in self.token_schema["group_vocab_sizes"].items()
        }

        self.tokens_npz = np.load(tokens_path, mmap_mode="r")
        self.meta = pl.read_parquet(meta_path).with_columns(
            pl.col("date_ymd").cast(pl.Utf8)
        )

        missing_groups = [g for g in self.groups if g not in self.tokens_npz.files]
        if missing_groups:
            raise ValueError(f"Missing token groups: {missing_groups}")

        mask = self._build_split_mask(split)

        if positive_only and "sample_type" in self.meta.columns:
            pos_mask = (
                self.meta
                .select((pl.col("sample_type") == "positive_pre_shock").alias("m"))
                ["m"]
                .to_numpy()
                .astype(bool)
            )
            mask = mask & pos_mask

        self.indices = np.where(mask)[0]

        if max_rows is not None:
            self.indices = self.indices[: int(max_rows)]

        if self.indices.size == 0:
            raise ValueError(f"No rows found for split={split}")

        first_group = self.groups[0]
        self.seq_len = int(self.tokens_npz[first_group].shape[1])

    def _build_split_mask(self, split: str) -> np.ndarray:
        dates = self.meta["date_ymd"].to_numpy()

        if split == "all":
            return np.ones(len(dates), dtype=bool)

        if split == "train":
            return dates <= TRAIN_END_DATE

        if split == "valid":
            return (dates > TRAIN_END_DATE) & (dates <= VALID_END_DATE)

        if split == "test":
            return dates > VALID_END_DATE

        raise ValueError(split)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row_idx = int(self.indices[idx])

        x_tokens: Dict[str, torch.Tensor] = {}
        y_tokens: Dict[str, torch.Tensor] = {}

        for group in self.groups:
            arr = self.tokens_npz[group][row_idx].astype(np.int64)

            x_tokens[group] = torch.from_numpy(arr[:-1].copy()).long()
            y_tokens[group] = torch.from_numpy(arr[1:].copy()).long()

        row = self.meta.row(row_idx, named=True)

        labels = {
            "shock": int(row.get("label_shock_within_window", 0) or 0),
            "abs_shock_move_pts": _safe_float(row.get("abs_shock_move_pts")),
            "vel_int_score": _safe_float(row.get("vel_int_score")),
            "future_mfe_10s": _safe_float(row.get("future_mfe_10s")),
            "future_mae_10s": _safe_float(row.get("future_mae_10s")),
            "vac_vacuum_score": _safe_float(row.get("vac_vacuum_score")),
            "res_resilience_score_3s": _safe_float(row.get("res_resilience_score_3s")),
            "res_resilience_composite": _safe_float(row.get("res_resilience_composite")),
        }

        meta = {
            "sample_id": int(row.get("sample_id", row_idx)),
            "sample_type": row.get("sample_type"),
            "date_ymd": row.get("date_ymd"),
            "ts": str(row.get("ts")),
            "direction": row.get("direction"),
            "model_name": row.get("model_name"),
        }

        return {
            "x_tokens": x_tokens,
            "y_tokens": y_tokens,
            "labels": labels,
            "meta": meta,
        }


def _safe_float(x: Any) -> float:
    try:
        if x is None:
            return float("nan")
        return float(x)
    except Exception:
        return float("nan")


def shockfm_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    groups = list(batch[0]["x_tokens"].keys())

    x_tokens = {
        g: torch.stack([item["x_tokens"][g] for item in batch], dim=0)
        for g in groups
    }

    y_tokens = {
        g: torch.stack([item["y_tokens"][g] for item in batch], dim=0)
        for g in groups
    }

    labels = {}

    label_keys = batch[0]["labels"].keys()
    for k in label_keys:
        vals = [item["labels"][k] for item in batch]
        if k == "shock":
            labels[k] = torch.tensor(vals, dtype=torch.long)
        else:
            labels[k] = torch.tensor(vals, dtype=torch.float32)

    meta = [item["meta"] for item in batch]

    return {
        "x_tokens": x_tokens,
        "y_tokens": y_tokens,
        "labels": labels,
        "meta": meta,
    }


def make_datasets(
    groups: Optional[List[str]] = None,
    max_train_rows: Optional[int] = None,
    max_valid_rows: Optional[int] = None,
    max_test_rows: Optional[int] = None,
) -> Tuple[ShockFMTokensDataset, ShockFMTokensDataset, ShockFMTokensDataset]:
    train_ds = ShockFMTokensDataset(
        split="train",
        groups=groups,
        max_rows=max_train_rows,
    )

    valid_ds = ShockFMTokensDataset(
        split="valid",
        groups=groups,
        max_rows=max_valid_rows,
    )

    test_ds = ShockFMTokensDataset(
        split="test",
        groups=groups,
        max_rows=max_test_rows,
    )

    return train_ds, valid_ds, test_ds


if __name__ == "__main__":
    from torch.utils.data import DataLoader

    ds = ShockFMTokensDataset(split="train", max_rows=1000)

    print("Rows:", len(ds))
    print("Groups:", ds.groups)
    print("Seq len:", ds.seq_len)
    print("Vocab sizes:", ds.group_vocab_sizes)

    sample = ds[0]
    print("\nSingle sample:")
    for g, x in sample["x_tokens"].items():
        print(g, x.shape, x.min().item(), x.max().item())

    dl = DataLoader(
        ds,
        batch_size=16,
        shuffle=True,
        collate_fn=shockfm_collate,
    )

    batch = next(iter(dl))

    print("\nBatch:")
    for g, x in batch["x_tokens"].items():
        print(g, x.shape)

    print("Labels:", {k: v.shape for k, v in batch["labels"].items()})