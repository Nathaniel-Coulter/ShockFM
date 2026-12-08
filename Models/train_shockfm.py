# train_shockfm.py

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any
import json
import time

import torch
from torch.utils.data import DataLoader

from shockfm_dataset import ShockFMTokensDataset, shockfm_collate
from shockfm_model import ShockFM, ShockFMConfig


# ============================================================
# Paths
# ============================================================

DATASET_DIR = Path(
    r"C:\Users\hocke\Desktop\quant_portfolio_scaffold\futures_research\data\processed\shockfm_dataset"
)

OUT_DIR = Path(
    r"C:\Users\hocke\Desktop\quant_portfolio_scaffold\futures_research\outputs\shockfm_training"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_OUT = OUT_DIR / "shockfm_best.pt"
LAST_CHECKPOINT_OUT = OUT_DIR / "shockfm_last.pt"
TRAIN_LOG_OUT = OUT_DIR / "training_log.jsonl"


# ============================================================
# Config
# ============================================================

GROUPS = [
    "price_activity",
    "event_intensity",
    # These are currently constant in your token diagnostics, so skip for v1.
    # "flow",
    # "book_activity",
    "spread_microprice",
    # l1_depth is currently constant too, skip for v1.
    # "l1_depth",
]

BATCH_SIZE = 128
EPOCHS = 10
LR = 3e-4
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
NUM_WORKERS = 0

D_MODEL = 256
N_LAYERS = 6
N_HEADS = 8
D_FF = 1024
DROPOUT = 0.10

MAX_TRAIN_ROWS = None
MAX_VALID_ROWS = None

USE_AMP = True
SAVE_EVERY_EPOCH = True


# ============================================================
# Helpers
# ============================================================

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        "x_tokens": {k: v.to(device, non_blocking=True) for k, v in batch["x_tokens"].items()},
        "y_tokens": {k: v.to(device, non_blocking=True) for k, v in batch["y_tokens"].items()},
        "labels": batch["labels"],
        "meta": batch["meta"],
    }


def append_log(row: Dict[str, Any]) -> None:
    with open(TRAIN_LOG_OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")


def save_checkpoint(
    path: Path,
    model: ShockFM,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler | None,
    cfg: ShockFMConfig,
    epoch: int,
    best_valid_loss: float,
) -> None:
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "config": cfg.__dict__,
        "epoch": epoch,
        "best_valid_loss": best_valid_loss,
        "groups": GROUPS,
    }
    torch.save(payload, path)


def run_epoch(
    *,
    model: ShockFM,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler | None,
    train: bool,
) -> Dict[str, float]:
    model.train(train)

    total_loss = 0.0
    n_batches = 0
    part_sums: Dict[str, float] = {}

    for batch_i, batch in enumerate(loader, start=1):
        batch = move_batch_to_device(batch, device)

        if train:
            assert optimizer is not None
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            with torch.cuda.amp.autocast(enabled=(USE_AMP and device.type == "cuda")):
                logits = model(batch["x_tokens"])
                loss, parts = model.loss(logits, batch["y_tokens"])

            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                    optimizer.step()

        total_loss += float(loss.detach().cpu())
        n_batches += 1

        for k, v in parts.items():
            part_sums[k] = part_sums.get(k, 0.0) + float(v)

        if train and batch_i % 100 == 0:
            print(f"  batch {batch_i:5d} | loss={total_loss / n_batches:.5f}")

    out = {
        "loss": total_loss / max(n_batches, 1),
        "n_batches": float(n_batches),
    }

    for k, v in part_sums.items():
        out[k] = v / max(n_batches, 1)

    return out


# ============================================================
# Main
# ============================================================

def main() -> None:
    device = get_device()

    print("\n------------------------------------------------------")
    print("Train ShockFM")
    print("------------------------------------------------------")
    print(f"Device        : {device}")

    if device.type == "cuda":
        print(f"CUDA device   : {torch.cuda.get_device_name(0)}")
        print(f"CUDA capability: {torch.cuda.get_device_capability(0)}")

    train_ds = ShockFMTokensDataset(
        split="train",
        groups=GROUPS,
        max_rows=MAX_TRAIN_ROWS,
    )
    valid_ds = ShockFMTokensDataset(
        split="valid",
        groups=GROUPS,
        max_rows=MAX_VALID_ROWS,
    )

    print(f"Train rows    : {len(train_ds):,}")
    print(f"Valid rows    : {len(valid_ds):,}")
    print(f"Groups        : {GROUPS}")
    print(f"Seq len       : {train_ds.seq_len}")

    group_vocab_sizes = {
        g: int(train_ds.group_vocab_sizes[g])
        for g in GROUPS
    }

    print("\nVocab sizes:")
    for g, v in group_vocab_sizes.items():
        print(f"  {g:20s}: {v:,}")

    cfg = ShockFMConfig(
        group_vocab_sizes=group_vocab_sizes,
        groups=GROUPS,
        seq_len=train_ds.seq_len - 1,
        d_model=D_MODEL,
        n_layers=N_LAYERS,
        n_heads=N_HEADS,
        d_ff=D_FF,
        dropout=DROPOUT,
    )

    model = ShockFM(cfg).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\nParams        : {n_params:,}")
    print(f"Trainable     : {n_trainable:,}")

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        collate_fn=shockfm_collate,
        drop_last=True,
    )

    valid_loader = DataLoader(
        valid_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        collate_fn=shockfm_collate,
        drop_last=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.95),
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(USE_AMP and device.type == "cuda"))

    best_valid_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        print(f"\nEpoch {epoch}/{EPOCHS}")

        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            train=True,
        )

        valid_metrics = run_epoch(
            model=model,
            loader=valid_loader,
            optimizer=None,
            device=device,
            scaler=None,
            train=False,
        )

        dt = time.time() - t0

        print(
            f"Epoch {epoch} done | "
            f"train_loss={train_metrics['loss']:.5f} | "
            f"valid_loss={valid_metrics['loss']:.5f} | "
            f"time={dt:.1f}s"
        )

        log_row = {
            "epoch": epoch,
            "seconds": dt,
            "train": train_metrics,
            "valid": valid_metrics,
            "groups": GROUPS,
            "device": str(device),
            "n_params": n_params,
        }
        append_log(log_row)

        save_checkpoint(
            LAST_CHECKPOINT_OUT,
            model,
            optimizer,
            scaler,
            cfg,
            epoch,
            best_valid_loss,
        )

        if valid_metrics["loss"] < best_valid_loss:
            best_valid_loss = valid_metrics["loss"]
            save_checkpoint(
                CHECKPOINT_OUT,
                model,
                optimizer,
                scaler,
                cfg,
                epoch,
                best_valid_loss,
            )
            print(f"  saved best checkpoint: {CHECKPOINT_OUT}")

        elif SAVE_EVERY_EPOCH:
            epoch_path = OUT_DIR / f"shockfm_epoch_{epoch:03d}.pt"
            save_checkpoint(
                epoch_path,
                model,
                optimizer,
                scaler,
                cfg,
                epoch,
                best_valid_loss,
            )

    print("\nDone.")
    print(f"Best valid loss: {best_valid_loss:.5f}")
    print(f"Best checkpoint: {CHECKPOINT_OUT}")
    print(f"Last checkpoint: {LAST_CHECKPOINT_OUT}")
    print(f"Train log      : {TRAIN_LOG_OUT}")


if __name__ == "__main__":
    main()