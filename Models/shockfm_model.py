# shockfm_model.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ShockFMConfig:
    group_vocab_sizes: Dict[str, int]
    groups: List[str]

    seq_len: int = 79
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1024
    dropout: float = 0.10

    tie_group_embeddings: bool = False


class ShockFM(nn.Module):
    """
    Decoder-only causal Transformer over grouped microstructure tokens.

    Input:
        x_tokens[group] -> LongTensor [batch, seq_len]

    Output:
        logits[group] -> FloatTensor [batch, seq_len, vocab_size]
    """

    def __init__(self, cfg: ShockFMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.groups = list(cfg.groups)

        self.embeddings = nn.ModuleDict({
            g: nn.Embedding(cfg.group_vocab_sizes[g], cfg.d_model)
            for g in self.groups
        })

        self.group_norm = nn.LayerNorm(cfg.d_model)

        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer=layer,
            num_layers=cfg.n_layers,
        )

        self.final_norm = nn.LayerNorm(cfg.d_model)

        self.heads = nn.ModuleDict({
            g: nn.Linear(cfg.d_model, cfg.group_vocab_sizes[g], bias=False)
            for g in self.groups
        })

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        return torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
            diagonal=1,
        )

    def forward(self, x_tokens: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        first = x_tokens[self.groups[0]]
        batch_size, seq_len = first.shape
        device = first.device

        x = 0.0
        for g in self.groups:
            x = x + self.embeddings[g](x_tokens[g])

        x = x / (len(self.groups) ** 0.5)
        x = self.group_norm(x)

        pos = torch.arange(seq_len, device=device).unsqueeze(0)
        x = x + self.pos_emb(pos)
        x = self.drop(x)

        mask = self._causal_mask(seq_len, device)
        h = self.transformer(x, mask=mask)
        h = self.final_norm(h)

        return {
            g: self.heads[g](h)
            for g in self.groups
        }

    def loss(
        self,
        logits: Dict[str, torch.Tensor],
        y_tokens: Dict[str, torch.Tensor],
        loss_weights: Optional[Dict[str, float]] = None,
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        total = None
        parts: Dict[str, float] = {}

        for g in self.groups:
            weight = 1.0 if loss_weights is None else float(loss_weights.get(g, 1.0))

            lg = logits[g]
            yt = y_tokens[g]

            loss_g = F.cross_entropy(
                lg.reshape(-1, lg.shape[-1]),
                yt.reshape(-1),
            )

            weighted = weight * loss_g
            total = weighted if total is None else total + weighted
            parts[f"loss_{g}"] = float(loss_g.detach().cpu())

        assert total is not None
        parts["loss_total"] = float(total.detach().cpu())
        return total, parts

    @torch.no_grad()
    def extract_last_hidden(self, x_tokens: Dict[str, torch.Tensor]) -> torch.Tensor:
        first = x_tokens[self.groups[0]]
        batch_size, seq_len = first.shape
        device = first.device

        x = 0.0
        for g in self.groups:
            x = x + self.embeddings[g](x_tokens[g])

        x = x / (len(self.groups) ** 0.5)
        x = self.group_norm(x)

        pos = torch.arange(seq_len, device=device).unsqueeze(0)
        x = x + self.pos_emb(pos)

        mask = self._causal_mask(seq_len, device)
        h = self.transformer(x, mask=mask)
        h = self.final_norm(h)

        return h[:, -1, :]