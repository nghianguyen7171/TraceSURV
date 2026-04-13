"""
TraceSURV — core model architecture.

Three-stream cross-attention survival network that jointly models:
  1. Temporal self-attention   — time steps as tokens
  2. Feature self-attention    — features as tokens (admission / mean / last stats)
  3. Cross-attention           — temporal context attends over feature encodings
                                  → interpretable per-patient feature-importance vector

Reference: see paper for full architectural description.
"""

import torch
import torch.nn as nn
import numpy as np


class TraceSURV(nn.Module):
    """
    TraceSURV: Temporal Representation Attentive Cross-Encoders for Survival Prediction.

    Parameters
    ----------
    input_dim : int
        Number of clinical features (D). Default: 28.
    d_model : int
        Embedding dimension for all transformer streams. Default: 32.
    n_heads : int
        Number of attention heads (must divide d_model). Default: 4.
    n_layers : int
        Number of transformer encoder layers per stream. Default: 2.
    dropout : float
        Dropout probability. Default: 0.2.
    max_seq : int
        Maximum sequence length (padding target T). Default: 100.
    """

    def __init__(
        self,
        input_dim: int = 28,
        d_model: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.2,
        max_seq: int = 100,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.max_seq = max_seq

        # ── Stream 1: Temporal self-attention ─────────────────────────────────
        self.time_embed = nn.Linear(input_dim, d_model)
        self.time_pos = nn.Embedding(max_seq, d_model)
        time_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,          # pre-norm for training stability
        )
        self.time_encoder = nn.TransformerEncoder(time_layer, num_layers=n_layers)
        self.time_drop = nn.Dropout(dropout)

        # ── Stream 2: Feature self-attention ──────────────────────────────────
        # Each feature token: (admission, temporal mean, last valid) → 3 scalars
        self.feat_embed = nn.Linear(3, d_model)
        self.feat_pos = nn.Embedding(input_dim, d_model)
        feat_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.feat_encoder = nn.TransformerEncoder(feat_layer, num_layers=n_layers)
        self.feat_drop = nn.Dropout(dropout)

        # ── Stream 3: Cross-attention (temporal context → feature encodings) ──
        # Query = pooled temporal representation  (B, 1, d_model)
        # Key / Value = feature token encodings   (B, D, d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        # ── Survival prediction head ───────────────────────────────────────────
        self.fusion = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        return_attention: bool = False,
    ):
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor, shape (B, T, D)
            Normalised input sequences (padded to T).
        lengths : torch.Tensor, shape (B,), dtype int64
            Valid (non-padded) sequence lengths per patient.
        return_attention : bool
            If True, also return cross-attention weights (B, D).

        Returns
        -------
        risk : torch.Tensor, shape (B,)
            Log-risk scores (higher = higher risk).
        attn_weights : torch.Tensor, shape (B, D)   [only if return_attention=True]
            Per-patient feature importance from the cross-attention module.
        """
        B, T, D = x.shape
        dev = x.device

        # Padding mask: True = PAD position (ignored by transformer)
        pad_mask = (
            torch.arange(T, device=dev).unsqueeze(0) >= lengths.to(dev).unsqueeze(1)
        )  # (B, T)
        valid_f = (~pad_mask).float()  # (B, T)

        # ── Stream 1: Temporal Transformer ────────────────────────────────────
        pos_ids = torch.arange(T, device=dev).unsqueeze(0).expand(B, -1)
        h_t = self.time_embed(x) + self.time_pos(pos_ids)       # (B, T, d)
        h_t = h_t.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        h_t = self.time_encoder(h_t, src_key_padding_mask=pad_mask)
        # Masked mean-pool over valid time steps
        h_t_pool = (h_t * valid_f.unsqueeze(-1)).sum(1) / \
                   valid_f.sum(1, keepdim=True).clamp(min=1)     # (B, d)
        h_t_pool = self.time_drop(h_t_pool)

        # ── Stream 2: Feature Transformer ─────────────────────────────────────
        x_adm  = x[:, 0, :]                                      # (B, D)
        x_mean = (x * valid_f.unsqueeze(-1)).sum(1) / \
                 valid_f.sum(1, keepdim=True).clamp(min=1)        # (B, D)
        last_idx = (lengths - 1).clamp(min=0)
        x_last   = x[torch.arange(B, device=dev), last_idx, :]   # (B, D)

        feat_stats = torch.stack([x_adm, x_mean, x_last], dim=-1)  # (B, D, 3)
        feat_ids   = torch.arange(D, device=dev).unsqueeze(0).expand(B, -1)
        h_f        = self.feat_embed(feat_stats) + self.feat_pos(feat_ids)  # (B, D, d)
        h_f        = self.feat_encoder(h_f)                        # (B, D, d)
        h_f_pool   = self.feat_drop(h_f.mean(dim=1))               # (B, d)

        # ── Stream 3: Cross-attention ──────────────────────────────────────────
        query = h_t_pool.unsqueeze(1)                             # (B, 1, d)
        h_cross, cross_w = self.cross_attn(
            query, h_f, h_f,
            need_weights=True,
            average_attn_weights=True,
        )
        h_cross = h_cross.squeeze(1)                              # (B, d)

        # ── Fusion + risk score ────────────────────────────────────────────────
        h_fused = torch.cat([h_t_pool, h_f_pool, h_cross], dim=-1)  # (B, 3d)
        risk = self.fusion(h_fused).squeeze(-1)                      # (B,)

        if return_attention:
            return risk, cross_w.squeeze(1)   # cross_w: (B, D)
        return risk


def cox_ph_loss(risk: torch.Tensor, t: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """
    Negative partial log-likelihood (Breslow approximation for ties).

    Parameters
    ----------
    risk : (B,)  log-risk scores
    t    : (B,)  observed times
    e    : (B,)  event indicators (1 = event, 0 = censored)
    """
    order = torch.argsort(t, descending=True)
    risk_ord = risk[order]
    e_ord = e[order]
    log_cs_exp = torch.logcumsumexp(risk_ord, dim=0)
    nll = -torch.sum(e_ord * (risk_ord - log_cs_exp))
    return nll / e_ord.sum().clamp(min=1.0)
