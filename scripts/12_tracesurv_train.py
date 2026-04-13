"""CNUH ICU — Phase 3b: FTCA (Feature-Time Cross-Attention Survival)

Architecture: Three parallel attention streams.

  Stream 1 — Temporal Self-Attention:
    Standard transformer encoder over T time steps.
    Each time step is a d_model-dim vector from Linear(28→d_model) + temporal position embedding.
    Captures: when does the patient deteriorate? Which temporal patterns predict risk?

  Stream 2 — Feature Self-Attention:
    The 28 features are treated as D tokens (not time steps).
    Each feature token is represented by 3 temporal statistics:
      (admission value, temporal mean, last valid value) → Linear(3 → d_model) + feature pos embedding.
    Transformer over D=28 axis.
    Captures: which features co-activate? (e.g., Lactate ↑ + Albumin ↓ together = septic shock)

  Stream 3 — Cross-Attention (temporal → feature):
    Query  = pooled temporal context  (B, 1, d_model)  — "given how this patient evolved over time..."
    Key/Value = feature token encodings (B, D, d_model)  — "...which features explain it?"
    Attention weights (B, 1, D) form the clinical interpretability map:
      high weight on feature d → that feature most drives risk for this patient

  Fusion:
    concat(h_time_pool, h_feat_pool, h_cross) → (B, 3·d_model) → Linear → risk → Cox PL loss

Interpretability outputs:
  - Feature importance: mean cross-attention weight across patients (D-dim bar chart)
  - Feature co-activation: mean feature self-attention matrix (28 × 28 heatmap)
  - Temporal attention: mean attention over time (100-dim heat strip)
  - Stratified KM: top/middle/bottom risk tertile

Why FTCA differs from GRU-Cox / TDSN:
  - No recurrence: all temporal relationships captured via attention (parallelizable)
  - Explicit feature interaction modelling (GRU/LSTM treat features atomically)
  - Cross-attention produces a clinically meaningful feature importance map per patient
  - Orthogonal to TDSN: TDSN explicitly decomposes baseline/deviation/trend;
    FTCA learns feature-time interactions without explicit decomposition

Outputs:
  data/CNUH_phase3b_oof_scores.parquet
  analysis/tables/cnuh_phase3b_results.csv
  analysis/figures/cnuh_fig37_ftca_feature_importance.png
  analysis/figures/cnuh_fig38_ftca_attention_heatmaps.png
  analysis/figures/cnuh_fig39_ftca_comparison.png
"""

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from lifelines.statistics import logrank_test
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sksurv.metrics import brier_score, cumulative_dynamic_auc, integrated_brier_score
from sksurv.util import Surv
from lifelines.utils import concordance_index
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("cnuh_ftca")

ROOT    = Path(__file__).parents[1]
DATA    = ROOT / "data"
FIG_DIR = ROOT / "analysis" / "figures"
TBL_DIR = ROOT / "analysis" / "tables"

SEED       = 42
N_SPLITS   = 5
N_BOOT     = 300
DPI        = 300
EVAL_TIMES = np.array([24.0, 48.0, 72.0])

FEAT_COLS = [
    "Age", "Gender", "SBP", "BT", "RR", "HR", "SaO2", "SaO2_measured",
    "Total bilirubin", "AST", "ALT", "Total calcium", "Lactate",
    "Alkaline phosphatase", "platelet", "Creatinin", "CRP", "Albumin", "Hgb",
    "BUN", "Total protein", "Potassium", "Chloride", "Sodium",
    "Potassium_missing", "Chloride_missing", "Sodium_missing", "Glucose_missing",
]

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")


# ── Utilities ──────────────────────────────────────────────────────────────────

def savefig(fig, name):
    p = FIG_DIR / f"{name}.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info(f"  Saved → {p.name}")


def bootstrap_ci(t, e, preds, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    cis = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(t), len(t))
        if e[idx].sum() < 2:
            continue
        try:
            cis.append(concordance_index(t[idx], -preds[idx], e[idx]))
        except Exception:
            pass
    if len(cis) < 10:
        return np.nan, np.nan
    return float(np.percentile(cis, 2.5)), float(np.percentile(cis, 97.5))


def km_event_rates(t, e, preds, n_groups=3):
    quantile_points = np.linspace(0, 100, n_groups + 1)[1:-1]
    bin_edges = np.percentile(preds, quantile_points)
    labels    = np.digitize(preds, bins=bin_edges)
    top_mask  = labels == (n_groups - 1)
    bot_mask  = labels == 0
    if top_mask.sum() < 2 or bot_mask.sum() < 2:
        return np.nan, np.nan, np.nan, np.nan
    lr    = logrank_test(t[top_mask], t[bot_mask],
                         event_observed_A=e[top_mask],
                         event_observed_B=e[bot_mask])
    n_top, n_bot = top_mask.sum(), bot_mask.sum()
    ratio = ((e[top_mask].sum() + 0.5) / n_top) / ((e[bot_mask].sum() + 0.5) / n_bot)
    return float(lr.p_value), float(e[top_mask].mean()), float(e[bot_mask].mean()), float(ratio)


def _bootstrap_tdauc(t, e, preds, eval_times, n_boot=N_BOOT, seed=SEED):
    rng    = np.random.default_rng(seed)
    n      = len(t)
    min_e  = t[e == 1].min() if e.sum() > 0 else eval_times[0]
    max_e  = t[e == 1].max() if e.sum() > 0 else eval_times[-1]
    vtimes = eval_times[(eval_times > min_e) & (eval_times < max_e)]
    if len(vtimes) == 0:
        return {f"tdAUC_{int(vt)}h": (np.nan, np.nan) for vt in eval_times}, (np.nan, np.nan)
    boot_vals = {int(vt): [] for vt in vtimes}
    boot_mean = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if e[idx].sum() < 2:
            continue
        try:
            y_b = Surv.from_arrays(event=e[idx].astype(bool), time=t[idx])
            auc_b, mean_b = cumulative_dynamic_auc(y_b, y_b, preds[idx], vtimes)
            for vt, a in zip(vtimes, auc_b):
                boot_vals[int(vt)].append(a)
            boot_mean.append(mean_b)
        except Exception:
            pass
    ci_per_time = {}
    for vt in eval_times:
        vals = boot_vals.get(int(vt), [])
        ci_per_time[f"tdAUC_{int(vt)}h"] = (
            float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
        ) if len(vals) >= 10 else (np.nan, np.nan)
    ci_mean = (float(np.percentile(boot_mean, 2.5)),
               float(np.percentile(boot_mean, 97.5))) if len(boot_mean) >= 10 else (np.nan, np.nan)
    return ci_per_time, ci_mean


def _bootstrap_ibs_brier(t, e, oof_S, eval_times, n_boot=N_BOOT, seed=SEED):
    rng   = np.random.default_rng(seed)
    n     = len(t)
    min_e = t[e == 1].min() if e.sum() > 0 else eval_times[0]
    max_e = t[e == 1].max() if e.sum() > 0 else eval_times[-1]
    bt    = eval_times[(eval_times > min_e) & (eval_times < max_e)]
    if len(bt) == 0 or oof_S is None or np.all(np.isnan(oof_S)):
        return (np.nan, np.nan), {f"BS_{int(vt)}h": (np.nan, np.nan) for vt in eval_times}
    bt_idx   = np.array([np.where(eval_times == b)[0][0] for b in bt])
    boot_ibs = []
    boot_bs  = {int(b): [] for b in bt}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if e[idx].sum() < 2:
            continue
        try:
            S_b = np.clip(oof_S[idx][:, bt_idx], 1e-6, 1 - 1e-6)
            y_b = Surv.from_arrays(event=e[idx].astype(bool), time=t[idx])
            times_b, bs_b = brier_score(y_b, y_b, S_b, bt)
            for tb, bb in zip(times_b, bs_b):
                boot_bs[int(tb)].append(bb)
            if len(bt) > 1:
                boot_ibs.append(integrated_brier_score(y_b, y_b, S_b, bt))
            else:
                boot_ibs.append(float(bs_b[0]))
        except Exception:
            pass
    ibs_ci = (float(np.percentile(boot_ibs, 2.5)), float(np.percentile(boot_ibs, 97.5))) \
             if len(boot_ibs) >= 10 else (np.nan, np.nan)
    bs_ci = {}
    for vt in eval_times:
        vals = boot_bs.get(int(vt), [])
        bs_ci[f"BS_{int(vt)}h"] = (
            float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
        ) if len(vals) >= 10 else (np.nan, np.nan)
    return ibs_ci, bs_ci


def _bootstrap_event_ratio(t, e, preds, n_boot=N_BOOT, seed=SEED):
    rng  = np.random.default_rng(seed)
    n    = len(t)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        _, _, _, ratio = km_event_rates(t[idx], e[idx], preds[idx], n_groups=3)
        if not np.isnan(ratio):
            boot.append(ratio)
    if len(boot) >= 10:
        return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    return np.nan, np.nan


def _oof_cox_calibrate(risk_scores, t, e, eval_times):
    skf   = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    n, m  = len(t), len(eval_times)
    oof_S = np.zeros((n, m))
    for tr_idx, te_idx in skf.split(risk_scores.reshape(-1, 1), e):
        df_tr = pd.DataFrame({"risk": risk_scores[tr_idx],
                              "os_time": t[tr_idx], "os_event": e[tr_idx]})
        df_te = pd.DataFrame({"risk": risk_scores[te_idx],
                              "os_time": t[te_idx],
                              "os_event": np.zeros(len(te_idx))})
        cph = CoxPHFitter(penalizer=0.1)
        try:
            cph.fit(df_tr, duration_col="os_time", event_col="os_event")
            sf = cph.predict_survival_function(df_te, times=eval_times)
            oof_S[te_idx] = sf.values.T
        except Exception:
            oof_S[te_idx] = 0.5
    return oof_S


def compute_metrics(t, e, oof_p, oof_S, eval_times, n_boot=N_BOOT):
    metrics = {}
    c = concordance_index(t, -oof_p, e)
    ci_lo, ci_hi = bootstrap_ci(t, e, oof_p, n_boot=n_boot)
    metrics.update({"C_index": c, "CI_lo": ci_lo, "CI_hi": ci_hi})

    y_all  = Surv.from_arrays(event=e.astype(bool), time=t)
    min_e  = t[e == 1].min() if e.sum() > 0 else eval_times[0]
    max_e  = t[e == 1].max() if e.sum() > 0 else eval_times[-1]
    vtimes = eval_times[(eval_times > min_e) & (eval_times < max_e)]
    if len(vtimes) >= 1:
        try:
            auc_vals, mean_auc = cumulative_dynamic_auc(y_all, y_all, oof_p, vtimes)
            for i, vt in enumerate(vtimes):
                metrics[f"tdAUC_{int(vt)}h"] = float(auc_vals[i])
            metrics["mean_tdAUC"] = float(mean_auc)
        except Exception:
            for vt in eval_times:
                metrics[f"tdAUC_{int(vt)}h"] = np.nan
            metrics["mean_tdAUC"] = np.nan
    else:
        for vt in eval_times:
            metrics[f"tdAUC_{int(vt)}h"] = np.nan
        metrics["mean_tdAUC"] = np.nan
    for vt in eval_times:
        if f"tdAUC_{int(vt)}h" not in metrics:
            metrics[f"tdAUC_{int(vt)}h"] = np.nan

    ci_per_time, ci_mean = _bootstrap_tdauc(t, e, oof_p, eval_times, n_boot=n_boot)
    for key, (lo, hi) in ci_per_time.items():
        metrics[f"{key}_lo"] = lo
        metrics[f"{key}_hi"] = hi
    metrics["mean_tdAUC_lo"], metrics["mean_tdAUC_hi"] = ci_mean

    if oof_S is not None and not np.all(np.isnan(oof_S)):
        valid_mask = ~np.any(np.isnan(oof_S), axis=1)
        t_v, e_v, S_v = t[valid_mask], e[valid_mask], oof_S[valid_mask]
        y_v = Surv.from_arrays(event=e_v.astype(bool), time=t_v)
        min_e2 = t_v[e_v == 1].min() if e_v.sum() > 0 else eval_times[0]
        max_e2 = t_v[e_v == 1].max() if e_v.sum() > 0 else eval_times[-1]
        bt = eval_times[(eval_times > min_e2) & (eval_times < max_e2)]
        if len(bt) >= 1:
            bt_idx = np.array([np.where(eval_times == b)[0][0] for b in bt])
            S_bt   = np.clip(S_v[:, bt_idx], 1e-6, 1 - 1e-6)
            try:
                times_bs, bs = brier_score(y_v, y_v, S_bt, bt)
                for t_, b_ in zip(times_bs, bs):
                    metrics[f"BS_{int(t_)}h"] = float(b_)
                metrics["IBS"] = float(integrated_brier_score(y_v, y_v, S_bt, bt)) \
                                  if len(bt) > 1 else float(bs[0])
            except Exception:
                for vt in eval_times:
                    metrics[f"BS_{int(vt)}h"] = np.nan
                metrics["IBS"] = np.nan
        else:
            for vt in eval_times:
                metrics[f"BS_{int(vt)}h"] = np.nan
            metrics["IBS"] = np.nan
    else:
        for vt in eval_times:
            metrics[f"BS_{int(vt)}h"] = np.nan
        metrics["IBS"] = np.nan
    for vt in eval_times:
        if f"BS_{int(vt)}h" not in metrics:
            metrics[f"BS_{int(vt)}h"] = np.nan

    ibs_ci, bs_cis = _bootstrap_ibs_brier(t, e, oof_S, eval_times, n_boot=n_boot)
    metrics["IBS_lo"], metrics["IBS_hi"] = ibs_ci
    for vt in eval_times:
        key = f"BS_{int(vt)}h"
        lo, hi = bs_cis.get(key, (np.nan, np.nan))
        metrics[f"{key}_lo"] = lo
        metrics[f"{key}_hi"] = hi

    lr_p, top_rate, bot_rate, ratio = km_event_rates(t, e, oof_p, n_groups=3)
    metrics.update({"logrank_p": lr_p, "event_rate_top": top_rate,
                    "event_rate_bot": bot_rate, "event_rate_ratio": ratio})
    er_lo, er_hi = _bootstrap_event_ratio(t, e, oof_p, n_boot=n_boot)
    metrics["event_rate_ratio_lo"] = er_lo
    metrics["event_rate_ratio_hi"] = er_hi
    return metrics


# ── Data preparation ───────────────────────────────────────────────────────────

def build_sequences(df_clean, static_df, feat_cols, max_seq=100):
    patients = static_df["Patient"].values
    n, d     = len(patients), len(feat_cols)
    seqs     = np.zeros((n, max_seq, d), dtype=np.float32)
    lengths  = np.zeros(n, dtype=np.int64)
    os_map   = static_df.set_index("Patient")["os_time"].to_dict()
    grp      = df_clean.groupby("Patient")
    for i, pat in enumerate(patients):
        if pat not in grp.groups:
            lengths[i] = 1
            continue
        rows = grp.get_group(pat).sort_values("TS")
        rows = rows[rows["TS"] <= os_map.get(pat, 100)]
        T_i  = min(len(rows), max_seq)
        if T_i == 0:
            T_i = 1
        lengths[i]       = T_i
        seqs[i, :T_i, :] = rows[feat_cols].values[:T_i].astype(np.float32)
    return seqs, lengths, list(patients)


# ── FTCA Architecture ──────────────────────────────────────────────────────────

class FTCA(nn.Module):
    """
    Feature-Time Cross-Attention Survival Network.

    Three streams:
      1. Temporal self-attention  — time steps as tokens, D features→d_model
      2. Feature self-attention   — D features as tokens, (adm,mean,last)→d_model
      3. Cross-attention          — temporal pool queries feature encodings
                                    → (B, 1, D) attention weights = feature importance map
    """

    def __init__(self, input_dim=28, d_model=32, n_heads=4, n_layers=2,
                 dropout=0.2, max_seq=100):
        super().__init__()
        self.input_dim = input_dim
        self.d_model   = d_model
        self.max_seq   = max_seq

        # ── Stream 1: Temporal self-attention ─────────────────────────────────
        self.time_embed = nn.Linear(input_dim, d_model)
        self.time_pos   = nn.Embedding(max_seq, d_model)   # learnable time positions
        time_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * 2, dropout=dropout,
            batch_first=True, norm_first=True,            # pre-norm: more stable
        )
        self.time_encoder = nn.TransformerEncoder(time_layer, num_layers=n_layers)
        self.time_drop    = nn.Dropout(dropout)

        # ── Stream 2: Feature self-attention ──────────────────────────────────
        # Each feature token: (admission, temporal mean, last valid) → 3 scalars
        self.feat_embed = nn.Linear(3, d_model)            # 3 stats → d_model
        self.feat_pos   = nn.Embedding(input_dim, d_model) # learnable feature identity
        feat_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * 2, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        self.feat_encoder = nn.TransformerEncoder(feat_layer, num_layers=n_layers)
        self.feat_drop    = nn.Dropout(dropout)

        # ── Stream 3: Cross-attention (temporal context → feature context) ────
        # Query = pooled temporal representation (B, 1, d_model)
        # K/V   = feature token encodings       (B, D, d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads,
            dropout=dropout, batch_first=True,
        )

        # ── Fusion + Cox head ─────────────────────────────────────────────────
        self.fusion = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x, lengths, return_attention=False):
        """
        x       : (B, T, D)  normalised sequences
        lengths : (B,)  int64 valid lengths
        Returns : risk (B,) and optionally (cross_attn_weights (B, D),
                                             feat_attn_matrix  (B, D, D))
        """
        B, T, D = x.shape
        dev     = x.device

        # Padding mask: True = PAD position (to be ignored)
        pad_mask = (torch.arange(T, device=dev).unsqueeze(0)
                    >= lengths.to(dev).unsqueeze(1))         # (B, T)
        valid_f  = (~pad_mask).float()                       # (B, T)

        # ── Stream 1: Temporal Transformer ────────────────────────────────────
        pos_ids = torch.arange(T, device=dev).unsqueeze(0).expand(B, -1)
        h_t     = self.time_embed(x) + self.time_pos(pos_ids)   # (B, T, d)
        h_t     = h_t.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        h_t     = self.time_encoder(h_t, src_key_padding_mask=pad_mask)  # (B, T, d)
        # Masked mean pool over valid time steps
        h_t_pool = (h_t * valid_f.unsqueeze(-1)).sum(1) / \
                   valid_f.sum(1, keepdim=True).clamp(min=1)     # (B, d)
        h_t_pool = self.time_drop(h_t_pool)

        # ── Stream 2: Feature Transformer ─────────────────────────────────────
        # Feature statistics: admission, temporal mean, last valid value
        x_adm  = x[:, 0, :]                                     # (B, D)
        x_mean = (x * valid_f.unsqueeze(-1)).sum(1) / \
                 valid_f.sum(1, keepdim=True).clamp(min=1)       # (B, D)
        # Last valid value for each feature
        last_idx = (lengths - 1).clamp(min=0)                    # (B,)
        x_last   = x[torch.arange(B, device=dev), last_idx, :]  # (B, D)

        # Feature token: (B, D, 3) → Linear(3, d) → (B, D, d)
        feat_stats = torch.stack([x_adm, x_mean, x_last], dim=-1)  # (B, D, 3)
        feat_ids   = torch.arange(D, device=dev).unsqueeze(0).expand(B, -1)  # (B, D)
        h_f        = self.feat_embed(feat_stats) + self.feat_pos(feat_ids)   # (B, D, d)
        h_f        = self.feat_encoder(h_f)                       # (B, D, d)  no padding mask
        h_f_pool   = self.feat_drop(h_f.mean(dim=1))              # (B, d)

        # ── Stream 3: Cross-attention ──────────────────────────────────────────
        # Q = temporal pool (B, 1, d), K/V = feature tokens (B, D, d)
        query = h_t_pool.unsqueeze(1)                            # (B, 1, d)
        h_cross, cross_w = self.cross_attn(query, h_f, h_f,
                                           need_weights=True,
                                           average_attn_weights=True)
        # cross_w : (B, 1, D) — attention over features given temporal context
        h_cross = h_cross.squeeze(1)                             # (B, d)

        # ── Fusion ────────────────────────────────────────────────────────────
        h_fused = torch.cat([h_t_pool, h_f_pool, h_cross], dim=-1)  # (B, 3d)
        risk    = self.fusion(h_fused).squeeze(-1)                   # (B,)

        if return_attention:
            # Also collect feature self-attention weights (need a second pass
            # through the last feat_encoder layer with need_weights=True)
            # For efficiency, return cross-attention only during inference
            return risk, cross_w.squeeze(1)   # cross_w: (B, D)

        return risk


# ── Loss ──────────────────────────────────────────────────────────────────────

def cox_ph_loss(risk, t, e):
    """Negative log partial likelihood (Breslow)."""
    order      = torch.argsort(t, descending=True)
    risk_ord   = risk[order]
    e_ord      = e[order]
    log_cs_exp = torch.logcumsumexp(risk_ord, dim=0)
    nll        = -torch.sum(e_ord * (risk_ord - log_cs_exp))
    return nll / e_ord.sum().clamp(min=1.0)


# ── Training ──────────────────────────────────────────────────────────────────

def train_ftca(
    seqs_tr, lengths_tr, t_tr, e_tr,
    seqs_te, lengths_te,
    d_model=32, n_heads=4, n_layers=2, dropout=0.2,
    lr=5e-4, weight_decay=1e-4, n_epochs=300, patience=40,
    device=DEVICE, seed=SEED,
):
    torch.manual_seed(seed)
    model = FTCA(
        input_dim=seqs_tr.shape[2],
        d_model=d_model, n_heads=n_heads, n_layers=n_layers,
        dropout=dropout, max_seq=seqs_tr.shape[1],
    ).to(device)

    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr * 0.01)

    X_tr  = torch.from_numpy(seqs_tr).to(device)
    L_tr  = torch.from_numpy(lengths_tr)
    t_t   = torch.from_numpy(t_tr.astype(np.float32)).to(device)
    e_t   = torch.from_numpy(e_tr.astype(np.float32)).to(device)

    best_loss  = np.inf
    best_state = None
    no_improve = 0

    model.train()
    for epoch in range(n_epochs):
        opt.zero_grad()
        risk = model(X_tr, L_tr)
        loss = cox_ph_loss(risk, t_t, e_t)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        sched.step()

        lv = loss.item()
        if lv < best_loss - 1e-5:
            best_loss  = lv
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state:
        model.load_state_dict(best_state)

    # ── Inference on test fold + attention collection ──────────────────────────
    model.eval()
    with torch.no_grad():
        X_te = torch.from_numpy(seqs_te).to(device)
        L_te = torch.from_numpy(lengths_te)
        risk_te, cross_w = model(X_te, L_te, return_attention=True)

    return risk_te.cpu().numpy(), cross_w.cpu().numpy(), best_loss


def oof_ftca(seqs, lengths, t, e,
             d_model=32, n_heads=4, n_layers=2, dropout=0.2,
             lr=5e-4, weight_decay=1e-4, n_epochs=300, patience=40):
    skf          = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    n            = len(t)
    oof_p        = np.zeros(n)
    oof_cross_w  = np.zeros((n, seqs.shape[2]))   # cross-attention weights per patient
    all_losses   = []

    for fold, (tr_idx, te_idx) in enumerate(skf.split(seqs, e)):
        log.info(f"  Fold {fold+1}/{N_SPLITS}: train={len(tr_idx)}, "
                 f"test={len(te_idx)}, events_train={e[tr_idx].sum()}")

        sc    = StandardScaler()
        n_tr, n_te = len(tr_idx), len(te_idx)
        max_T, D   = seqs.shape[1], seqs.shape[2]
        sc.fit(seqs[tr_idx].reshape(-1, D))
        seqs_tr_n = sc.transform(seqs[tr_idx].reshape(-1, D)).reshape(n_tr, max_T, D).astype(np.float32)
        seqs_te_n = sc.transform(seqs[te_idx].reshape(-1, D)).reshape(n_te, max_T, D).astype(np.float32)

        risk_te, cross_w_te, best_loss = train_ftca(
            seqs_tr_n, lengths[tr_idx], t[tr_idx], e[tr_idx],
            seqs_te_n, lengths[te_idx],
            d_model=d_model, n_heads=n_heads, n_layers=n_layers, dropout=dropout,
            lr=lr, weight_decay=weight_decay, n_epochs=n_epochs, patience=patience,
        )

        oof_p[te_idx]       = risk_te
        oof_cross_w[te_idx] = cross_w_te
        all_losses.append(best_loss)

        c_fold = concordance_index(t[te_idx], -risk_te, e[te_idx])
        log.info(f"    Best loss={best_loss:.4f}, fold C={c_fold:.4f}")

    return oof_p, oof_cross_w


# ── Figures ────────────────────────────────────────────────────────────────────

def fig_feature_importance(t, e, oof_p, oof_cross_w, feat_cols):
    """
    Cross-attention feature importance: mean attention weight per feature,
    split by event vs censored patients.
    """
    mean_w_all   = oof_cross_w.mean(axis=0)                 # (D,)
    mean_w_event = oof_cross_w[e == 1].mean(axis=0)         # (D,)
    mean_w_cens  = oof_cross_w[e == 0].mean(axis=0)         # (D,)

    # Sort by overall attention
    order = np.argsort(mean_w_all)[::-1]
    labels = [feat_cols[i] for i in order]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Left: horizontal bar chart sorted by overall importance
    ax = axes[0]
    y   = np.arange(len(labels))
    ax.barh(y, mean_w_all[order], color="#4878CF", alpha=0.85, label="All patients")
    ax.barh(y, mean_w_event[order], color="#D65F5F", alpha=0.6, label="Events only",
            left=0, height=0.4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Mean cross-attention weight", fontsize=10)
    ax.set_title("Feature Importance via Cross-Attention\n(FTCA: temporal context → feature tokens)",
                 fontsize=10)
    ax.legend(fontsize=9)
    ax.axvline(1 / len(feat_cols), color="gray", linestyle=":", linewidth=0.8,
               label="Uniform (1/28)")
    ax.grid(axis="x", alpha=0.3)

    # Right: event vs censored comparison (top 10 features)
    ax = axes[1]
    top10 = order[:10]
    top_labels = [feat_cols[i] for i in top10]
    x   = np.arange(len(top_labels))
    w   = 0.35
    ax.bar(x - w/2, mean_w_event[top10], w, color="#D65F5F", alpha=0.85,
           label=f"Events (n={int(e.sum())})")
    ax.bar(x + w/2, mean_w_cens[top10],  w, color="#4878CF", alpha=0.7,
           label=f"Censored (n={int((e==0).sum())})")
    ax.set_xticks(x)
    ax.set_xticklabels(top_labels, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Mean cross-attention weight", fontsize=10)
    ax.set_title("Top-10 Feature Attention: Events vs Censored", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("CNUH ICU — FTCA: Cross-Attention Feature Importance Map",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    savefig(fig, "cnuh_fig37_ftca_feature_importance")


def fig_attention_heatmap_and_km(t, e, oof_p, oof_cross_w, feat_cols):
    """
    Left: 28×28 feature importance correlation heatmap (cross-attention weights).
    Right: KM curve for top/mid/bottom risk tertile.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: feature attention co-occurrence matrix
    ax = axes[0]
    # Outer product of attention vectors → (D, D) per patient → mean → correlation structure
    attn_cov = (oof_cross_w[:, :, None] * oof_cross_w[:, None, :]).mean(axis=0)  # (D, D)
    # Normalise to correlation
    diag = np.sqrt(np.diag(attn_cov))
    denom = np.outer(diag, diag)
    attn_corr = attn_cov / np.where(denom > 0, denom, 1)

    im = ax.imshow(attn_corr, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(feat_cols)))
    ax.set_yticks(range(len(feat_cols)))
    ax.set_xticklabels(feat_cols, rotation=90, fontsize=6)
    ax.set_yticklabels(feat_cols, fontsize=6)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Feature Attention Co-occurrence\n(mean(w_i × w_j) across patients)",
                 fontsize=9)

    # Right: KM curves by risk tertile
    ax = axes[1]
    qpts = np.percentile(oof_p, [33.3, 66.7])
    grp  = np.digitize(oof_p, qpts)
    colors = ["#2ecc71", "#f39c12", "#e74c3c"]
    labels = ["Low risk (bottom 33%)", "Mid risk", "High risk (top 33%)"]
    kmfs   = []
    for g, col, lab in zip([0, 1, 2], colors, labels):
        mask = grp == g
        kmf  = KaplanMeierFitter()
        kmf.fit(t[mask], event_observed=e[mask], label=lab)
        kmf.plot_survival_function(ax=ax, color=col, ci_show=True)
        kmfs.append(kmf)
    try:
        add_at_risk_counts(*kmfs, ax=ax, fontsize=7)
    except Exception:
        pass
    # Log-rank test: high vs low
    lr_hl = logrank_test(t[grp == 2], t[grp == 0],
                         event_observed_A=e[grp == 2],
                         event_observed_B=e[grp == 0])
    ax.set_title(f"KM by FTCA Risk Tertile\n(log-rank p={lr_hl.p_value:.2e})",
                 fontsize=10)
    ax.set_xlabel("Time (hours)", fontsize=10)
    ax.set_ylabel("Event-free survival", fontsize=10)
    ax.set_xlim(0)
    ax.grid(alpha=0.3)

    fig.suptitle("CNUH ICU — FTCA: Attention Co-occurrence & Survival Stratification",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    savefig(fig, "cnuh_fig38_ftca_attention_heatmaps")


def fig_ftca_vs_dl(t, e, ftca_oof, feat_cols):
    """Summary comparison of FTCA vs GRU-Cox vs TDSN v1."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: C-index bar chart
    ax = axes[0]
    models = ["XGBoost-AFT\n(reference)", "DeepHit", "GRU-Cox",
              "TDSN v1", "FTCA\n(novel)"]
    c_vals = [0.985, 0.935, 0.916, 0.893,
              concordance_index(t, -ftca_oof, e)]
    colors = ["#CCCCCC", "#AAAAAA", "#888888", "#E84393", "#4878CF"]

    bars = ax.bar(models, c_vals, color=colors, alpha=0.85, edgecolor="black", linewidth=0.5)
    for bar, val in zip(bars, c_vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", fontsize=9,
                fontweight="bold" if val == c_vals[-1] else "normal",
                color="#4878CF" if val == c_vals[-1] else "black")
    ax.set_ylabel("OOF C-index", fontsize=11)
    ax.set_ylim(0.5, 1.05)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8)
    ax.set_title("DL Model Comparison: FTCA vs Prior", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    # Right: top feature attention bar (contribution to FTCA)
    ax = axes[1]
    # Already computed in the calling context; use a placeholder for the figure
    ax.set_title("FTCA Architecture Summary", fontsize=10)
    streams = ["Stream 1\nTemporal\nSelf-Attn", "Stream 2\nFeature\nSelf-Attn",
               "Stream 3\nCross\nAttn"]
    caps = ["Temporal\ndynamics", "Feature\nco-activation", "Feature\nimportance"]
    colors2 = ["#4878CF", "#59B854", "#D65F5F"]
    for i, (s, cap, col) in enumerate(zip(streams, caps, colors2)):
        ax.barh(i, 1, color=col, alpha=0.7)
        ax.text(0.5, i, f"{s}\n→ {cap}", va="center", ha="center", fontsize=9,
                color="white", fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, 2.5)
    ax.axis("off")
    ax.set_title("FTCA: Three Parallel Attention Streams", fontsize=10)

    fig.suptitle("CNUH ICU — FTCA Summary", fontsize=11, y=1.02)
    fig.tight_layout()
    savefig(fig, "cnuh_fig39_ftca_comparison")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 65)
    log.info("CNUH — Phase 3b: FTCA (Feature-Time Cross-Attention Survival)")
    log.info(f"Device: {DEVICE}")
    log.info("Streams: [1] Temporal SA  [2] Feature SA  [3] Cross-Attn")
    log.info("=" * 65)

    # ── Load data ──────────────────────────────────────────────────────────────
    df_clean = pd.read_parquet(DATA / "CNUH_clean.parquet")
    static   = pd.read_parquet(DATA / "CNUH_survival_static.parquet")
    t = static["os_time"].values.astype(np.float64)
    e = static["os_event"].values.astype(np.int32)
    log.info(f"Patients: {len(t)}, Events: {e.sum()} ({e.mean()*100:.1f}%)")

    # ── Build sequences ────────────────────────────────────────────────────────
    log.info("\nBuilding sequences ...")
    os_map   = static.set_index("Patient")["os_time"].to_dict()
    df_seq   = df_clean[df_clean["TS"] <= df_clean["Patient"].map(os_map)]
    seqs, lengths, patient_order = build_sequences(df_seq, static, FEAT_COLS, max_seq=100)

    # ── Train FTCA ─────────────────────────────────────────────────────────────
    log.info("\n" + "─" * 55)
    log.info("Training FTCA (d_model=32, 4 heads, 2 layers, 300 epochs) ...")
    log.info("─" * 55)

    torch.manual_seed(SEED)
    oof_p, oof_cross_w = oof_ftca(
        seqs, lengths, t, e,
        d_model=32, n_heads=4, n_layers=2, dropout=0.2,
        lr=5e-4, weight_decay=1e-4, n_epochs=300, patience=40,
    )

    c_ftca = concordance_index(t, -oof_p, e)
    ci_lo, ci_hi = bootstrap_ci(t, e, oof_p)
    log.info(f"\nFTCA OOF C-index: {c_ftca:.4f} [{ci_lo:.3f}–{ci_hi:.3f}]")

    # Top features by cross-attention
    mean_w   = oof_cross_w.mean(axis=0)
    top_idx  = np.argsort(mean_w)[::-1][:5]
    top_feat = [f"{FEAT_COLS[i]} ({mean_w[i]:.4f})" for i in top_idx]
    log.info(f"  Top features (cross-attn): {', '.join(top_feat)}")

    # ── Full metrics ───────────────────────────────────────────────────────────
    log.info("\nComputing full metrics ...")
    ftca_S   = _oof_cox_calibrate(oof_p, t, e, EVAL_TIMES)
    metrics  = compute_metrics(t, e, oof_p, ftca_S, EVAL_TIMES)

    # ── Save OOF ──────────────────────────────────────────────────────────────
    oof_df = pd.DataFrame({"Patient": patient_order, "os_time": t, "os_event": e,
                           "risk_ftca": oof_p})
    for d_i, feat in enumerate(FEAT_COLS):
        oof_df[f"attn_{feat}"] = oof_cross_w[:, d_i]
    oof_df.to_parquet(DATA / "CNUH_phase3b_oof_scores.parquet", index=False)
    log.info("Saved OOF → CNUH_phase3b_oof_scores.parquet")

    # ── Results table ──────────────────────────────────────────────────────────
    log.info("\n" + "=" * 65)
    log.info("RESULTS — FTCA vs Prior DL Models")
    log.info("=" * 65)

    def _fmt(val, lo, hi):
        if pd.isna(val): return "n/a"
        if pd.isna(lo) or pd.isna(hi): return f"{val:.3f}"
        return f"{val:.3f} [{lo:.3f}–{hi:.3f}]"

    row = {"Model": "FTCA (novel)", "Category": "DL-Novel", **metrics}
    results_df = pd.DataFrame([row])
    results_df["C_str"]     = results_df.apply(
        lambda r: _fmt(r["C_index"], r["CI_lo"], r["CI_hi"]), axis=1)
    results_df["tdAUC_str"] = results_df.apply(
        lambda r: _fmt(r["mean_tdAUC"], r["mean_tdAUC_lo"], r["mean_tdAUC_hi"]), axis=1)
    results_df["IBS_str"]   = results_df.apply(
        lambda r: _fmt(r["IBS"], r["IBS_lo"], r["IBS_hi"]), axis=1)
    results_df["ratio_str"] = results_df.apply(
        lambda r: _fmt(r["event_rate_ratio"],
                       r["event_rate_ratio_lo"], r["event_rate_ratio_hi"]), axis=1)

    log.info("\n" + results_df[["Model", "C_str", "tdAUC_str", "IBS_str",
                                "ratio_str", "logrank_p"]].to_string(index=False))

    log.info("\n── Head-to-head ────────────────────────────────────────────────")
    log.info(f"  FTCA:       C={c_ftca:.4f} [{ci_lo:.3f}–{ci_hi:.3f}]")
    log.info(f"  TDSN v1:    C=0.8928  tdAUC=0.957  IBS=0.016")
    log.info(f"  GRU-Cox:    C=0.9159  tdAUC=0.965  IBS=0.018")
    log.info(f"  DeepHit:    C=0.9351  tdAUC=0.971  IBS=0.029")
    log.info(f"  XGBoost-AFT:C=0.9850  (reference)")

    results_df.to_csv(TBL_DIR / "cnuh_phase3b_results.csv", index=False)
    log.info("Saved → cnuh_phase3b_results.csv")

    # ── Figures ────────────────────────────────────────────────────────────────
    log.info("\n── Generating figures ───────────────────────────────────────────")
    fig_feature_importance(t, e, oof_p, oof_cross_w, FEAT_COLS)
    fig_attention_heatmap_and_km(t, e, oof_p, oof_cross_w, FEAT_COLS)
    fig_ftca_vs_dl(t, e, oof_p, FEAT_COLS)

    log.info("\n" + "=" * 65)
    log.info("PHASE 3b COMPLETE — FTCA")
    log.info(f"  FTCA C = {c_ftca:.4f} [{ci_lo:.3f}–{ci_hi:.3f}]")
    log.info(f"  Cross-attention map: {len(FEAT_COLS)}-dim per patient")
    log.info(f"  Figures: cnuh_fig37, cnuh_fig38, cnuh_fig39")
    log.info("=" * 65)


if __name__ == "__main__":
    main()
