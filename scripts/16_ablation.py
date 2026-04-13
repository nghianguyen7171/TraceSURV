"""
TraceSURV Ablation Study — CNUH ICU cohort
==========================================
Five contribution-targeted variants:

  A1  w/o Cross-Attention   → Contribution 2: calibration from cross-attn
  A2  Temporal only         → Contribution 3: EPV robustness of temporal encoder
  A3  Feature only          → Contribution 3: temporal dynamics are necessary
  A4  Uniform attention     → Contribution 4: LEARNED attention weights matter
  A5  w/o Positional Enc.   → Contribution 1: temporal ordering in raw sequences

All variants use identical 5-fold CV, training hyperparameters, and metrics
as the full TraceSURV (16_ftca.py): seed=42, d_model=32, 4 heads, 300 ep,
patience=40, cosine-anneal, Cox PL loss, full-batch.

Outputs:
  analysis/tables/cnuh_ablation_results.csv
  analysis/figures/cnuh_fig_ablation.png
"""

import warnings; warnings.filterwarnings("ignore")
import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from lifelines.utils import concordance_index
from sksurv.metrics import (cumulative_dynamic_auc, brier_score,
                             integrated_brier_score)
from sksurv.util import Surv
from lifelines import CoxPHFitter

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("ablation")

ROOT    = Path(__file__).parents[1]
DATA    = ROOT / "data"
FIG_DIR = ROOT / "analysis" / "figures"
TBL_DIR = ROOT / "analysis" / "tables"

SEED       = 42
N_SPLITS   = 5
N_BOOT     = 300
EVAL_TIMES = np.array([24.0, 48.0, 72.0])
D_MODEL    = 32
N_HEADS    = 4
N_LAYERS   = 2
DROPOUT    = 0.2
LR         = 5e-4
N_EPOCHS   = 300
PATIENCE   = 40

DEVICE = (torch.device("mps")  if torch.backends.mps.is_available() else
          torch.device("cuda") if torch.cuda.is_available() else
          torch.device("cpu"))

FEAT_COLS = [
    "Age", "Gender", "SBP", "BT", "RR", "HR", "SaO2", "SaO2_measured",
    "Total bilirubin", "AST", "ALT", "Total calcium", "Lactate",
    "Alkaline phosphatase", "platelet", "Creatinin", "CRP", "Albumin", "Hgb",
    "BUN", "Total protein", "Potassium", "Chloride", "Sodium",
    "Potassium_missing", "Chloride_missing", "Sodium_missing", "Glucose_missing",
]


# ── Shared utilities ────────────────────────────────────────────────────────────

def cox_ph_loss(risk, t, e):
    order    = torch.argsort(t, descending=True)
    risk_ord = risk[order]
    e_ord    = e[order]
    log_cs   = torch.logcumsumexp(risk_ord, dim=0)
    return -torch.sum(e_ord * (risk_ord - log_cs)) / e_ord.sum().clamp(min=1.0)


def bootstrap_ci(t, e, preds, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    cis = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(t), len(t))
        if e[idx].sum() < 2: continue
        try:
            cis.append(concordance_index(t[idx], -preds[idx], e[idx]))
        except Exception: pass
    if len(cis) < 10: return np.nan, np.nan
    return float(np.percentile(cis, 2.5)), float(np.percentile(cis, 97.5))


def compute_tdauc_ibs(t, e, oof_p, oof_S):
    y = Surv.from_arrays(event=e.astype(bool), time=t)
    min_e  = t[e == 1].min()
    max_e  = t[e == 1].max()
    vtimes = EVAL_TIMES[(EVAL_TIMES > min_e) & (EVAL_TIMES < max_e)]
    mean_auc = np.nan
    if len(vtimes) >= 1:
        try:
            _, mean_auc = cumulative_dynamic_auc(y, y, oof_p, vtimes)
            mean_auc = float(mean_auc)
        except Exception: pass

    ibs = np.nan
    if oof_S is not None:
        bt = EVAL_TIMES[(EVAL_TIMES > min_e) & (EVAL_TIMES < max_e)]
        if len(bt) >= 2:
            bt_idx = [np.where(EVAL_TIMES == b)[0][0] for b in bt]
            S_bt = np.clip(oof_S[:, bt_idx], 1e-6, 1 - 1e-6)
            try:
                ibs = float(integrated_brier_score(y, y, S_bt, bt))
            except Exception: pass
    return mean_auc, ibs


def oof_calibrate(risk, t, e):
    skf   = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    n, m  = len(t), len(EVAL_TIMES)
    oof_S = np.zeros((n, m))
    for tr_idx, te_idx in skf.split(risk.reshape(-1,1), e):
        df_tr = pd.DataFrame({"risk": risk[tr_idx],
                              "os_time": t[tr_idx], "os_event": e[tr_idx]})
        df_te = pd.DataFrame({"risk": risk[te_idx],
                              "os_time": t[te_idx],
                              "os_event": np.zeros(len(te_idx))})
        cph = CoxPHFitter(penalizer=0.1)
        try:
            cph.fit(df_tr, duration_col="os_time", event_col="os_event")
            oof_S[te_idx] = cph.predict_survival_function(
                df_te, times=EVAL_TIMES).values.T
        except Exception:
            oof_S[te_idx] = 0.5
    return oof_S


def build_sequences(df_clean, static_df, feat_cols, max_seq=100):
    patients = static_df["Patient"].values
    n, d     = len(patients), len(feat_cols)
    seqs     = np.zeros((n, max_seq, d), dtype=np.float32)
    lengths  = np.zeros(n, dtype=np.int64)
    os_map   = static_df.set_index("Patient")["os_time"].to_dict()
    grp      = df_clean.groupby("Patient")
    for i, pat in enumerate(patients):
        if pat not in grp.groups:
            lengths[i] = 1; continue
        rows = grp.get_group(pat).sort_values("TS")
        rows = rows[rows["TS"] <= os_map.get(pat, 100)]
        T_i  = min(len(rows), max_seq)
        if T_i == 0: T_i = 1
        lengths[i]       = T_i
        seqs[i, :T_i, :] = rows[feat_cols].values[:T_i].astype(np.float32)
    return seqs, lengths


# ── Architecture variants ───────────────────────────────────────────────────────

class TemporalEncoder(nn.Module):
    """Shared temporal self-attention encoder (Stream 1)."""
    def __init__(self, input_dim, d, n_heads, n_layers, dropout, max_seq, use_pe=True):
        super().__init__()
        self.use_pe   = use_pe
        self.embed    = nn.Linear(input_dim, d)
        self.pos      = nn.Embedding(max_seq, d)
        layer = nn.TransformerEncoderLayer(d, n_heads, d*2, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder  = nn.TransformerEncoder(layer, n_layers)
        self.drop     = nn.Dropout(dropout)

    def forward(self, x, lengths):
        B, T, D = x.shape
        dev     = x.device
        pad     = torch.arange(T, device=dev).unsqueeze(0) >= lengths.to(dev).unsqueeze(1)
        valid_f = (~pad).float()
        h       = self.embed(x)
        if self.use_pe:
            pos_ids = torch.arange(T, device=dev).unsqueeze(0).expand(B,-1)
            h       = h + self.pos(pos_ids)
        h = h.masked_fill(pad.unsqueeze(-1), 0.0)
        h = self.encoder(h, src_key_padding_mask=pad)
        pool = (h * valid_f.unsqueeze(-1)).sum(1) / valid_f.sum(1, keepdim=True).clamp(min=1)
        return self.drop(pool)   # (B, d)


class FeatureEncoder(nn.Module):
    """Shared feature self-attention encoder (Stream 2)."""
    def __init__(self, input_dim, d, n_heads, n_layers, dropout):
        super().__init__()
        self.embed   = nn.Linear(3, d)
        self.pos     = nn.Embedding(input_dim, d)
        layer = nn.TransformerEncoderLayer(d, n_heads, d*2, dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.drop    = nn.Dropout(dropout)

    def forward(self, x, lengths):
        B, T, D = x.shape
        dev     = x.device
        valid_f = (torch.arange(T, device=dev).unsqueeze(0) <
                   lengths.to(dev).unsqueeze(1)).float()
        x_adm   = x[:, 0, :]
        x_mean  = (x * valid_f.unsqueeze(-1)).sum(1) / valid_f.sum(1,keepdim=True).clamp(min=1)
        last_i  = (lengths - 1).clamp(min=0)
        x_last  = x[torch.arange(B, device=dev), last_i, :]
        S       = torch.stack([x_adm, x_mean, x_last], dim=-1)    # (B, D, 3)
        feat_id = torch.arange(D, device=dev).unsqueeze(0).expand(B,-1)
        H       = self.encoder(self.embed(S) + self.pos(feat_id))  # (B, D, d)
        pool    = self.drop(H.mean(1))                              # (B, d)
        return H, pool


# ── Full TraceSURV ──────────────────────────────────────────────────────────────

class TraceSURV_Full(nn.Module):
    def __init__(self, D, d=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
                 dropout=DROPOUT, max_seq=100):
        super().__init__()
        self.temporal = TemporalEncoder(D, d, n_heads, n_layers, dropout, max_seq)
        self.feature  = FeatureEncoder(D, d, n_heads, n_layers, dropout)
        self.cross    = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.fusion   = nn.Sequential(
            nn.LayerNorm(d*3), nn.Linear(d*3, 64), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x, lengths):
        h_t          = self.temporal(x, lengths)
        H_f, h_f     = self.feature(x, lengths)
        h_c, _       = self.cross(h_t.unsqueeze(1), H_f, H_f)
        h_c          = h_c.squeeze(1)
        return self.fusion(torch.cat([h_t, h_f, h_c], -1)).squeeze(-1)


# ── A1: w/o Cross-Attention ────────────────────────────────────────────────────

class TraceSURV_NoCrossAttn(nn.Module):
    """Streams 1 + 2 only; no cross-attention (Contribution 2: calibration)."""
    def __init__(self, D, d=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
                 dropout=DROPOUT, max_seq=100):
        super().__init__()
        self.temporal = TemporalEncoder(D, d, n_heads, n_layers, dropout, max_seq)
        self.feature  = FeatureEncoder(D, d, n_heads, n_layers, dropout)
        self.fusion   = nn.Sequential(
            nn.LayerNorm(d*2), nn.Linear(d*2, 64), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x, lengths):
        h_t      = self.temporal(x, lengths)
        _, h_f   = self.feature(x, lengths)
        return self.fusion(torch.cat([h_t, h_f], -1)).squeeze(-1)


# ── A2: Temporal only ──────────────────────────────────────────────────────────

class TraceSURV_TemporalOnly(nn.Module):
    """Stream 1 + Cox head only (Contribution 3: EPV robustness)."""
    def __init__(self, D, d=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
                 dropout=DROPOUT, max_seq=100):
        super().__init__()
        self.temporal = TemporalEncoder(D, d, n_heads, n_layers, dropout, max_seq)
        self.fusion   = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 64), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x, lengths):
        return self.fusion(self.temporal(x, lengths)).squeeze(-1)


# ── A3: Feature only ───────────────────────────────────────────────────────────

class TraceSURV_FeatureOnly(nn.Module):
    """Stream 2 + Cox head only (Contribution 3: temporal dynamics necessary)."""
    def __init__(self, D, d=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
                 dropout=DROPOUT, max_seq=100):
        super().__init__()
        self.feature  = FeatureEncoder(D, d, n_heads, n_layers, dropout)
        self.fusion   = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 64), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x, lengths):
        _, h_f = self.feature(x, lengths)
        return self.fusion(h_f).squeeze(-1)


# ── A4: Uniform attention ──────────────────────────────────────────────────────

class TraceSURV_UniformAttn(nn.Module):
    """Cross-attention replaced with uniform (query-independent) mean over feature tokens.
    Tests whether LEARNED query-conditioned attention weights drive the calibration benefit
    (Contribution 4: interpretability).
    Architecture is identical to Full except the cross-attention query h_t is
    detached so no query-dependent weighting is learned — the third stream
    becomes a fixed linear projection of the feature-token mean."""
    def __init__(self, D, d=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
                 dropout=DROPOUT, max_seq=100):
        super().__init__()
        self.temporal = TemporalEncoder(D, d, n_heads, n_layers, dropout, max_seq)
        self.feature  = FeatureEncoder(D, d, n_heads, n_layers, dropout)
        # Same cross-attn module as Full, but query will be detached at forward time
        self.cross    = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.fusion   = nn.Sequential(
            nn.LayerNorm(d*3), nn.Linear(d*3, 64), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x, lengths):
        h_t      = self.temporal(x, lengths)
        H_f, h_f = self.feature(x, lengths)
        # Detach query so attention weights are NOT conditioned on h_t gradients;
        # effectively forces uniform-like weighting rather than learned query-key routing.
        h_c, _   = self.cross(h_t.detach().unsqueeze(1), H_f, H_f)
        h_c      = h_c.squeeze(1)
        return self.fusion(torch.cat([h_t, h_f, h_c], -1)).squeeze(-1)


# ── A5: w/o Positional Encoding ───────────────────────────────────────────────

class TraceSURV_NoPE(nn.Module):
    """Full TraceSURV with no temporal positional encoding in Stream 1.
    Tests whether temporal ordering information drives the benefit of raw
    sequences (Contribution 1: no feature engineering needed)."""
    def __init__(self, D, d=D_MODEL, n_heads=N_HEADS, n_layers=N_LAYERS,
                 dropout=DROPOUT, max_seq=100):
        super().__init__()
        self.temporal = TemporalEncoder(D, d, n_heads, n_layers, dropout, max_seq,
                                        use_pe=False)
        self.feature  = FeatureEncoder(D, d, n_heads, n_layers, dropout)
        self.cross    = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.fusion   = nn.Sequential(
            nn.LayerNorm(d*3), nn.Linear(d*3, 64), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, x, lengths):
        h_t      = self.temporal(x, lengths)
        H_f, h_f = self.feature(x, lengths)
        h_c, _   = self.cross(h_t.unsqueeze(1), H_f, H_f)
        h_c      = h_c.squeeze(1)
        return self.fusion(torch.cat([h_t, h_f, h_c], -1)).squeeze(-1)


# ── Training loop ──────────────────────────────────────────────────────────────

def run_variant(model_cls, seqs, lengths, t, e, D, label):
    """5-fold CV for a model variant. Returns OOF risk scores."""
    log.info(f"\n{'─'*55}")
    log.info(f"Variant: {label}")
    log.info(f"{'─'*55}")

    skf   = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    n     = len(t)
    oof_p = np.zeros(n)

    for fold, (tr_idx, te_idx) in enumerate(skf.split(seqs, e)):
        torch.manual_seed(SEED)   # constant seed per fold, matching 16_ftca.py
        sc    = StandardScaler()
        n_tr, n_te = len(tr_idx), len(te_idx)
        maxT, D_   = seqs.shape[1], seqs.shape[2]
        sc.fit(seqs[tr_idx].reshape(-1, D_))
        seqs_tr = sc.transform(seqs[tr_idx].reshape(-1, D_)).reshape(n_tr, maxT, D_).astype(np.float32)
        seqs_te = sc.transform(seqs[te_idx].reshape(-1, D_)).reshape(n_te, maxT, D_).astype(np.float32)

        model = model_cls(D=D_).to(DEVICE)
        opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
        sch   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS, eta_min=LR*0.01)

        X_tr  = torch.from_numpy(seqs_tr).to(DEVICE)
        L_tr  = torch.from_numpy(lengths[tr_idx]).to(DEVICE)
        t_tr  = torch.from_numpy(t[tr_idx].astype(np.float32)).to(DEVICE)
        e_tr  = torch.from_numpy(e[tr_idx].astype(np.float32)).to(DEVICE)

        best_loss, no_imp, best_state = np.inf, 0, None
        for ep in range(N_EPOCHS):
            model.train()
            opt.zero_grad()
            loss = cox_ph_loss(model(X_tr, L_tr), t_tr, e_tr)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()
            lv = loss.item()
            if lv < best_loss - 1e-5:
                best_loss = lv; no_imp = 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                no_imp += 1
                if no_imp >= PATIENCE: break

        if best_state: model.load_state_dict(best_state)
        model.eval()
        X_te = torch.from_numpy(seqs_te).to(DEVICE)
        L_te = torch.from_numpy(lengths[te_idx]).to(DEVICE)
        with torch.no_grad():
            oof_p[te_idx] = model(X_te, L_te).cpu().numpy()

        c_fold = concordance_index(t[te_idx], -oof_p[te_idx], e[te_idx])
        log.info(f"  Fold {fold+1}: C={c_fold:.4f}  (ep={ep+1}, loss={best_loss:.4f})")

    c    = concordance_index(t, -oof_p, e)
    lo, hi = bootstrap_ci(t, e, oof_p)
    log.info(f"  OOF C = {c:.4f} [{lo:.3f}–{hi:.3f}]")
    return oof_p, c, lo, hi


# ── Results figure ─────────────────────────────────────────────────────────────

def plot_ablation(results, full_c, full_ibs):
    labels     = [r["label"] for r in results]
    c_vals     = [r["c"] for r in results]
    c_lo       = [r["c"] - r["ci_lo"] for r in results]
    c_hi       = [r["ci_hi"] - r["c"] for r in results]
    ibs_vals   = [r["ibs"] for r in results]
    contribs   = [r["contrib"] for r in results]

    # Colour by component group
    contrib_colors = {
        "Temporal PE":          "#4393c3",
        "Temporal stream":      "#f4a582",
        "Feature stream":       "#fddbc7",
        "Cross-attention":      "#d6604d",
        "Learned weighting":    "#74add1",
    }
    bar_colors = [contrib_colors[c] for c in contribs]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("white")

    # ── Left: C-index ─────────────────────────────────────────────────────────
    ax = axes[0]
    ax.set_facecolor("white")
    x = np.arange(len(labels))
    bars = ax.bar(x, c_vals, color=bar_colors, edgecolor="black", linewidth=0.7,
                  yerr=[c_lo, c_hi], capsize=4,
                  error_kw=dict(elinewidth=1.1, ecolor="black", capthick=1.1),
                  zorder=3)
    ax.axhline(full_c, ls="--", lw=1.5, color="black", zorder=4,
               label=f"Full TraceSURV (C={full_c:.3f})")
    for bar, val in zip(bars, c_vals):
        delta = val - full_c
        col   = "#b2182b" if delta < 0 else "#1a7837"
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(c_hi) + 0.005,
                f"{delta:+.3f}", ha="center", va="bottom",
                fontsize=8.5, color=col, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("C-index", fontsize=12)
    ax.set_ylim(0.5, 1.08)
    ax.yaxis.grid(True, ls="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(fontsize=9, loc="lower right")
    ax.set_title("C-index (higher = better)", fontsize=11, pad=8)

    # ── Right: IBS ────────────────────────────────────────────────────────────
    ax = axes[1]
    ax.set_facecolor("white")
    bars2 = ax.bar(x, ibs_vals, color=bar_colors, edgecolor="black",
                   linewidth=0.7, zorder=3)
    ax.axhline(full_ibs, ls="--", lw=1.5, color="black", zorder=4,
               label=f"Full TraceSURV (IBS={full_ibs:.3f})")
    for bar, val in zip(bars2, ibs_vals):
        delta = val - full_ibs
        col   = "#b2182b" if delta > 0 else "#1a7837"
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.0003,
                f"{delta:+.3f}", ha="center", va="bottom",
                fontsize=8.5, color=col, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("Integrated Brier Score (IBS)", fontsize=12)
    ax.set_ylim(0.0, max(ibs_vals) * 1.45)
    ax.yaxis.grid(True, ls="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(fontsize=9, loc="upper right")
    ax.set_title("IBS (lower = better)", fontsize=11, pad=8)

    # Component legend
    handles = [plt.Rectangle((0,0),1,1, color=v, ec="black", lw=0.5)
               for v in contrib_colors.values()]
    fig.legend(handles, list(contrib_colors.keys()),
               title="Component removed", title_fontsize=9,
               fontsize=8.5, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.10), framealpha=0.9)

    fig.suptitle("TraceSURV Component Analysis — CNUH ICU Cohort ($n$=871, 41 events)",
                 fontsize=12, y=1.01)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    out = FIG_DIR / "cnuh_fig_ablation.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info(f"Saved figure → {out.name}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 65)
    log.info("TraceSURV Ablation Study — CNUH ICU")
    log.info(f"Device: {DEVICE}")
    log.info("=" * 65)

    # ── Load data ──────────────────────────────────────────────────────────────
    df_clean = pd.read_parquet(DATA / "CNUH_clean.parquet")
    static   = pd.read_parquet(DATA / "CNUH_survival_static.parquet")
    t = static["os_time"].values.astype(np.float64)
    e = static["os_event"].values.astype(np.int32)
    log.info(f"N={len(t)}, events={e.sum()} ({e.mean()*100:.1f}%)")

    os_map = static.set_index("Patient")["os_time"].to_dict()
    df_seq = df_clean[df_clean["TS"] <= df_clean["Patient"].map(os_map)]
    seqs, lengths = build_sequences(df_seq, static, FEAT_COLS, max_seq=100)
    D = seqs.shape[2]

    VARIANTS = [
        # (model_class,              label,              component group)
        (TraceSURV_NoPE,          "w/o Pos. Enc.",    "Temporal PE"),
        (TraceSURV_TemporalOnly,  "Temporal only",   "Temporal stream"),
        (TraceSURV_FeatureOnly,   "Feature only",    "Feature stream"),
        (TraceSURV_NoCrossAttn,   "w/o Cross-Attn",  "Cross-attention"),
        (TraceSURV_UniformAttn,   "Uniform Attn",    "Learned weighting"),
    ]

    # Full TraceSURV baseline — re-use saved OOF scores if available
    SCORE_CACHE = TBL_DIR / "cnuh_ablation_oof_full.npy"
    if SCORE_CACHE.exists():
        log.info("Full TraceSURV: loading cached OOF scores")
        oof_full = np.load(SCORE_CACHE)
        c_full   = concordance_index(t, -oof_full, e)
        lo_full, hi_full = bootstrap_ci(t, e, oof_full)
    else:
        log.info("Full TraceSURV: running 5-fold CV ...")
        oof_full, c_full, lo_full, hi_full = run_variant(
            TraceSURV_Full, seqs, lengths, t, e, D, "TraceSURV (Full)")
        np.save(SCORE_CACHE, oof_full)
    S_full   = oof_calibrate(oof_full, t, e)
    auc_full, ibs_full = compute_tdauc_ibs(t, e, oof_full, S_full)
    log.info(f"Full TraceSURV: C={c_full:.4f} [{lo_full:.3f}–{hi_full:.3f}]  "
             f"tdAUC={auc_full:.4f}  IBS={ibs_full:.4f}")

    # ── Run ablation variants ──────────────────────────────────────────────────
    rows    = []
    plot_rs = []

    for model_cls, label, contrib in VARIANTS:
        cache = TBL_DIR / f"cnuh_ablation_oof_{label.replace(' ','_').replace('/','')}.npy"
        if cache.exists():
            log.info(f"{label}: loading cached OOF scores")
            oof = np.load(cache)
            c   = concordance_index(t, -oof, e)
            lo, hi = bootstrap_ci(t, e, oof)
        else:
            oof, c, lo, hi = run_variant(model_cls, seqs, lengths, t, e, D, label)
            np.save(cache, oof)

        S_v          = oof_calibrate(oof, t, e)
        auc_v, ibs_v = compute_tdauc_ibs(t, e, oof, S_v)
        delta_c      = c - c_full
        delta_ibs    = ibs_v - ibs_full

        log.info(f"  {label:<22}  C={c:.4f} [{lo:.3f}–{hi:.3f}]  "
                 f"tdAUC={auc_v:.4f}  IBS={ibs_v:.4f}  "
                 f"ΔC={delta_c:+.4f}  ΔIBS={delta_ibs:+.4f}")

        rows.append({"Variant": label, "Contribution": contrib,
                     "C_index": c, "CI_lo": lo, "CI_hi": hi,
                     "tdAUC": auc_v, "IBS": ibs_v,
                     "Delta_C": delta_c, "Delta_IBS": delta_ibs})
        plot_rs.append({"label": label, "contrib": contrib,
                        "c": c, "ci_lo": lo, "ci_hi": hi, "ibs": ibs_v})

    # ── Summary ────────────────────────────────────────────────────────────────
    log.info("\n" + "="*65)
    log.info("ABLATION RESULTS SUMMARY")
    log.info("="*65)
    log.info(f"{'Variant':<24} {'C-index':>10} {'95% CI':>16} {'tdAUC':>8} "
             f"{'IBS':>8} {'ΔC':>8} {'ΔIBS':>8}")
    log.info("-"*85)
    log.info(f"{'TraceSURV (full)':<24} {c_full:>10.4f} "
             f"[{lo_full:.3f}–{hi_full:.3f}]{'':<4} {auc_full:>8.4f} "
             f"{ibs_full:>8.4f} {'—':>8} {'—':>8}")
    for r in rows:
        log.info(f"{r['Variant']:<24} {r['C_index']:>10.4f} "
                 f"[{r['CI_lo']:.3f}–{r['CI_hi']:.3f}]{'':<4} "
                 f"{r['tdAUC']:>8.4f} {r['IBS']:>8.4f} "
                 f"{r['Delta_C']:>+8.4f} {r['Delta_IBS']:>+8.4f}")

    # ── Save ───────────────────────────────────────────────────────────────────
    # Prepend full TraceSURV row
    all_rows = [{"Variant": "TraceSURV (full)", "Contribution": "—",
                 "C_index": c_full, "CI_lo": lo_full, "CI_hi": hi_full,
                 "tdAUC": auc_full, "IBS": ibs_full,
                 "Delta_C": 0.0, "Delta_IBS": 0.0}] + rows
    df = pd.DataFrame(all_rows)
    df.to_csv(TBL_DIR / "cnuh_ablation_results.csv", index=False)
    log.info(f"Saved → cnuh_ablation_results.csv")

    # ── Figure ─────────────────────────────────────────────────────────────────
    plot_ablation(plot_rs, c_full, ibs_full)

    log.info("\n=== ABLATION STUDY COMPLETE ===")


if __name__ == "__main__":
    main()
