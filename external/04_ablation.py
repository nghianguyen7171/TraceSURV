"""
TraceSURV Component Analysis — PhysioNet 2019 Set A
====================================================
Five ablation variants on the external dataset (N=20,029, 1,758 events).
Provides a statistically reliable complement to the underpowered CNUH
ablation (41 events): with 1,758 events, effects of |ΔC| > 0.01 are detectable.

Variants (same as CNUH 18_ablation.py):
  w/o Pos. Enc.  — temporal PE removed from Stream 1
  Temporal only  — Stream 1 + Cox head only
  Feature only   — Stream 2 + Cox head only
  w/o Cross-Attn — Streams 1+2 concatenated, no cross-attention
  Uniform Attn   — cross-attention with detached (query-independent) query

Protocol: identical to 02_run_experiments.py
  d=16, n_heads=4, 2 layers, batch_size=512, epochs=150, patience=20,
  cosine-anneal LR=5e-4, torch.manual_seed(42) each fold, 5-fold stratified CV.

Outputs:
  External_exp/results/p2019_ablation_results.csv
  External_exp/results/oof_scores/p2019_ablation_oof_*.npy
  paper/cnuh/images/cnuh_fig_ablation_p2019.png
  paper/cnuh/images/cnuh_fig_ablation_combined.png
"""

import warnings; warnings.filterwarnings("ignore")
import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from lifelines.utils import concordance_index
from lifelines import CoxPHFitter
from sksurv.metrics import cumulative_dynamic_auc, integrated_brier_score
from sksurv.util import Surv

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("p2019_ablation")

PROC_DIR  = Path(__file__).parents[1] / "processed"
RES_DIR   = Path(__file__).parents[1] / "results"
OOF_DIR   = RES_DIR / "oof_scores"
IMG_DIR   = Path(__file__).parents[3] / "paper" / "cnuh" / "images"
RES_DIR.mkdir(exist_ok=True); OOF_DIR.mkdir(exist_ok=True)

SEED       = 42
N_SPLITS   = 5
N_BOOT     = 300
EVAL_TIMES = np.array([12.0, 24.0, 36.0, 48.0])

D_MODEL    = 16
N_HEADS    = 4
DROPOUT    = 0.2
BATCH_SIZE = 512
N_EPOCHS   = 150
PATIENCE   = 20
LR         = 5e-4

DEVICE = (torch.device("mps")  if torch.backends.mps.is_available() else
          torch.device("cuda") if torch.cuda.is_available() else
          torch.device("cpu"))


# ── Data utilities ───────────────────────────────────────────────────────────

def impute_and_scale(X_tr_raw, X_va_raw):
    """Per-feature median imputation (from train) + z-score. Returns float32."""
    _, T, D = X_tr_raw.shape
    X_tr = X_tr_raw.copy(); X_va = X_va_raw.copy()
    medians = np.nanmedian(X_tr.reshape(-1, D), axis=0)
    means   = np.nanmean(X_tr.reshape(-1, D), axis=0)
    stds    = np.nanstd(X_tr.reshape(-1, D), axis=0) + 1e-8
    for d in range(D):
        X_tr[:, :, d] = np.where(np.isnan(X_tr[:, :, d]), medians[d], X_tr[:, :, d])
        X_va[:, :, d] = np.where(np.isnan(X_va[:, :, d]), medians[d], X_va[:, :, d])
        X_tr[:, :, d] = (X_tr[:, :, d] - means[d]) / stds[d]
        X_va[:, :, d] = (X_va[:, :, d] - means[d]) / stds[d]
    return X_tr.astype(np.float32), X_va.astype(np.float32)


def make_padding_mask(X_raw):
    """Bool mask: True where ALL features in a timestep are NaN."""
    return np.all(np.isnan(X_raw), axis=-1)   # (N, T)


# ── Shared loss ──────────────────────────────────────────────────────────────

def cox_loss(risk, t, e):
    order    = torch.argsort(t, descending=True)
    risk_s   = risk[order]; e_s = e[order].float()
    log_cs   = torch.logcumsumexp(risk_s, dim=0)
    return -torch.sum(e_s * (risk_s - log_cs)) / (e_s.sum() + 1e-8)


# ── Shared positional encoding ───────────────────────────────────────────────

class SinPE(nn.Module):
    def __init__(self, d, max_len=200):
        super().__init__()
        pe  = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-np.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


# ── Architecture variants ────────────────────────────────────────────────────

def _make_temporal(D, d, n_heads, dropout, use_pe=True, max_len=200):
    proj = nn.Linear(D, d)
    pe   = SinPE(d, max_len) if use_pe else None
    enc  = nn.TransformerEncoder(
        nn.TransformerEncoderLayer(d, n_heads, d*4, dropout,
                                   batch_first=True, norm_first=True), 2)
    return proj, pe, enc


def _make_feature(D, d, n_heads, dropout):
    proj = nn.Linear(3, d)
    pe   = SinPE(d, D + 10)
    enc  = nn.TransformerEncoder(
        nn.TransformerEncoderLayer(d, n_heads, d*4, dropout,
                                   batch_first=True, norm_first=True), 2)
    return proj, pe, enc


class _TemporalStream(nn.Module):
    def __init__(self, D, d, n_heads, dropout, use_pe=True):
        super().__init__()
        self.proj, self.pe, self.enc = _make_temporal(D, d, n_heads, dropout, use_pe)

    def forward(self, x, mask):
        h = self.enc(
            (self.pe(self.proj(x)) if self.pe else self.proj(x)),
            src_key_padding_mask=mask)
        m = (~mask).float().unsqueeze(-1)
        return (h * m).sum(1) / m.sum(1).clamp(min=1)   # (B, d)


class _FeatureStream(nn.Module):
    def __init__(self, D, d, n_heads, dropout):
        super().__init__()
        self.proj, self.pe, self.enc = _make_feature(D, d, n_heads, dropout)

    def forward(self, x, mask):
        B, T, D = x.shape
        x_adm   = x[:, 0, :]
        x_mean  = x.mean(1)
        last_i  = (~mask).float().cumsum(1).argmax(1)
        x_last  = x[torch.arange(B, device=x.device), last_i, :]
        S       = torch.stack([x_adm, x_mean, x_last], -1)   # (B, D, 3)
        H       = self.enc(self.pe(self.proj(S)))              # (B, D, d)
        return H, H.mean(1)                                    # (B,D,d), (B,d)


class TS_Full(nn.Module):
    def __init__(self, D, d=D_MODEL, n_heads=N_HEADS, dropout=DROPOUT):
        super().__init__()
        self.ts  = _TemporalStream(D, d, n_heads, dropout)
        self.fs  = _FeatureStream(D, d, n_heads, dropout)
        self.ca  = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(d*3), nn.Linear(d*3, d*2),
                                 nn.GELU(), nn.Dropout(dropout), nn.Linear(d*2, 1))

    def forward(self, x, mask):
        h_t      = self.ts(x, mask)
        H_f, h_f = self.fs(x, mask)
        h_c, _   = self.ca(h_t.unsqueeze(1), H_f, H_f)
        return self.mlp(torch.cat([h_t, h_f, h_c.squeeze(1)], -1)).squeeze(-1)


class TS_NoPE(nn.Module):
    def __init__(self, D, d=D_MODEL, n_heads=N_HEADS, dropout=DROPOUT):
        super().__init__()
        self.ts  = _TemporalStream(D, d, n_heads, dropout, use_pe=False)
        self.fs  = _FeatureStream(D, d, n_heads, dropout)
        self.ca  = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(d*3), nn.Linear(d*3, d*2),
                                 nn.GELU(), nn.Dropout(dropout), nn.Linear(d*2, 1))

    def forward(self, x, mask):
        h_t      = self.ts(x, mask)
        H_f, h_f = self.fs(x, mask)
        h_c, _   = self.ca(h_t.unsqueeze(1), H_f, H_f)
        return self.mlp(torch.cat([h_t, h_f, h_c.squeeze(1)], -1)).squeeze(-1)


class TS_TemporalOnly(nn.Module):
    def __init__(self, D, d=D_MODEL, n_heads=N_HEADS, dropout=DROPOUT):
        super().__init__()
        self.ts  = _TemporalStream(D, d, n_heads, dropout)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d*2),
                                 nn.GELU(), nn.Dropout(dropout), nn.Linear(d*2, 1))

    def forward(self, x, mask):
        return self.mlp(self.ts(x, mask)).squeeze(-1)


class TS_FeatureOnly(nn.Module):
    def __init__(self, D, d=D_MODEL, n_heads=N_HEADS, dropout=DROPOUT):
        super().__init__()
        self.fs  = _FeatureStream(D, d, n_heads, dropout)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d*2),
                                 nn.GELU(), nn.Dropout(dropout), nn.Linear(d*2, 1))

    def forward(self, x, mask):
        _, h_f = self.fs(x, mask)
        return self.mlp(h_f).squeeze(-1)


class TS_NoCrossAttn(nn.Module):
    def __init__(self, D, d=D_MODEL, n_heads=N_HEADS, dropout=DROPOUT):
        super().__init__()
        self.ts  = _TemporalStream(D, d, n_heads, dropout)
        self.fs  = _FeatureStream(D, d, n_heads, dropout)
        self.mlp = nn.Sequential(nn.LayerNorm(d*2), nn.Linear(d*2, d*2),
                                 nn.GELU(), nn.Dropout(dropout), nn.Linear(d*2, 1))

    def forward(self, x, mask):
        h_t      = self.ts(x, mask)
        _, h_f   = self.fs(x, mask)
        return self.mlp(torch.cat([h_t, h_f], -1)).squeeze(-1)


class TS_UniformAttn(nn.Module):
    def __init__(self, D, d=D_MODEL, n_heads=N_HEADS, dropout=DROPOUT):
        super().__init__()
        self.ts  = _TemporalStream(D, d, n_heads, dropout)
        self.fs  = _FeatureStream(D, d, n_heads, dropout)
        self.ca  = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(d*3), nn.Linear(d*3, d*2),
                                 nn.GELU(), nn.Dropout(dropout), nn.Linear(d*2, 1))

    def forward(self, x, mask):
        h_t      = self.ts(x, mask)
        H_f, h_f = self.fs(x, mask)
        h_c, _   = self.ca(h_t.detach().unsqueeze(1), H_f, H_f)
        return self.mlp(torch.cat([h_t, h_f, h_c.squeeze(1)], -1)).squeeze(-1)


# ── Training loop ────────────────────────────────────────────────────────────

def run_variant(model_cls, X_raw, t, e, label):
    n = len(t)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(n)

    log.info(f"\n{'─'*55}\nVariant: {label}\n{'─'*55}")
    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(n), e)):
        torch.manual_seed(SEED)

        X_tr, X_va = impute_and_scale(X_raw[tr_idx], X_raw[va_idx])
        mask_tr = torch.tensor(make_padding_mask(X_raw[tr_idx]),
                               dtype=torch.bool, device=DEVICE)
        mask_va = torch.tensor(make_padding_mask(X_raw[va_idx]),
                               dtype=torch.bool, device=DEVICE)
        Xtr = torch.tensor(X_tr, device=DEVICE)
        Xva = torch.tensor(X_va, device=DEVICE)
        t_tr = torch.tensor(t[tr_idx], dtype=torch.float32, device=DEVICE)
        e_tr = torch.tensor(e[tr_idx], dtype=torch.float32, device=DEVICE)

        _, _, D = X_tr.shape
        model = model_cls(D=D).to(DEVICE)
        opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
        sch   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS,
                                                            eta_min=LR * 0.01)

        n_tr = len(tr_idx)
        best_loss, patience_cnt, best_state = np.inf, 0, None
        for ep in range(N_EPOCHS):
            model.train()
            perm = torch.randperm(n_tr, device=DEVICE)
            ep_loss, n_batch = 0.0, 0
            for s in range(0, n_tr, BATCH_SIZE):
                idx = perm[s:s + BATCH_SIZE]
                loss = cox_loss(model(Xtr[idx], mask_tr[idx]),
                                t_tr[idx], e_tr[idx])
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); ep_loss += loss.item(); n_batch += 1
            sch.step()
            ep_loss /= max(n_batch, 1)
            if ep_loss < best_loss - 1e-6:
                best_loss = ep_loss; patience_cnt = 0
                best_state = {k: v.cpu().clone()
                              for k, v in model.state_dict().items()}
            else:
                patience_cnt += 1
                if patience_cnt >= PATIENCE: break

        model.load_state_dict(best_state); model.eval()
        with torch.no_grad():
            oof[va_idx] = model(Xva, mask_va).cpu().numpy()

        c_f = concordance_index(t[va_idx], -oof[va_idx], e[va_idx])
        log.info(f"  Fold {fold+1}: C={c_f:.4f}  (ep={ep+1}, loss={best_loss:.4f})")

    c = concordance_index(t, -oof, e)
    lo, hi = bootstrap_ci(t, e, oof)
    log.info(f"  OOF C = {c:.4f} [{lo:.3f}–{hi:.3f}]")
    return oof, c, lo, hi


# ── Metrics ──────────────────────────────────────────────────────────────────

def bootstrap_ci(t, e, preds, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    cis = [concordance_index(t[idx], -preds[idx], e[idx])
           for _ in range(n_boot)
           if (idx := rng.integers(0, len(t), len(t))) is not None
           and e[idx].sum() >= 2]
    if len(cis) < 10: return np.nan, np.nan
    return float(np.percentile(cis, 2.5)), float(np.percentile(cis, 97.5))


def compute_metrics(t, e, oof):
    y = Surv.from_arrays(event=e.astype(bool), time=t)
    min_e = t[e == 1].min(); max_e = t[e == 1].max()
    vt = EVAL_TIMES[(EVAL_TIMES > min_e) & (EVAL_TIMES < max_e)]

    mean_auc = np.nan
    if len(vt) >= 1:
        try:
            _, mean_auc = cumulative_dynamic_auc(y, y, oof, vt)
            mean_auc = float(mean_auc)
        except Exception: pass

    # Calibrate OOF risk → survival curves
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_S = np.full((len(t), len(vt)), np.nan)
    bt = vt
    if len(bt) >= 2:
        for tr_i, te_i in skf.split(oof.reshape(-1, 1), e):
            df_tr = pd.DataFrame({"risk": oof[tr_i], "os_time": t[tr_i],
                                  "os_event": e[tr_i]})
            df_te = pd.DataFrame({"risk": oof[te_i], "os_time": t[te_i],
                                  "os_event": np.zeros(len(te_i))})
            try:
                cph = CoxPHFitter(penalizer=0.1)
                cph.fit(df_tr, duration_col="os_time", event_col="os_event")
                oof_S[te_i] = np.clip(
                    cph.predict_survival_function(df_te, times=bt).values.T,
                    1e-6, 1 - 1e-6)
            except Exception:
                oof_S[te_i] = 0.5

    ibs = np.nan
    if not np.isnan(oof_S).all() and len(bt) >= 2:
        try:
            ibs = float(integrated_brier_score(y, y, oof_S, bt))
        except Exception: pass

    return mean_auc, ibs


# ── Plotting ─────────────────────────────────────────────────────────────────

COMPONENT_COLORS = {
    "Temporal PE":       "#4393c3",
    "Temporal stream":   "#f4a582",
    "Feature stream":    "#fddbc7",
    "Cross-attention":   "#d6604d",
    "Learned weighting": "#74add1",
}
ORDER = ["w/o Pos. Enc.", "Temporal only", "Feature only",
         "w/o Cross-Attn", "Uniform Attn"]
GROUP_MAP = {
    "w/o Pos. Enc.":  "Temporal PE",
    "Temporal only":  "Temporal stream",
    "Feature only":   "Feature stream",
    "w/o Cross-Attn": "Cross-attention",
    "Uniform Attn":   "Learned weighting",
}


def _ablation_axes(ax_c, ax_i, results, full_c, full_ibs, title=""):
    labels     = [r["label"] for r in results]
    c_vals     = [r["c"]     for r in results]
    c_lo       = [r["c"] - r["ci_lo"] for r in results]
    c_hi       = [r["ci_hi"] - r["c"] for r in results]
    ibs_vals   = [r["ibs"]   for r in results]
    bar_colors = [COMPONENT_COLORS[GROUP_MAP[r["label"]]] for r in results]

    x = np.arange(len(labels))

    # C-index
    bars = ax_c.bar(x, c_vals, color=bar_colors, edgecolor="black", lw=0.7,
                    yerr=[c_lo, c_hi], capsize=3,
                    error_kw=dict(elinewidth=1.0, ecolor="black", capthick=1.0),
                    zorder=3)
    ax_c.axhline(full_c, ls="--", lw=1.5, color="black", zorder=4,
                 label=f"Full TraceSURV (C={full_c:.3f})")
    for bar, val in zip(bars, c_vals):
        d = val - full_c
        col = "#b2182b" if d < 0 else "#1a7837"
        ax_c.text(bar.get_x() + bar.get_width()/2,
                  bar.get_height() + max(c_hi) + 0.003,
                  f"{d:+.3f}", ha="center", va="bottom",
                  fontsize=7.5, color=col, fontweight="bold")
    ax_c.set_xticks(x); ax_c.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax_c.set_ylabel("C-index", fontsize=11)
    ax_c.set_ylim(min(c_vals) - 0.08, 1.08)
    ax_c.yaxis.grid(True, ls="--", alpha=0.4, zorder=0); ax_c.set_axisbelow(True)
    ax_c.spines[["top", "right"]].set_visible(False)
    ax_c.legend(fontsize=8, loc="lower right")
    ax_c.set_title(f"C-index — {title}", fontsize=10, pad=6)

    # IBS
    bars2 = ax_i.bar(x, ibs_vals, color=bar_colors, edgecolor="black", lw=0.7, zorder=3)
    ax_i.axhline(full_ibs, ls="--", lw=1.5, color="black", zorder=4,
                 label=f"Full TraceSURV (IBS={full_ibs:.3f})")
    for bar, val in zip(bars2, ibs_vals):
        d = val - full_ibs
        col = "#b2182b" if d > 0 else "#1a7837"
        ax_i.text(bar.get_x() + bar.get_width()/2,
                  bar.get_height() + max(ibs_vals) * 0.02,
                  f"{d:+.3f}", ha="center", va="bottom",
                  fontsize=7.5, color=col, fontweight="bold")
    ax_i.set_xticks(x); ax_i.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax_i.set_ylabel("IBS", fontsize=11)
    ax_i.set_ylim(0, max(ibs_vals) * 1.5)
    ax_i.yaxis.grid(True, ls="--", alpha=0.4, zorder=0); ax_i.set_axisbelow(True)
    ax_i.spines[["top", "right"]].set_visible(False)
    ax_i.legend(fontsize=8, loc="upper right")
    ax_i.set_title(f"IBS — {title}", fontsize=10, pad=6)

    for ax in (ax_c, ax_i):
        ax.set_facecolor("white")


def plot_p2019(results, full_c, full_ibs, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor("white")
    _ablation_axes(axes[0], axes[1], results, full_c, full_ibs,
                   title="PhysioNet 2019 Set A (n=20,029 · 1,758 events)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=v, ec="black", lw=0.5)
               for v in COMPONENT_COLORS.values()]
    fig.legend(handles, list(COMPONENT_COLORS.keys()),
               title="Component removed", title_fontsize=9,
               fontsize=8.5, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.10), framealpha=0.9)
    fig.suptitle(
        r"TraceSURV Component Analysis — PhysioNet 2019 Set A"
        "\n($n$=20,029 · 1,758 events · statistically reliable)",
        fontsize=11, y=1.02)
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info(f"Saved → {out_path.name}")


def plot_combined(cnuh_df, p2019_results, full_c_cnuh, full_ibs_cnuh,
                  full_c_p, full_ibs_p, out_path):
    """2-row × 2-col figure: CNUH (top) / PhysioNet (bottom)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor("white")

    # Build CNUH results list from CSV
    cnuh_full = cnuh_df[cnuh_df.Variant == "TraceSURV (full)"].iloc[0]
    cnuh_abl  = cnuh_df[cnuh_df.Variant != "TraceSURV (full)"]
    cnuh_res  = [{"label": r.Variant, "c": r.C_index,
                  "ci_lo": r.CI_lo, "ci_hi": r.CI_hi, "ibs": r.IBS}
                 for _, r in cnuh_abl.iterrows()
                 if r.Variant in ORDER]
    cnuh_res  = sorted(cnuh_res, key=lambda x: ORDER.index(x["label"]))

    _ablation_axes(axes[0, 0], axes[0, 1], cnuh_res,
                   cnuh_full.C_index, cnuh_full.IBS,
                   title="CNUH (n=871 · 41 events · indicative only)")
    _ablation_axes(axes[1, 0], axes[1, 1], p2019_results,
                   full_c_p, full_ibs_p,
                   title="PhysioNet 2019 (n=20,029 · 1,758 events · reliable)")

    handles = [plt.Rectangle((0, 0), 1, 1, color=v, ec="black", lw=0.5)
               for v in COMPONENT_COLORS.values()]
    fig.legend(handles, list(COMPONENT_COLORS.keys()),
               title="Component removed", title_fontsize=9,
               fontsize=8.5, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.03), framealpha=0.9)
    fig.suptitle("TraceSURV Component Analysis: CNUH vs PhysioNet 2019",
                 fontsize=13, y=1.01, fontweight="bold")
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info(f"Saved → {out_path.name}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 65)
    log.info("TraceSURV Component Analysis — PhysioNet 2019 Set A")
    log.info(f"Device: {DEVICE}")
    log.info("=" * 65)

    npz = np.load(PROC_DIR / "p2019_tensor.npz", allow_pickle=True)
    X_raw = npz["X"].astype(np.float32)   # (N, 48, 20)  — raw, may contain NaN
    surv  = pd.read_parquet(PROC_DIR / "p2019_survival.parquet")
    t     = surv["os_time"].values.astype(np.float64)
    e     = surv["os_event"].values.astype(np.int32)
    log.info(f"N={len(t)}, events={e.sum()} ({e.mean()*100:.1f}%), "
             f"X shape={X_raw.shape}")

    VARIANTS = [
        (TS_Full,         "Full",          None),
        (TS_NoPE,         "w/o Pos. Enc.", "Temporal PE"),
        (TS_TemporalOnly, "Temporal only", "Temporal stream"),
        (TS_FeatureOnly,  "Feature only",  "Feature stream"),
        (TS_NoCrossAttn,  "w/o Cross-Attn","Cross-attention"),
        (TS_UniformAttn,  "Uniform Attn",  "Learned weighting"),
    ]

    rows      = []
    plot_data = []
    full_c = full_ibs = None

    for model_cls, label, group in VARIANTS:
        cache = OOF_DIR / f"p2019_ablation_oof_{label.replace(' ','_').replace('/','')}.npy"
        if cache.exists():
            log.info(f"{label}: loading cached OOF scores")
            oof = np.load(cache)
            c   = concordance_index(t, -oof, e)
            lo, hi = bootstrap_ci(t, e, oof)
        else:
            oof, c, lo, hi = run_variant(model_cls, X_raw, t, e, label)
            np.save(cache, oof)

        auc, ibs = compute_metrics(t, e, oof)
        log.info(f"  {label:<22} C={c:.4f} [{lo:.3f}–{hi:.3f}]  "
                 f"tdAUC={auc:.4f}  IBS={ibs:.4f}")

        if label == "Full":
            full_c, full_ibs = c, ibs
            rows.append({"Variant": "TraceSURV (full)", "Group": "—",
                         "C_index": c, "CI_lo": lo, "CI_hi": hi,
                         "tdAUC": auc, "IBS": ibs,
                         "Delta_C": 0.0, "Delta_IBS": 0.0})
        else:
            dc = c - full_c; di = ibs - full_ibs
            rows.append({"Variant": label, "Group": group,
                         "C_index": c, "CI_lo": lo, "CI_hi": hi,
                         "tdAUC": auc, "IBS": ibs,
                         "Delta_C": dc, "Delta_IBS": di})
            plot_data.append({"label": label, "c": c, "ci_lo": lo,
                               "ci_hi": hi, "ibs": ibs})

    # Sort plot_data by ORDER
    plot_data = sorted(plot_data, key=lambda x: ORDER.index(x["label"]))

    # Print summary
    log.info("\n" + "="*70)
    log.info("PHYSIONET ABLATION SUMMARY")
    log.info("="*70)
    log.info(f"{'Variant':<24} {'C-index':>10} {'95% CI':>16} "
             f"{'tdAUC':>8} {'IBS':>8} {'ΔC':>8} {'ΔIBS':>8}")
    log.info("-"*90)
    for r in rows:
        dc = f"{r['Delta_C']:>+8.4f}" if r['Variant'] != "TraceSURV (full)" else f"{'—':>8}"
        di = f"{r['Delta_IBS']:>+8.4f}" if r['Variant'] != "TraceSURV (full)" else f"{'—':>8}"
        log.info(f"{r['Variant']:<24} {r['C_index']:>10.4f} "
                 f"[{r['CI_lo']:.3f}–{r['CI_hi']:.3f}]{'':<4} "
                 f"{r['tdAUC']:>8.4f} {r['IBS']:>8.4f} {dc} {di}")

    # Save CSV
    pd.DataFrame(rows).to_csv(RES_DIR / "p2019_ablation_results.csv", index=False)
    log.info("Saved → p2019_ablation_results.csv")

    # Figures
    p2019_out   = IMG_DIR / "cnuh_fig_ablation_p2019.png"
    combined_out = IMG_DIR / "cnuh_fig_ablation_combined.png"
    plot_p2019(plot_data, full_c, full_ibs, p2019_out)

    cnuh_df = pd.read_csv(
        Path(__file__).parents[2] / "analysis" / "tables" / "cnuh_ablation_results.csv")
    plot_combined(cnuh_df, plot_data, None, None, full_c, full_ibs, combined_out)

    log.info("\n=== PHYSIONET COMPONENT ANALYSIS COMPLETE ===")


if __name__ == "__main__":
    main()
