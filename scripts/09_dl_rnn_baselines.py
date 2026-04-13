"""CNUH ICU — Phase 2a: LSTM-Cox and GRU-Cox on Raw Hourly Sequences

Uses raw hourly time-series (up to 100h, 28 features per time step) with a
recurrent encoder + Cox partial likelihood loss.

Architecture:
  LSTM/GRU(input=28, hidden=64, layers=2) → Dropout → Linear(64→1) → risk score
  Cox PL loss (Breslow) on final hidden state at each patient's event/censoring time.

Key design choices:
  - Full patient sequences from TS=1 to os_time (strictly, no future leakage)
  - Variable-length sequences padded and packed (pack_padded_sequence)
  - Per-fold z-score normalisation (fit on training rows, transform test)
  - Full-batch training (all ~697 training patients per step) — avoids losing
    rare events across mini-batches
  - Early stopping on training loss (patience=15, no val split due to EPV=0.34)
  - MPS (Apple Silicon) if available, else CPU

Models evaluated:
  1. LSTM-Cox (hidden=64, layers=2, dropout=0.3)
  2. GRU-Cox  (hidden=64, layers=2, dropout=0.3)

Metrics (consistent with script 12):
  C-index, tdAUC@24/48/72h, IBS, Brier@48h, event_rate_ratio — all 95% CI

Outputs:
  data/CNUH_phase2a_oof_scores.parquet
  analysis/tables/cnuh_phase2a_results.csv
  analysis/figures/cnuh_fig26_lstm_training_loss.png
  analysis/figures/cnuh_fig27_dl_comparison.png
"""

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from lifelines.statistics import logrank_test
from lifelines import KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts
from lifelines import CoxPHFitter
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sksurv.metrics import brier_score, cumulative_dynamic_auc, integrated_brier_score
from sksurv.util import Surv
from lifelines.utils import concordance_index
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("cnuh_dl")

ROOT    = Path(__file__).parents[1]
DATA    = ROOT / "data"
FIG_DIR = ROOT / "analysis" / "figures"
TBL_DIR = ROOT / "analysis" / "tables"

SEED       = 42
N_SPLITS   = 5
N_BOOT     = 300
DPI        = 300
EVAL_TIMES = np.array([24.0, 48.0, 72.0])

# 28 features (matching static survival features)
FEAT_COLS = [
    "Age", "Gender", "SBP", "BT", "RR", "HR", "SaO2", "SaO2_measured",
    "Total bilirubin", "AST", "ALT", "Total calcium", "Lactate",
    "Alkaline phosphatase", "platelet", "Creatinin", "CRP", "Albumin", "Hgb",
    "BUN", "Total protein", "Potassium", "Chloride", "Sodium",
    "Potassium_missing", "Chloride_missing", "Sodium_missing", "Glucose_missing",
]

# Device selection
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")


# ── Utilities ─────────────────────────────────────────────────────────────────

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
    lr       = logrank_test(t[top_mask], t[bot_mask],
                            event_observed_A=e[top_mask],
                            event_observed_B=e[bot_mask])
    n_top    = top_mask.sum()
    n_bot    = bot_mask.sum()
    top_rate = e[top_mask].sum() / n_top
    bot_rate = e[bot_mask].sum() / n_bot
    ratio    = ((e[top_mask].sum() + 0.5) / n_top) / ((e[bot_mask].sum() + 0.5) / n_bot)
    return float(lr.p_value), float(top_rate), float(bot_rate), float(ratio)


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
        if len(vals) >= 10:
            ci_per_time[f"tdAUC_{int(vt)}h"] = (
                float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))
        else:
            ci_per_time[f"tdAUC_{int(vt)}h"] = (np.nan, np.nan)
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
    bt_idx = np.array([np.where(eval_times == b)[0][0] for b in bt])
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
    """OOF Cox calibration: convert risk scores to survival probability matrix."""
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
    """Compute all metrics + 95% bootstrap CIs from aligned OOF predictions."""
    metrics = {}

    # 1. C-index
    c = concordance_index(t, -oof_p, e)
    ci_lo, ci_hi = bootstrap_ci(t, e, oof_p, n_boot=n_boot)
    metrics["C_index"] = c
    metrics["CI_lo"]   = ci_lo
    metrics["CI_hi"]   = ci_hi

    # 2. Time-dependent AUC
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

    # 2b. Bootstrap CI tdAUC
    ci_per_time, ci_mean = _bootstrap_tdauc(t, e, oof_p, eval_times, n_boot=n_boot)
    for key, (lo, hi) in ci_per_time.items():
        metrics[f"{key}_lo"] = lo
        metrics[f"{key}_hi"] = hi
    metrics["mean_tdAUC_lo"], metrics["mean_tdAUC_hi"] = ci_mean

    # 3. IBS / Brier
    if oof_S is not None and not np.all(np.isnan(oof_S)):
        valid_mask = ~np.any(np.isnan(oof_S), axis=1)
        t_v, e_v, S_v = t[valid_mask], e[valid_mask], oof_S[valid_mask]
        y_v  = Surv.from_arrays(event=e_v.astype(bool), time=t_v)
        min_e2 = t_v[e_v == 1].min() if e_v.sum() > 0 else eval_times[0]
        max_e2 = t_v[e_v == 1].max() if e_v.sum() > 0 else eval_times[-1]
        bt    = eval_times[(eval_times > min_e2) & (eval_times < max_e2)]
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

    # 3b. Bootstrap CI IBS/Brier
    ibs_ci, bs_cis = _bootstrap_ibs_brier(t, e, oof_S, eval_times, n_boot=n_boot)
    metrics["IBS_lo"], metrics["IBS_hi"] = ibs_ci
    for vt in eval_times:
        key = f"BS_{int(vt)}h"
        lo, hi = bs_cis.get(key, (np.nan, np.nan))
        metrics[f"{key}_lo"] = lo
        metrics[f"{key}_hi"] = hi

    # 4. KM stratification
    lr_p, top_rate, bot_rate, ratio = km_event_rates(t, e, oof_p, n_groups=3)
    metrics["logrank_p"]        = lr_p
    metrics["event_rate_top"]   = top_rate
    metrics["event_rate_bot"]   = bot_rate
    metrics["event_rate_ratio"] = ratio

    # 4b. Bootstrap CI event rate ratio
    er_lo, er_hi = _bootstrap_event_ratio(t, e, oof_p, n_boot=n_boot)
    metrics["event_rate_ratio_lo"] = er_lo
    metrics["event_rate_ratio_hi"] = er_hi

    return metrics


# ── Data preparation ──────────────────────────────────────────────────────────

def build_sequences(df_clean, static_df, feat_cols, max_seq=100):
    """
    Build padded 3-D sequence array and lengths for all patients.

    Returns:
      seqs    : np.ndarray (N, max_seq, D) — zero-padded, float32
      lengths : np.ndarray (N,) int — actual sequence length per patient
      patient_order : list of Patient IDs matching row order of seqs
    """
    patients = static_df["Patient"].values
    n        = len(patients)
    d        = len(feat_cols)
    seqs     = np.zeros((n, max_seq, d), dtype=np.float32)
    lengths  = np.zeros(n, dtype=np.int64)

    # Pre-filter and group
    grp = df_clean[df_clean["TS"] <= df_clean["Patient"].map(
        static_df.set_index("Patient")["os_time"])].groupby("Patient")

    for i, pat in enumerate(patients):
        if pat not in grp.groups:
            lengths[i] = 1  # minimum length 1
            continue
        rows = grp.get_group(pat).sort_values("TS")
        # Keep rows where TS <= os_time (safety filter)
        os_t = static_df.loc[static_df["Patient"] == pat, "os_time"].values[0]
        rows = rows[rows["TS"] <= os_t]
        T_i  = min(len(rows), max_seq)
        if T_i == 0:
            T_i = 1
        lengths[i] = T_i
        vals = rows[feat_cols].values[:T_i].astype(np.float32)
        seqs[i, :T_i, :] = vals

    return seqs, lengths, list(patients)


# ── Model architectures ───────────────────────────────────────────────────────

class RNNCox(nn.Module):
    """LSTM or GRU encoder with linear Cox risk head."""

    def __init__(self, input_dim=28, hidden_dim=64, n_layers=2,
                 dropout=0.3, rnn_type="LSTM"):
        super().__init__()
        rnn_cls = nn.LSTM if rnn_type == "LSTM" else nn.GRU
        self.rnn_type = rnn_type
        self.rnn = rnn_cls(
            input_dim, hidden_dim, n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths):
        """
        x       : (B, T, D) float32
        lengths : (B,) int64 — actual seq lengths (sorted descending for packing)
        Returns : (B,) risk scores
        """
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        if self.rnn_type == "LSTM":
            _, (h, _) = self.rnn(packed)
        else:
            _, h = self.rnn(packed)
        # h: (n_layers, B, hidden); take last layer
        out  = self.drop(h[-1])         # (B, hidden)
        risk = self.head(out).squeeze(-1)  # (B,)
        return risk


# ── Cox partial likelihood loss (Breslow) ─────────────────────────────────────

def cox_ph_loss(risk, t, e):
    """
    Negative log partial likelihood (Breslow approximation).
    risk : (B,) float — log relative hazard
    t    : (B,) float — observed times
    e    : (B,) float — event indicator
    """
    order      = torch.argsort(t, descending=True)
    risk_ord   = risk[order]
    e_ord      = e[order]
    # log( sum_{j in R(t_i)} exp(risk_j) ) via cumsum in descending-time order
    log_cs_exp = torch.logcumsumexp(risk_ord, dim=0)
    nll        = -torch.sum(e_ord * (risk_ord - log_cs_exp))
    n_events   = e_ord.sum().clamp(min=1.0)
    return nll / n_events


# ── Training & OOF evaluation ─────────────────────────────────────────────────

def train_rnn_cox(
    seqs_tr, lengths_tr, t_tr, e_tr,
    seqs_te, lengths_te,
    rnn_type="LSTM", hidden_dim=64, n_layers=2, dropout=0.3,
    lr=1e-3, weight_decay=1e-4, n_epochs=150, patience=20,
    device=DEVICE, seed=SEED,
):
    """
    Train RNN-Cox on training data and return risk scores for test data.
    Returns (test_risk, train_losses) as numpy arrays.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = RNNCox(input_dim=seqs_tr.shape[2], hidden_dim=hidden_dim,
                   n_layers=n_layers, dropout=dropout, rnn_type=rnn_type).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr*0.01)

    # Move training data to device (full-batch — ~700 patients × 100 × 28 ≈ 7 MB)
    X_tr  = torch.from_numpy(seqs_tr).to(device)
    L_tr  = torch.from_numpy(lengths_tr)
    t_tr_ = torch.from_numpy(t_tr.astype(np.float32)).to(device)
    e_tr_ = torch.from_numpy(e_tr.astype(np.float32)).to(device)

    best_loss   = np.inf
    best_state  = None
    no_improve  = 0
    train_losses = []

    model.train()
    for epoch in range(n_epochs):
        opt.zero_grad()
        risk = model(X_tr, L_tr)
        loss = cox_ph_loss(risk, t_tr_, e_tr_)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        sched.step()

        loss_val = loss.item()
        train_losses.append(loss_val)

        if loss_val < best_loss - 1e-5:
            best_loss   = loss_val
            best_state  = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve  = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)

    # Predict test fold
    model.eval()
    with torch.no_grad():
        X_te  = torch.from_numpy(seqs_te).to(device)
        L_te  = torch.from_numpy(lengths_te)
        risk_te = model(X_te, L_te).cpu().numpy()

    return risk_te, train_losses, best_loss


def oof_rnn_cox(seqs, lengths, t, e, rnn_type="LSTM",
                hidden_dim=64, n_layers=2, dropout=0.3,
                lr=1e-3, weight_decay=1e-4, n_epochs=150, patience=20):
    """
    5-fold OOF RNN-Cox. Returns aligned risk score array and fold training losses.
    """
    skf    = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    n      = len(t)
    oof_p  = np.zeros(n)
    all_losses = []   # list of loss curves per fold

    for fold, (tr_idx, te_idx) in enumerate(skf.split(seqs, e)):
        log.info(f"  Fold {fold+1}/{N_SPLITS}: train={len(tr_idx)}, "
                 f"test={len(te_idx)}, events_train={e[tr_idx].sum()}")

        # Per-fold feature normalisation (fit on training rows)
        sc = StandardScaler()
        # Flatten to (n_train * max_T, D), fit, reshape back
        n_tr = len(tr_idx)
        n_te = len(te_idx)
        max_T = seqs.shape[1]
        D     = seqs.shape[2]

        flat_tr = seqs[tr_idx].reshape(-1, D)
        sc.fit(flat_tr)
        seqs_tr_norm = sc.transform(flat_tr).reshape(n_tr, max_T, D).astype(np.float32)
        seqs_te_norm = sc.transform(seqs[te_idx].reshape(-1, D)).reshape(n_te, max_T, D).astype(np.float32)

        risk_te, fold_losses, best_loss = train_rnn_cox(
            seqs_tr_norm, lengths[tr_idx],
            t[tr_idx], e[tr_idx],
            seqs_te_norm, lengths[te_idx],
            rnn_type=rnn_type, hidden_dim=hidden_dim, n_layers=n_layers,
            dropout=dropout, lr=lr, weight_decay=weight_decay,
            n_epochs=n_epochs, patience=patience,
        )

        oof_p[te_idx] = risk_te
        all_losses.append(fold_losses)
        c_fold = concordance_index(t[te_idx], -risk_te, e[te_idx])
        log.info(f"    Best loss={best_loss:.4f}, fold C={c_fold:.4f}, "
                 f"epochs run={len(fold_losses)}")

    return oof_p, all_losses


# ── Figures ───────────────────────────────────────────────────────────────────

def fig_training_loss(all_losses_lstm, all_losses_gru):
    """Training loss curves for all folds of LSTM and GRU."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for ax, (all_losses, title) in zip(axes, [
        (all_losses_lstm, "LSTM-Cox"),
        (all_losses_gru,  "GRU-Cox"),
    ]):
        colors = plt.cm.tab10(np.linspace(0, 1, len(all_losses)))
        for fold_i, (losses, color) in enumerate(zip(all_losses, colors)):
            ax.plot(losses, color=color, linewidth=1.5,
                    label=f"Fold {fold_i+1} (min={min(losses):.3f})")
        ax.set_xlabel("Epoch", fontsize=10)
        ax.set_ylabel("Cox NLL loss", fontsize=10)
        ax.set_title(f"{title} — Training Loss per Fold", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle("CNUH ICU — Phase 2a DL Training Convergence\n"
                 "(Full-batch Cox PL, MPS accelerated)", fontsize=11, y=1.02)
    fig.tight_layout()
    savefig(fig, "cnuh_fig26_lstm_training_loss")


def fig_dl_comparison(results_df, phase1_df=None):
    """
    Multi-metric comparison: DL models vs Phase 1 best models.
    Horizontal bar chart grouped by metric.
    """
    compare_models = results_df["Model"].tolist()
    if phase1_df is not None:
        compare_models = phase1_df["Model"].tolist() + compare_models

    metrics = ["C_index", "mean_tdAUC", "IBS", "event_rate_ratio"]
    titles  = ["C-index (↑)", "Mean tdAUC (↑)", "IBS (↓ better)", "Event Rate Ratio (↑)"]

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))

    cat_colors = {
        "DL":       "#E84393",
        "ML":       "#D65F5F",
        "Cox":      "#4878CF",
        "Ensemble": "#9C59B6",
    }

    for ax, metric, title in zip(axes, metrics, titles):
        sub = results_df[["Model", "Category", metric]].dropna(subset=[metric])
        lo_col = f"{metric}_lo"
        hi_col = f"{metric}_hi"
        has_ci = lo_col in results_df.columns and hi_col in results_df.columns

        sub = sub.sort_values(metric, ascending=(metric == "IBS"))
        y_pos = np.arange(len(sub))

        for i, (_, row) in enumerate(sub.iterrows()):
            color = cat_colors.get(row["Category"], "#888")
            ax.barh(y_pos[i], row[metric], color=color, height=0.65, alpha=0.85)
            if has_ci:
                lo = results_df.loc[results_df["Model"] == row["Model"], lo_col].values[0]
                hi = results_df.loc[results_df["Model"] == row["Model"], hi_col].values[0]
                if not (np.isnan(lo) or np.isnan(hi)):
                    ax.errorbar(row[metric], y_pos[i],
                                xerr=[[row[metric]-lo], [hi-row[metric]]],
                                fmt="none", color="black", capsize=3, linewidth=1.2)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["Model"], fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="x", alpha=0.3)

    from matplotlib.patches import Patch
    legend_items = [Patch(facecolor=v, label=k) for k, v in cat_colors.items()]
    axes[0].legend(handles=legend_items, fontsize=8, loc="lower right")

    fig.suptitle("CNUH ICU — DL (LSTM/GRU) vs ML/Cox Comparison\n"
                 "OOF 5-fold CV; N=871, 41 events", fontsize=11, y=1.02)
    fig.tight_layout()
    savefig(fig, "cnuh_fig27_dl_comparison")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 65)
    log.info("CNUH — Phase 2a: LSTM-Cox & GRU-Cox on Raw Sequences")
    log.info(f"Device: {DEVICE}")
    log.info("=" * 65)

    # ── Load data ──────────────────────────────────────────────────────────────
    df_clean = pd.read_parquet(DATA / "CNUH_clean.parquet")
    static   = pd.read_parquet(DATA / "CNUH_survival_static.parquet")

    t = static["os_time"].values.astype(np.float64)
    e = static["os_event"].values.astype(np.int32)

    log.info(f"Patients: {len(t)}, Events: {e.sum()} ({e.mean()*100:.1f}%)")

    # ── Build padded sequence array ────────────────────────────────────────────
    log.info("\nBuilding padded sequences (TS ≤ os_time) ...")

    # Pre-filter clean data: keep only TS <= patient's os_time
    os_map    = static.set_index("Patient")["os_time"].to_dict()
    df_seq    = df_clean.copy()
    df_seq    = df_seq[df_seq["TS"] <= df_seq["Patient"].map(os_map)]

    seqs, lengths, patient_order = build_sequences(df_seq, static, FEAT_COLS, max_seq=100)

    log.info(f"Sequences shape: {seqs.shape}")
    log.info(f"Lengths: min={lengths.min()}, median={np.median(lengths):.0f}, "
             f"max={lengths.max()}")

    # ── Model 1: LSTM-Cox ──────────────────────────────────────────────────────
    log.info("\n" + "─" * 50)
    log.info("Training LSTM-Cox (hidden=64, layers=2, dropout=0.3) ...")
    log.info("─" * 50)

    torch.manual_seed(SEED)
    lstm_oof_p, lstm_losses = oof_rnn_cox(
        seqs, lengths, t, e,
        rnn_type="LSTM", hidden_dim=64, n_layers=2, dropout=0.3,
        lr=1e-3, weight_decay=1e-4, n_epochs=200, patience=25,
    )
    c_lstm = concordance_index(t, -lstm_oof_p, e)
    log.info(f"\nLSTM-Cox OOF C-index: {c_lstm:.4f}")

    # ── Model 2: GRU-Cox ───────────────────────────────────────────────────────
    log.info("\n" + "─" * 50)
    log.info("Training GRU-Cox (hidden=64, layers=2, dropout=0.3) ...")
    log.info("─" * 50)

    torch.manual_seed(SEED)
    gru_oof_p, gru_losses = oof_rnn_cox(
        seqs, lengths, t, e,
        rnn_type="GRU", hidden_dim=64, n_layers=2, dropout=0.3,
        lr=1e-3, weight_decay=1e-4, n_epochs=200, patience=25,
    )
    c_gru = concordance_index(t, -gru_oof_p, e)
    log.info(f"\nGRU-Cox OOF C-index: {c_gru:.4f}")

    # ── Compute full metrics ───────────────────────────────────────────────────
    log.info("\nComputing full metrics (including bootstrap CIs) ...")

    log.info("  Cox-calibrating LSTM survival functions ...")
    lstm_S = _oof_cox_calibrate(lstm_oof_p, t, e, EVAL_TIMES)
    log.info("  Cox-calibrating GRU survival functions ...")
    gru_S  = _oof_cox_calibrate(gru_oof_p, t, e, EVAL_TIMES)

    log.info("  Computing LSTM metrics ...")
    lstm_metrics = compute_metrics(t, e, lstm_oof_p, lstm_S, EVAL_TIMES)
    log.info("  Computing GRU metrics ...")
    gru_metrics  = compute_metrics(t, e, gru_oof_p,  gru_S,  EVAL_TIMES)

    # ── Save OOF scores ────────────────────────────────────────────────────────
    oof_df = pd.DataFrame({
        "Patient":      patient_order,
        "os_time":      t,
        "os_event":     e,
        "risk_lstm_cox": lstm_oof_p,
        "risk_gru_cox":  gru_oof_p,
    })
    oof_df.to_parquet(DATA / "CNUH_phase2a_oof_scores.parquet", index=False)
    log.info(f"\nSaved OOF scores → CNUH_phase2a_oof_scores.parquet")

    # ── Results table ──────────────────────────────────────────────────────────
    log.info("\n" + "=" * 65)
    log.info("RESULTS SUMMARY")
    log.info("=" * 65)

    rows = [
        {"Model": "LSTM-Cox (seq, hidden=64)", "Category": "DL", **lstm_metrics},
        {"Model": "GRU-Cox  (seq, hidden=64)", "Category": "DL", **gru_metrics},
    ]
    results_df = pd.DataFrame(rows)

    def _fmt(val, lo, hi):
        if pd.isna(val):
            return "n/a"
        if pd.isna(lo) or pd.isna(hi):
            return f"{val:.3f}"
        return f"{val:.3f} [{lo:.3f}–{hi:.3f}]"

    results_df["C_str"]     = results_df.apply(
        lambda r: _fmt(r["C_index"], r["CI_lo"], r["CI_hi"]), axis=1)
    results_df["tdAUC_str"] = results_df.apply(
        lambda r: _fmt(r["mean_tdAUC"], r["mean_tdAUC_lo"], r["mean_tdAUC_hi"]), axis=1)
    results_df["IBS_str"]   = results_df.apply(
        lambda r: _fmt(r["IBS"], r["IBS_lo"], r["IBS_hi"]), axis=1)
    results_df["ratio_str"] = results_df.apply(
        lambda r: _fmt(r["event_rate_ratio"],
                       r["event_rate_ratio_lo"], r["event_rate_ratio_hi"]), axis=1)

    display_cols = ["Model", "Category", "C_str", "tdAUC_str",
                    "tdAUC_24h", "tdAUC_48h", "tdAUC_72h",
                    "IBS_str", "ratio_str", "logrank_p"]
    log.info("\n" + results_df[display_cols].to_string(index=False))

    results_df.to_csv(TBL_DIR / "cnuh_phase2a_results.csv", index=False)
    log.info(f"\nSaved → cnuh_phase2a_results.csv")

    # ── Context vs Phase 1 best ────────────────────────────────────────────────
    log.info("\n── Phase 1 vs Phase 2 comparison ───────────────────────────────")
    log.info(f"  Phase 1 best (XGBoost-AFT):  C=0.985")
    log.info(f"  LSTM-Cox (sequential input):  C={c_lstm:.4f}")
    log.info(f"  GRU-Cox  (sequential input):  C={c_gru:.4f}")
    log.info(f"  TV-Cox baseline (28 feat):    C=0.893")

    # ── Figures ────────────────────────────────────────────────────────────────
    log.info("\n── Generating figures ───────────────────────────────────────────")
    fig_training_loss(lstm_losses, gru_losses)

    # Combine with Phase 1 reference models for comparison figure
    phase1_ref = pd.DataFrame([
        {"Model": "XGBoost-AFT", "Category": "ML",
         "C_index": 0.985, "mean_tdAUC": 0.990, "IBS": 0.019,
         "event_rate_ratio": 83.0,
         "C_index_lo": 0.977, "C_index_hi": 0.991,
         "mean_tdAUC_lo": 0.981, "mean_tdAUC_hi": 0.998,
         "IBS_lo": 0.012, "IBS_hi": 0.027,
         "event_rate_ratio_lo": 59.8, "event_rate_ratio_hi": 109.4},
        {"Model": "TV-Cox Ridge", "Category": "Cox",
         "C_index": 0.893, "mean_tdAUC": 0.851, "IBS": 0.023,
         "event_rate_ratio": 24.4,
         "C_index_lo": 0.825, "C_index_hi": 0.944,
         "mean_tdAUC_lo": 0.730, "mean_tdAUC_hi": 0.951,
         "IBS_lo": 0.015, "IBS_hi": 0.031,
         "event_rate_ratio_lo": 6.5, "event_rate_ratio_hi": 92.7},
    ])

    combined_df = pd.concat([results_df, phase1_ref], ignore_index=True)
    fig_dl_comparison(combined_df)

    log.info("\n" + "=" * 65)
    log.info("PHASE 2a COMPLETE")
    log.info(f"  LSTM-Cox C={c_lstm:.4f}  GRU-Cox C={c_gru:.4f}")
    log.info(f"  Figures: cnuh_fig26, cnuh_fig27")
    log.info("=" * 65)


if __name__ == "__main__":
    main()
