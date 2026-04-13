"""CNUH ICU — Phase 2b: Dynamic-DeepHit on Raw Hourly Sequences

Implements a Dynamic-DeepHit-inspired model: GRU encoder that produces
patient representations at each time step, followed by a cause-specific
sub-network that outputs discrete-time hazard probabilities.

For a single-event setting (CPR/intubation), this reduces to a GRU encoder
with a discrete-time survival head trained with the DeepHit loss
(log-likelihood + ranking loss).

Architecture:
  GRU(input=28, hidden=64, layers=2) → last hidden state → FC(64→32→K)
  K = number of discrete time intervals (we discretise into K=50 bins)
  Output: hazard mass function P(T=k | x) for k=1..K

Loss = α·L_likelihood + (1-α)·L_ranking (DeepHit combined loss)
  L_likelihood : log P(T=t_i | x_i) for events; log S(t_i | x_i) for censored
  L_ranking    : concordance-promoting pairwise ranking loss

Metrics (consistent with scripts 12 & 13):
  C-index, tdAUC@24/48/72h, IBS, Brier@48h, event_rate_ratio — all 95% CI

Key choices:
  - K = 50 discrete intervals (equal-width over [0, max_obs_time])
  - α = 0.8 (weight on likelihood vs ranking)
  - Full-batch training on MPS (Apple Silicon)
  - OOF 5-fold CV, early stopping on training loss

Outputs:
  data/CNUH_phase2b_oof_scores.parquet
  analysis/tables/cnuh_phase2b_results.csv
  analysis/figures/cnuh_fig28_deephit_training.png
  analysis/figures/cnuh_fig29_phase2_full_comparison.png
"""

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence
from lifelines.statistics import logrank_test
from lifelines import CoxPHFitter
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
log = logging.getLogger("cnuh_deephit")

ROOT    = Path(__file__).parents[1]
DATA    = ROOT / "data"
FIG_DIR = ROOT / "analysis" / "figures"
TBL_DIR = ROOT / "analysis" / "tables"

SEED       = 42
N_SPLITS   = 5
N_BOOT     = 300
DPI        = 300
EVAL_TIMES = np.array([24.0, 48.0, 72.0])
K_BINS     = 50          # discrete time intervals for DeepHit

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


# ── Utilities (shared with scripts 12 & 13) ───────────────────────────────────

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
    lr      = logrank_test(t[top_mask], t[bot_mask],
                           event_observed_A=e[top_mask],
                           event_observed_B=e[bot_mask])
    n_top   = top_mask.sum()
    n_bot   = bot_mask.sum()
    top_rate = e[top_mask].sum() / n_top
    bot_rate = e[bot_mask].sum() / n_bot
    ratio   = ((e[top_mask].sum() + 0.5) / n_top) / ((e[bot_mask].sum() + 0.5) / n_bot)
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
        ci_per_time[f"tdAUC_{int(vt)}h"] = (
            float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
        ) if len(vals) >= 10 else (np.nan, np.nan)
    ci_mean = (float(np.percentile(boot_mean, 2.5)),
               float(np.percentile(boot_mean, 97.5))) \
              if len(boot_mean) >= 10 else (np.nan, np.nan)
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


def compute_metrics(t, e, oof_p, oof_S, eval_times, n_boot=N_BOOT):
    metrics = {}
    c = concordance_index(t, -oof_p, e)
    ci_lo, ci_hi = bootstrap_ci(t, e, oof_p, n_boot=n_boot)
    metrics["C_index"] = c
    metrics["CI_lo"]   = ci_lo
    metrics["CI_hi"]   = ci_hi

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
    metrics["logrank_p"]        = lr_p
    metrics["event_rate_top"]   = top_rate
    metrics["event_rate_bot"]   = bot_rate
    metrics["event_rate_ratio"] = ratio

    er_lo, er_hi = _bootstrap_event_ratio(t, e, oof_p, n_boot=n_boot)
    metrics["event_rate_ratio_lo"] = er_lo
    metrics["event_rate_ratio_hi"] = er_hi

    return metrics


# ── Data prep ─────────────────────────────────────────────────────────────────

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
        lengths[i]          = T_i
        seqs[i, :T_i, :]    = rows[feat_cols].values[:T_i].astype(np.float32)
    return seqs, lengths, list(patients)


def discretise_times(t, e, k_bins):
    """
    Map continuous event/censoring times to discrete bins 0..K-1.
    Returns (t_disc, bin_edges) where bin_edges has length k_bins+1.
    """
    max_t     = t.max()
    bin_edges = np.linspace(0, max_t, k_bins + 1)
    t_disc    = np.digitize(t, bin_edges[1:-1])   # 0 .. k_bins-1
    t_disc    = np.clip(t_disc, 0, k_bins - 1).astype(np.int64)
    return t_disc, bin_edges


def survival_from_pmf(pmf, bin_edges, eval_times):
    """
    Convert K-dim discrete PMF → survival probabilities at eval_times.
    pmf : (N, K) numpy — probability mass for each interval
    Returns (N, len(eval_times)) survival function matrix.
    """
    # Survival at time t = P(T > t) = 1 - CDF(t) = 1 - sum_{k: right_edge(k) <= t} pmf_k
    right_edges = bin_edges[1:]   # shape (K,)
    N, K = pmf.shape
    M    = len(eval_times)
    S    = np.ones((N, M))

    for j, t_eval in enumerate(eval_times):
        # Sum PMF over bins whose right edge ≤ t_eval
        included = right_edges <= t_eval     # (K,) bool
        if included.any():
            cdf = pmf[:, included].sum(axis=1)  # (N,)
            S[:, j] = 1.0 - cdf

    return np.clip(S, 1e-6, 1 - 1e-6)


# ── DeepHit model ─────────────────────────────────────────────────────────────

class DynamicDeepHit(nn.Module):
    """
    GRU encoder + discrete-time survival head (DeepHit for single cause).
    Output: softmax probability mass over K discrete time bins.
    """

    def __init__(self, input_dim=28, hidden_dim=64, n_layers=2,
                 dropout=0.3, k_bins=K_BINS):
        super().__init__()
        self.gru = nn.GRU(
            input_dim, hidden_dim, n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.drop   = nn.Dropout(dropout)
        # Cause-specific sub-network
        self.head   = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(32, k_bins),
        )

    def forward(self, x, lengths):
        """Returns softmax PMF over K bins. Shape: (B, K)."""
        packed    = pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                         enforce_sorted=False)
        _, h      = self.gru(packed)
        out       = self.drop(h[-1])          # (B, hidden)
        logits    = self.head(out)            # (B, K)
        return F.softmax(logits, dim=-1)      # (B, K)


# ── DeepHit loss ──────────────────────────────────────────────────────────────

def deephit_loss(pmf, t_disc, e, alpha=0.8, sigma=0.1):
    """
    DeepHit combined loss:
      L = alpha * L_likelihood + (1 - alpha) * L_ranking

    pmf    : (B, K) — probability mass function
    t_disc : (B,) long — discretised event/censoring bin index
    e      : (B,) float — event indicator
    alpha  : weight on likelihood term
    sigma  : bandwidth for ranking loss
    """
    B, K = pmf.shape
    eps  = 1e-7

    # ── Likelihood ─────────────────────────────────────────────────────────────
    # Cumulative hazard: F(t) = sum_{k <= t} pmf[k]  (CDF)
    # Survival:          S(t) = 1 - F(t)
    # For events:    log pmf[t_disc]
    # For censored:  log S(t_disc) = log(1 - F(t_disc))

    # Gather PMF at event/censoring time
    pmf_at_t  = pmf[torch.arange(B), t_disc].clamp(eps, 1.0)    # (B,)

    # CDF up to t_disc
    # Build mask: mask[i, k] = 1 if k <= t_disc[i]
    idx_mat    = torch.arange(K, device=pmf.device).unsqueeze(0)   # (1, K)
    t_mat      = t_disc.unsqueeze(1)                               # (B, 1)
    cdf_mask   = (idx_mat <= t_mat).float()                        # (B, K)
    cdf_at_t   = (pmf * cdf_mask).sum(dim=1).clamp(eps, 1 - eps)   # (B,)
    surv_at_t  = (1.0 - cdf_at_t).clamp(eps, 1.0)                  # (B,)

    # Log-likelihood
    ll_event   = (e * torch.log(pmf_at_t))
    ll_censor  = ((1 - e) * torch.log(surv_at_t))
    L_ll       = -(ll_event + ll_censor).mean()

    # ── Ranking loss (concordance) ─────────────────────────────────────────────
    # For concordant pairs (i event, t_i < t_j): penalise if F(t_i|x_i) < F(t_i|x_j)
    # Use only event subjects as anchors (i)
    event_idx  = (e > 0.5).nonzero(as_tuple=True)[0]
    if len(event_idx) < 2:
        return L_ll   # not enough events for ranking loss

    # Gather F(t_i | x_i) and F(t_i | x_j) for all pairs
    # F[i, t_disc[i]] vs F[j, t_disc[i]]
    t_ev       = t_disc[event_idx]                          # (n_ev,)
    cdf_ev_i   = cdf_at_t[event_idx]                       # (n_ev,)  F(t_i|x_i)

    # For F(t_i | x_j): gather PMF of ALL patients at event times
    # pmf : (B, K), we want pmf[:, t_ev[a]] for each event a
    # Result shape: (B, n_ev)
    pmf_at_ev  = pmf[:, t_ev]                              # (B, n_ev)
    # Build cumulative sum up to t_ev for all patients
    # cdf_ij[j, a] = F(t_ev[a] | x_j)
    cdf_ij     = torch.stack(
        [((pmf * (idx_mat <= t_ev[a].item()).float()).sum(dim=1))
         for a in range(len(event_idx))], dim=1
    )                                                       # (B, n_ev)

    # Concordance ranking: for each event i, compare to all j with t_j > t_i
    t_all      = t_disc.float()
    t_ev_f     = t_ev.float()

    # Difference: F(t_i|x_i) - F(t_i|x_j) should be > 0 for concordant pairs
    # Pairs where t_j > t_i (j is at risk at t_i)
    # penalty = eta( -delta_ij / sigma ) where delta_ij = F(t_i|x_i) - F(t_i|x_j)
    # eta(z) = exp(z)  (smooth approximation)

    n_ev   = len(event_idx)
    L_rank = torch.tensor(0.0, device=pmf.device)
    n_pairs = 0

    for a in range(n_ev):
        i      = event_idx[a]
        ti     = t_disc[i].float()
        # Valid comparison: t_j > t_i (or censored at t_j >= t_i means t_j > t_i by convention)
        valid  = (t_all > ti)   # shape (B,)
        if valid.sum() == 0:
            continue
        delta  = cdf_ev_i[a] - cdf_ij[valid, a]   # positive = concordant
        L_rank = L_rank + torch.mean(torch.exp(-delta / sigma))
        n_pairs += 1

    if n_pairs > 0:
        L_rank = L_rank / n_pairs

    return alpha * L_ll + (1 - alpha) * L_rank


# ── Training ──────────────────────────────────────────────────────────────────

def train_deephit(
    seqs_tr, lengths_tr, t_disc_tr, e_tr,
    seqs_te, lengths_te,
    k_bins=K_BINS, hidden_dim=64, n_layers=2, dropout=0.3,
    lr=5e-4, weight_decay=1e-4, n_epochs=150, patience=20,
    alpha=0.8, sigma=0.1, device=DEVICE, seed=SEED,
):
    torch.manual_seed(seed)
    model = DynamicDeepHit(input_dim=seqs_tr.shape[2], hidden_dim=hidden_dim,
                           n_layers=n_layers, dropout=dropout,
                           k_bins=k_bins).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr*0.01)

    X_tr  = torch.from_numpy(seqs_tr).to(device)
    L_tr  = torch.from_numpy(lengths_tr)
    td_tr = torch.from_numpy(t_disc_tr).to(device)
    e_tr_ = torch.from_numpy(e_tr.astype(np.float32)).to(device)

    best_loss  = np.inf
    best_state = None
    no_improve = 0
    train_losses = []

    model.train()
    for epoch in range(n_epochs):
        opt.zero_grad()
        pmf  = model(X_tr, L_tr)
        loss = deephit_loss(pmf, td_tr, e_tr_, alpha=alpha, sigma=sigma)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()
        sched.step()

        loss_val = loss.item()
        train_losses.append(loss_val)

        if loss_val < best_loss - 1e-5:
            best_loss  = loss_val
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Predict test fold: get PMF → risk score (expected event time, negated)
    model.eval()
    with torch.no_grad():
        X_te  = torch.from_numpy(seqs_te).to(device)
        L_te  = torch.from_numpy(lengths_te)
        pmf_te = model(X_te, L_te).cpu().numpy()   # (n_te, K)

    # Risk score = negative expected survival time (E[T] = sum_k k * pmf_k)
    bin_centres   = np.arange(k_bins, dtype=np.float32) + 0.5
    expected_time = (pmf_te * bin_centres).sum(axis=1)   # (n_te,)
    risk_te       = -expected_time   # higher = shorter expected time = higher risk

    return risk_te, pmf_te, train_losses, best_loss


def oof_deephit(seqs, lengths, t, e, bin_edges, k_bins=K_BINS,
                hidden_dim=64, n_layers=2, dropout=0.3,
                lr=5e-4, weight_decay=1e-4, n_epochs=150, patience=20,
                alpha=0.8, sigma=0.1):
    """5-fold OOF DeepHit. Returns aligned risk scores and PMF matrix."""
    skf        = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    n          = len(t)
    oof_p      = np.zeros(n)
    oof_pmf    = np.zeros((n, k_bins))
    all_losses = []

    # Discretise times for ALL data (consistent bin_edges)
    t_disc, _ = discretise_times(t, e, k_bins)

    for fold, (tr_idx, te_idx) in enumerate(skf.split(seqs, e)):
        log.info(f"  Fold {fold+1}/{N_SPLITS}: train={len(tr_idx)}, "
                 f"test={len(te_idx)}, events_train={e[tr_idx].sum()}")

        # Per-fold normalisation
        sc     = StandardScaler()
        n_tr, n_te = len(tr_idx), len(te_idx)
        max_T, D   = seqs.shape[1], seqs.shape[2]

        flat_tr = seqs[tr_idx].reshape(-1, D)
        sc.fit(flat_tr)
        seqs_tr_n = sc.transform(flat_tr).reshape(n_tr, max_T, D).astype(np.float32)
        seqs_te_n = sc.transform(seqs[te_idx].reshape(-1, D)).reshape(n_te, max_T, D).astype(np.float32)

        risk_te, pmf_te, fold_losses, best_loss = train_deephit(
            seqs_tr_n, lengths[tr_idx],
            t_disc[tr_idx], e[tr_idx],
            seqs_te_n, lengths[te_idx],
            k_bins=k_bins, hidden_dim=hidden_dim, n_layers=n_layers,
            dropout=dropout, lr=lr, weight_decay=weight_decay,
            n_epochs=n_epochs, patience=patience,
            alpha=alpha, sigma=sigma,
        )

        oof_p[te_idx]   = risk_te
        oof_pmf[te_idx] = pmf_te
        all_losses.append(fold_losses)

        c_fold = concordance_index(t[te_idx], -risk_te, e[te_idx])
        log.info(f"    Best loss={best_loss:.4f}, fold C={c_fold:.4f}, "
                 f"epochs run={len(fold_losses)}")

    # Convert PMF to survival functions at EVAL_TIMES
    oof_S = survival_from_pmf(oof_pmf, bin_edges, EVAL_TIMES)

    return oof_p, oof_S, all_losses


# ── Figures ───────────────────────────────────────────────────────────────────

def fig_deephit_training(all_losses):
    """Training loss curves for DeepHit."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(all_losses)))
    for fold_i, (losses, color) in enumerate(zip(all_losses, colors)):
        ax.plot(losses, color=color, linewidth=1.5,
                label=f"Fold {fold_i+1} (min={min(losses):.3f})")
    ax.set_xlabel("Epoch", fontsize=10)
    ax.set_ylabel("DeepHit loss (α·NLL + (1-α)·rank)", fontsize=10)
    ax.set_title("Dynamic-DeepHit — Training Convergence (GRU encoder)\n"
                 "5-fold OOF, MPS accelerated", fontsize=10, pad=8)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    savefig(fig, "cnuh_fig28_deephit_training")


def fig_phase2_full_comparison(all_results):
    """
    Multi-panel comparison of ALL Phase 2 models (LSTM, GRU, DeepHit)
    + Phase 1 best references.
    """
    metrics = ["C_index", "mean_tdAUC", "IBS", "event_rate_ratio"]
    titles  = ["C-index (↑)", "Mean tdAUC (↑)", "IBS (↓ better)", "Event Rate Ratio (↑)"]
    cat_colors = {
        "DL":       "#E84393",
        "ML":       "#D65F5F",
        "Cox":      "#4878CF",
    }

    fig, axes = plt.subplots(1, 4, figsize=(18, 5.5))

    for ax, metric, title in zip(axes, metrics, titles):
        sub = pd.DataFrame(all_results).dropna(subset=[metric])
        sub = sub.sort_values(metric, ascending=(metric == "IBS"))
        y_pos = np.arange(len(sub))

        lo_col = f"{metric}_lo"
        hi_col = f"{metric}_hi"
        has_ci = lo_col in sub.columns and hi_col in sub.columns

        for i, (_, row) in enumerate(sub.iterrows()):
            color = cat_colors.get(row.get("Category", "DL"), "#888")
            ax.barh(y_pos[i], row[metric], color=color, height=0.65, alpha=0.85)
            if has_ci and not (pd.isna(row.get(lo_col)) or pd.isna(row.get(hi_col))):
                ax.errorbar(row[metric], y_pos[i],
                            xerr=[[row[metric] - row[lo_col]],
                                  [row[hi_col] - row[metric]]],
                            fmt="none", color="black", capsize=3, linewidth=1.2)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["Model"].values, fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="x", alpha=0.3)

    from matplotlib.patches import Patch
    legend_items = [Patch(facecolor=v, label=k) for k, v in cat_colors.items()]
    axes[0].legend(handles=legend_items, fontsize=8, loc="lower right")

    fig.suptitle("CNUH ICU — Phase 2 Full Comparison (DL vs ML vs Cox)\n"
                 "OOF 5-fold CV; N=871, 41 events", fontsize=11, y=1.02)
    fig.tight_layout()
    savefig(fig, "cnuh_fig29_phase2_full_comparison")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 65)
    log.info("CNUH — Phase 2b: Dynamic-DeepHit (GRU + discrete hazard)")
    log.info(f"Device: {DEVICE}")
    log.info("=" * 65)

    # ── Load data ──────────────────────────────────────────────────────────────
    df_clean = pd.read_parquet(DATA / "CNUH_clean.parquet")
    static   = pd.read_parquet(DATA / "CNUH_survival_static.parquet")

    t = static["os_time"].values.astype(np.float64)
    e = static["os_event"].values.astype(np.int32)
    log.info(f"Patients: {len(t)}, Events: {e.sum()} ({e.mean()*100:.1f}%)")

    # ── Build sequences ────────────────────────────────────────────────────────
    log.info("\nBuilding padded sequences ...")
    os_map   = static.set_index("Patient")["os_time"].to_dict()
    df_seq   = df_clean[df_clean["TS"] <= df_clean["Patient"].map(os_map)]
    seqs, lengths, patient_order = build_sequences(df_seq, static, FEAT_COLS, max_seq=100)

    # ── Discretise times ───────────────────────────────────────────────────────
    t_disc, bin_edges = discretise_times(t, e, K_BINS)
    log.info(f"Discrete bins: K={K_BINS}, "
             f"bin width ≈ {bin_edges[1]-bin_edges[0]:.2f}h")

    # ── Train Dynamic-DeepHit ──────────────────────────────────────────────────
    log.info("\n" + "─" * 50)
    log.info(f"Training Dynamic-DeepHit (GRU, K={K_BINS} bins, α=0.8) ...")
    log.info("─" * 50)

    torch.manual_seed(SEED)
    dh_oof_p, dh_oof_S, dh_losses = oof_deephit(
        seqs, lengths, t, e, bin_edges,
        k_bins=K_BINS, hidden_dim=64, n_layers=2, dropout=0.3,
        lr=5e-4, weight_decay=1e-4, n_epochs=200, patience=25,
        alpha=0.8, sigma=0.1,
    )
    c_dh = concordance_index(t, -dh_oof_p, e)
    log.info(f"\nDeepHit OOF C-index: {c_dh:.4f}")

    # ── Compute full metrics ───────────────────────────────────────────────────
    log.info("\nComputing full metrics (bootstrap CIs) ...")
    dh_metrics = compute_metrics(t, e, dh_oof_p, dh_oof_S, EVAL_TIMES)

    # ── Save OOF scores ────────────────────────────────────────────────────────
    oof_df = pd.DataFrame({
        "Patient":          patient_order,
        "os_time":          t,
        "os_event":         e,
        "risk_deephit":     dh_oof_p,
    })
    oof_df.to_parquet(DATA / "CNUH_phase2b_oof_scores.parquet", index=False)
    log.info("Saved OOF → CNUH_phase2b_oof_scores.parquet")

    # ── Results table ──────────────────────────────────────────────────────────
    log.info("\n" + "=" * 65)
    log.info("RESULTS SUMMARY — Phase 2b (DeepHit)")
    log.info("=" * 65)

    # Load Phase 2a results for comparison
    phase2a = pd.read_parquet(DATA / "CNUH_phase2a_oof_scores.parquet")
    lstm_p   = phase2a["risk_lstm_cox"].values
    gru_p    = phase2a["risk_gru_cox"].values

    phase2a_csv = pd.read_csv(TBL_DIR / "cnuh_phase2a_results.csv")

    rows = [{"Model": "Dynamic-DeepHit (K=50)", "Category": "DL", **dh_metrics}]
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

    display_cols = ["Model", "C_str", "tdAUC_str",
                    "tdAUC_24h", "tdAUC_48h", "tdAUC_72h",
                    "IBS_str", "ratio_str", "logrank_p"]
    log.info("\n" + results_df[display_cols].to_string(index=False))

    results_df.to_csv(TBL_DIR / "cnuh_phase2b_results.csv", index=False)
    log.info("Saved → cnuh_phase2b_results.csv")

    # ── Phase 2 complete summary ───────────────────────────────────────────────
    log.info("\n" + "=" * 65)
    log.info("PHASE 2 COMPLETE — All DL Results")
    log.info("=" * 65)
    log.info(f"  LSTM-Cox C = {concordance_index(t, -lstm_p, e):.4f}")
    log.info(f"  GRU-Cox  C = {concordance_index(t, -gru_p, e):.4f}")
    log.info(f"  DeepHit  C = {c_dh:.4f}")
    log.info(f"  Reference — XGBoost-AFT C = 0.9850  (Phase 1 best)")
    log.info(f"  Reference — TV-Cox Ridge C = 0.8930  (Phase 1 Cox best)")

    # ── Figures ────────────────────────────────────────────────────────────────
    log.info("\n── Generating figures ───────────────────────────────────────────")
    fig_deephit_training(dh_losses)

    # Combined Phase 2 comparison
    all_results = [
        {"Model": "LSTM-Cox",     "Category": "DL",
         "C_index": concordance_index(t, -lstm_p, e),
         "C_index_lo": float(phase2a_csv.loc[0, "CI_lo"]),
         "C_index_hi": float(phase2a_csv.loc[0, "CI_hi"]),
         "mean_tdAUC": float(phase2a_csv.loc[0, "mean_tdAUC"]),
         "mean_tdAUC_lo": float(phase2a_csv.loc[0, "mean_tdAUC_lo"]),
         "mean_tdAUC_hi": float(phase2a_csv.loc[0, "mean_tdAUC_hi"]),
         "IBS": float(phase2a_csv.loc[0, "IBS"]),
         "IBS_lo": float(phase2a_csv.loc[0, "IBS_lo"]),
         "IBS_hi": float(phase2a_csv.loc[0, "IBS_hi"]),
         "event_rate_ratio": float(phase2a_csv.loc[0, "event_rate_ratio"]),
         "event_rate_ratio_lo": float(phase2a_csv.loc[0, "event_rate_ratio_lo"]),
         "event_rate_ratio_hi": float(phase2a_csv.loc[0, "event_rate_ratio_hi"])},
        {"Model": "GRU-Cox",      "Category": "DL",
         "C_index": concordance_index(t, -gru_p, e),
         "C_index_lo": float(phase2a_csv.loc[1, "CI_lo"]),
         "C_index_hi": float(phase2a_csv.loc[1, "CI_hi"]),
         "mean_tdAUC": float(phase2a_csv.loc[1, "mean_tdAUC"]),
         "mean_tdAUC_lo": float(phase2a_csv.loc[1, "mean_tdAUC_lo"]),
         "mean_tdAUC_hi": float(phase2a_csv.loc[1, "mean_tdAUC_hi"]),
         "IBS": float(phase2a_csv.loc[1, "IBS"]),
         "IBS_lo": float(phase2a_csv.loc[1, "IBS_lo"]),
         "IBS_hi": float(phase2a_csv.loc[1, "IBS_hi"]),
         "event_rate_ratio": float(phase2a_csv.loc[1, "event_rate_ratio"]),
         "event_rate_ratio_lo": float(phase2a_csv.loc[1, "event_rate_ratio_lo"]),
         "event_rate_ratio_hi": float(phase2a_csv.loc[1, "event_rate_ratio_hi"])},
        {"Model": "Dynamic-DeepHit", "Category": "DL",
         **{k: dh_metrics[k] for k in ["C_index","CI_lo","CI_hi","mean_tdAUC",
                                         "mean_tdAUC_lo","mean_tdAUC_hi",
                                         "IBS","IBS_lo","IBS_hi",
                                         "event_rate_ratio",
                                         "event_rate_ratio_lo","event_rate_ratio_hi"]}},
        {"Model": "XGBoost-AFT",  "Category": "ML",
         "C_index": 0.985, "C_index_lo": 0.977, "C_index_hi": 0.991,
         "mean_tdAUC": 0.990, "mean_tdAUC_lo": 0.981, "mean_tdAUC_hi": 0.998,
         "IBS": 0.019, "IBS_lo": 0.012, "IBS_hi": 0.027,
         "event_rate_ratio": 83.0, "event_rate_ratio_lo": 59.8, "event_rate_ratio_hi": 109.4},
        {"Model": "TV-Cox Ridge", "Category": "Cox",
         "C_index": 0.893, "C_index_lo": 0.825, "C_index_hi": 0.944,
         "mean_tdAUC": 0.851, "mean_tdAUC_lo": 0.730, "mean_tdAUC_hi": 0.951,
         "IBS": 0.023, "IBS_lo": 0.015, "IBS_hi": 0.031,
         "event_rate_ratio": 24.4, "event_rate_ratio_lo": 6.5, "event_rate_ratio_hi": 92.7},
    ]
    fig_phase2_full_comparison(all_results)

    log.info(f"  Figures: cnuh_fig28, cnuh_fig29")
    log.info("=" * 65)


if __name__ == "__main__":
    main()
