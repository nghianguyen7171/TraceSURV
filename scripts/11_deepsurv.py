"""CNUH ICU — DeepSurv (MLP + Cox PL) on Static and Combined Features

Implements DeepSurv (Katzman et al. 2018) — a multi-layer perceptron trained
with Cox partial-likelihood loss — as a DL baseline for the benchmark.

Two variants:
  1. DeepSurv (28 feat)  — 28 admission features only (static)
  2. DeepSurv (148 feat) — 28 admission + 120 trajectory features (combined)

Architecture (per variant):
  Linear(D→256) → BN → ReLU → Dropout(0.3)
  Linear(256→128) → BN → ReLU → Dropout(0.3)
  Linear(128→64)  → BN → ReLU → Dropout(0.2)
  Linear(64→1)    → risk score η ∈ ℝ^B

Training:
  - Full-batch (N≈697 train patients per fold)
  - Adam lr=1e-3, weight_decay=1e-4
  - CosineAnnealingLR (T_max=n_epochs, eta_min=lr*0.01)
  - Early stopping on train loss, patience=40
  - Per-fold z-score normalisation (fit on train, transform test)
  - 5-fold stratified CV (StratifiedKFold, seed=42)

OOF survival functions:
  After each fold's DeepSurv training, the OOF risk scores are passed through
  a CoxPH fitter (lifelines) to produce survival functions for IBS/Brier.

Reference:
  Katzman JL et al. (2018). DeepSurv: personalised treatment recommender
  system using a Cox proportional hazards deep neural network.
  BMC Medical Research Methodology, 18(1), 24.

Outputs:
  Appends rows to analysis/tables/cnuh_comprehensive_results.csv
  analysis/figures/cnuh_fig40_deepsurv_loss.png
"""

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sksurv.metrics import (brier_score, cumulative_dynamic_auc,
                             integrated_brier_score)
from sksurv.util import Surv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("deepsurv")

# ── Paths & constants ─────────────────────────────────────────────────────────
ROOT     = Path(__file__).parents[1]
DATA     = ROOT / "data"
FIG_DIR  = ROOT / "analysis" / "figures"
TBL_DIR  = ROOT / "analysis" / "tables"

SEED       = 42
N_SPLITS   = 5
N_BOOT     = 300
DPI        = 300
EVAL_TIMES = np.array([24.0, 48.0, 72.0])

# Device
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

# 28 admission feature columns
STATIC_FEATS = [
    "Age", "Gender", "SBP", "BT", "RR", "HR", "SaO2", "SaO2_measured",
    "Total bilirubin", "AST", "ALT", "Total calcium", "Lactate",
    "Alkaline phosphatase", "platelet", "Creatinin", "CRP", "Albumin", "Hgb",
    "BUN", "Total protein", "Potassium", "Chloride", "Sodium",
    "Potassium_missing", "Chloride_missing", "Sodium_missing", "Glucose_missing",
]


# ── Model ─────────────────────────────────────────────────────────────────────
class DeepSurv(nn.Module):
    """MLP with Cox partial-likelihood risk head (Katzman et al. 2018)."""

    def __init__(self, input_dim: int, hidden: list = None, dropout: float = 0.3):
        super().__init__()
        if hidden is None:
            hidden = [256, 128, 64]
        layers = []
        in_d = input_dim
        for i, h in enumerate(hidden):
            layers += [
                nn.Linear(in_d, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout if i < len(hidden) - 1 else 0.2),
            ]
            in_d = h
        layers.append(nn.Linear(in_d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)   # (B,)


# ── Cox PL loss (Breslow) ─────────────────────────────────────────────────────
def cox_ph_loss(risk: torch.Tensor, t: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    order     = torch.argsort(t, descending=True)
    risk_ord  = risk[order]
    e_ord     = e[order]
    log_cs    = torch.logcumsumexp(risk_ord, dim=0)
    nll       = -torch.sum(e_ord * (risk_ord - log_cs))
    return nll / e_ord.sum().clamp(min=1.0)


# ── Training ──────────────────────────────────────────────────────────────────
def train_deepsurv(
    X_tr, t_tr, e_tr, X_te,
    input_dim, hidden=None, dropout=0.3,
    lr=1e-3, weight_decay=1e-4, n_epochs=300, patience=40,
    device=DEVICE, seed=SEED,
):
    """Train one fold, return (test_risk, train_losses)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = DeepSurv(input_dim, hidden=hidden, dropout=dropout).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs, eta_min=lr * 0.01)

    X_t  = torch.from_numpy(X_tr).float().to(device)
    t_t  = torch.from_numpy(t_tr.astype(np.float32)).to(device)
    e_t  = torch.from_numpy(e_tr.astype(np.float32)).to(device)

    best_loss, best_state, no_improve = np.inf, None, 0
    losses = []

    model.train()
    for epoch in range(n_epochs):
        opt.zero_grad()
        risk = model(X_t)
        loss = cox_ph_loss(risk, t_t, e_t)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        lv = loss.item()
        losses.append(lv)
        if lv < best_loss - 1e-5:
            best_loss  = lv
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        X_te_t = torch.from_numpy(X_te).float().to(device)
        risk_te = model(X_te_t).cpu().numpy()

    return risk_te, losses


# ── Bootstrap helpers (copied from 13_dl_lstm_cox.py pattern) ────────────────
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


def _bootstrap_tdauc(t, e, preds, eval_times, n_boot=N_BOOT, seed=SEED):
    rng   = np.random.default_rng(seed)
    n     = len(t)
    min_e = t[e == 1].min()
    max_e = t[e == 1].max()
    vtimes = eval_times[(eval_times > min_e) & (eval_times < max_e)]
    if len(vtimes) == 0:
        return {f"tdAUC_{int(v)}h": (np.nan, np.nan) for v in eval_times}, (np.nan, np.nan)
    boot_vals, boot_mean = {int(v): [] for v in vtimes}, []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if e[idx].sum() < 2:
            continue
        try:
            y_b = Surv.from_arrays(event=e[idx].astype(bool), time=t[idx])
            av, mv = cumulative_dynamic_auc(y_b, y_b, preds[idx], vtimes)
            for vt, a in zip(vtimes, av):
                boot_vals[int(vt)].append(a)
            boot_mean.append(mv)
        except Exception:
            pass
    ci_per = {}
    for vt in eval_times:
        vals = boot_vals.get(int(vt), [])
        ci_per[f"tdAUC_{int(vt)}h"] = (
            (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))
            if len(vals) >= 10 else (np.nan, np.nan)
        )
    ci_mean = (float(np.percentile(boot_mean, 2.5)),
               float(np.percentile(boot_mean, 97.5))) if len(boot_mean) >= 10 else (np.nan, np.nan)
    return ci_per, ci_mean


def _bootstrap_ibs(t, e, oof_S, eval_times, n_boot=N_BOOT, seed=SEED):
    rng   = np.random.default_rng(seed)
    n     = len(t)
    min_e = t[e == 1].min()
    max_e = t[e == 1].max()
    bt    = eval_times[(eval_times > min_e) & (eval_times < max_e)]
    if len(bt) == 0 or oof_S is None:
        return (np.nan, np.nan), {f"BS_{int(v)}h": (np.nan, np.nan) for v in eval_times}
    bt_idx   = [int(np.where(eval_times == b)[0][0]) for b in bt]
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
    ibs_ci = (float(np.percentile(boot_ibs, 2.5)),
              float(np.percentile(boot_ibs, 97.5))) if len(boot_ibs) >= 10 else (np.nan, np.nan)
    bs_ci = {}
    for vt in eval_times:
        vals = boot_bs.get(int(vt), [])
        bs_ci[f"BS_{int(vt)}h"] = (
            (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))
            if len(vals) >= 10 else (np.nan, np.nan)
        )
    return ibs_ci, bs_ci


def _bootstrap_event_ratio(t, e, preds, n_boot=N_BOOT, seed=SEED):
    rng  = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(t), len(t))
        if e[idx].sum() < 2:
            continue
        try:
            p_b = preds[idx]
            q33, q67 = np.percentile(p_b, [33.33, 66.67])
            top = p_b >= q67
            bot = p_b <= q33
            if top.sum() < 2 or bot.sum() < 2:
                continue
            ratio = ((e[idx][top].sum() + 0.5) / top.sum()) / \
                    ((e[idx][bot].sum() + 0.5) / bot.sum())
            boot.append(ratio)
        except Exception:
            pass
    return (float(np.percentile(boot, 2.5)),
            float(np.percentile(boot, 97.5))) if len(boot) >= 10 else (np.nan, np.nan)


# ── OOF DeepSurv ─────────────────────────────────────────────────────────────
def oof_deepsurv(X, t, e, eval_times, name="DeepSurv",
                 hidden=None, dropout=0.3,
                 lr=1e-3, weight_decay=1e-4, n_epochs=300, patience=40):
    """5-fold OOF DeepSurv. Returns (oof_p, oof_S, all_losses)."""
    skf    = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    n      = len(t)
    oof_p  = np.zeros(n)
    oof_S  = np.zeros((n, len(eval_times)))
    all_losses = []

    for fold, (tr_idx, te_idx) in enumerate(skf.split(X, e)):
        log.info(f"  {name} fold {fold+1}/{N_SPLITS}: "
                 f"train={len(tr_idx)}, test={len(te_idx)}, "
                 f"events_train={e[tr_idx].sum()}")

        # Per-fold standardisation
        sc = StandardScaler()
        X_tr = sc.fit_transform(X[tr_idx]).astype(np.float32)
        X_te = sc.transform(X[te_idx]).astype(np.float32)

        risk_te, losses = train_deepsurv(
            X_tr, t[tr_idx], e[tr_idx], X_te,
            input_dim=X_tr.shape[1],
            hidden=hidden, dropout=dropout,
            lr=lr, weight_decay=weight_decay,
            n_epochs=n_epochs, patience=patience,
        )
        oof_p[te_idx] = risk_te
        all_losses.append(losses)
        log.info(f"    → stopped at epoch {len(losses)}, "
                 f"best loss={min(losses):.4f}, "
                 f"min|max risk={risk_te.min():.2f}|{risk_te.max():.2f}")

        # OOF survival functions: fit Cox on train OOF scores, predict on test
        oof_p_tr_fold = oof_p.copy()   # partial OOF for train
        df_tr_cox = pd.DataFrame({
            "risk": risk_te,            # placeholder; re-train on full train fold
            "time":  t[te_idx],
            "event": e[te_idx].astype(bool),
        })
        # Use all training risk scores to fit baseline hazard
        risk_tr_te, _ = train_deepsurv(
            X_tr, t[tr_idx], e[tr_idx], X_tr,
            input_dim=X_tr.shape[1], hidden=hidden, dropout=dropout,
            lr=lr, weight_decay=weight_decay, n_epochs=n_epochs, patience=patience,
        )
        df_cox_tr = pd.DataFrame({
            "risk":  risk_tr_te,
            "time":  t[tr_idx],
            "event": e[tr_idx].astype(bool),
        })
        df_cox_te = pd.DataFrame({
            "risk":  risk_te,
            "time":  t[te_idx],
            "event": e[te_idx].astype(bool),
        })
        try:
            cph = CoxPHFitter(penalizer=0.1)
            cph.fit(df_cox_tr, duration_col="time", event_col="event")
            sf = cph.predict_survival_function(df_cox_te, times=eval_times)
            oof_S[te_idx] = sf.values.T
        except Exception as ex:
            log.warning(f"    Cox fit failed fold {fold+1}: {ex}")
            oof_S[te_idx] = 0.5

    return oof_p, oof_S, all_losses


# ── Full metric computation ───────────────────────────────────────────────────
def compute_metrics(model_name, category, oof_p, oof_S, t, e, eval_times):
    log.info(f"\n── Metrics: {model_name} ───────────────────────────────────")
    m = {"Model": model_name, "Category": category}

    # C-index
    c = concordance_index(t, -oof_p, e)
    ci_lo, ci_hi = bootstrap_ci(t, e, oof_p)
    m["C_index"], m["CI_lo"], m["CI_hi"] = c, ci_lo, ci_hi
    log.info(f"  C-index = {c:.3f} [{ci_lo:.3f}–{ci_hi:.3f}]")

    # tdAUC
    y_all  = Surv.from_arrays(event=e.astype(bool), time=t)
    vtimes = eval_times[(eval_times > t[e==1].min()) & (eval_times < t[e==1].max())]
    if len(vtimes) >= 1:
        try:
            av, mv = cumulative_dynamic_auc(y_all, y_all, oof_p, vtimes)
            for i, vt in enumerate(vtimes):
                m[f"tdAUC_{int(vt)}h"] = float(av[i])
            m["mean_tdAUC"] = float(mv)
            log.info(f"  mean tdAUC = {mv:.3f}")
        except Exception as ex:
            log.warning(f"  tdAUC error: {ex}")
            for vt in eval_times:
                m[f"tdAUC_{int(vt)}h"] = np.nan
            m["mean_tdAUC"] = np.nan
    else:
        for vt in eval_times:
            m[f"tdAUC_{int(vt)}h"] = np.nan
        m["mean_tdAUC"] = np.nan
    for vt in eval_times:
        if f"tdAUC_{int(vt)}h" not in m:
            m[f"tdAUC_{int(vt)}h"] = np.nan

    ci_per, ci_mean = _bootstrap_tdauc(t, e, oof_p, eval_times)
    for key, (lo, hi) in ci_per.items():
        m[f"{key}_lo"], m[f"{key}_hi"] = lo, hi
    m["mean_tdAUC_lo"], m["mean_tdAUC_hi"] = ci_mean

    # IBS / Brier
    valid = ~np.any(np.isnan(oof_S), axis=1)
    tv, ev, Sv = t[valid], e[valid], oof_S[valid]
    yv  = Surv.from_arrays(event=ev.astype(bool), time=tv)
    bt  = eval_times[(eval_times > tv[ev==1].min()) & (eval_times < tv[ev==1].max())]
    if len(bt) >= 1:
        bt_idx = [int(np.where(eval_times == b)[0][0]) for b in bt]
        Sbt    = np.clip(Sv[:, bt_idx], 1e-6, 1 - 1e-6)
        try:
            ts_b, bs = brier_score(yv, yv, Sbt, bt)
            for t_, b_ in zip(ts_b, bs):
                m[f"BS_{int(t_)}h"] = float(b_)
            m["IBS"] = float(integrated_brier_score(yv, yv, Sbt, bt)) if len(bt) > 1 else float(bs[0])
            log.info(f"  IBS = {m['IBS']:.4f}")
        except Exception as ex:
            log.warning(f"  Brier error: {ex}")
            for vt in eval_times:
                m[f"BS_{int(vt)}h"] = np.nan
            m["IBS"] = np.nan
    else:
        for vt in eval_times:
            m[f"BS_{int(vt)}h"] = np.nan
        m["IBS"] = np.nan
    for vt in eval_times:
        if f"BS_{int(vt)}h" not in m:
            m[f"BS_{int(vt)}h"] = np.nan

    ibs_ci, bs_cis = _bootstrap_ibs(t, e, oof_S, eval_times)
    m["IBS_lo"], m["IBS_hi"] = ibs_ci
    for vt in eval_times:
        lo, hi = bs_cis.get(f"BS_{int(vt)}h", (np.nan, np.nan))
        m[f"BS_{int(vt)}h_lo"], m[f"BS_{int(vt)}h_hi"] = lo, hi

    # Event-rate ratio
    q33, q67  = np.percentile(oof_p, [33.33, 66.67])
    top, bot  = oof_p >= q67, oof_p <= q33
    if top.sum() >= 2 and bot.sum() >= 2:
        lr = logrank_test(t[top], t[bot], event_observed_A=e[top], event_observed_B=e[bot])
        nt, nb = top.sum(), bot.sum()
        ratio  = ((e[top].sum() + 0.5) / nt) / ((e[bot].sum() + 0.5) / nb)
        m["logrank_p"]        = float(lr.p_value)
        m["event_rate_top"]   = float(e[top].sum() / nt)
        m["event_rate_bot"]   = float(e[bot].sum() / nb)
        m["event_rate_ratio"] = float(ratio)
        log.info(f"  Event-rate ratio = {ratio:.1f}  (p={lr.p_value:.2e})")
    else:
        m["logrank_p"] = m["event_rate_top"] = m["event_rate_bot"] = m["event_rate_ratio"] = np.nan

    er_lo, er_hi = _bootstrap_event_ratio(t, e, oof_p)
    m["event_rate_ratio_lo"], m["event_rate_ratio_hi"] = er_lo, er_hi

    # String columns
    def _ci_str(v, lo, hi, fmt=".3f"):
        if np.isnan(v):
            return "n/a"
        return f"{v:{fmt}} [{lo:{fmt}}–{hi:{fmt}}]"

    m["C_str"]     = _ci_str(c, ci_lo, ci_hi)
    m["tdAUC_str"] = _ci_str(m.get("mean_tdAUC", np.nan),
                              m.get("mean_tdAUC_lo", np.nan),
                              m.get("mean_tdAUC_hi", np.nan))
    m["IBS_str"]   = _ci_str(m.get("IBS", np.nan),
                              m.get("IBS_lo", np.nan),
                              m.get("IBS_hi", np.nan))
    m["BS48_str"]  = _ci_str(m.get("BS_48h", np.nan),
                              m.get("BS_48h_lo", np.nan),
                              m.get("BS_48h_hi", np.nan))
    m["ratio_str"] = _ci_str(m.get("event_rate_ratio", np.nan),
                              m.get("event_rate_ratio_lo", np.nan),
                              m.get("event_rate_ratio_hi", np.nan))
    return m


# ── Loss curve figure ─────────────────────────────────────────────────────────
def plot_loss_curves(losses_28, losses_148, name="cnuh_fig40_deepsurv_loss"):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, losses, title in zip(axes,
                                  [losses_28, losses_148],
                                  ["DeepSurv (28 feat)", "DeepSurv (148 feat)"]):
        for i, curve in enumerate(losses):
            ax.plot(curve, alpha=0.7, linewidth=1.2, label=f"Fold {i+1}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cox PL loss")
        ax.set_title(title)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    p = FIG_DIR / f"{name}.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info(f"Saved → {p.name}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    log.info(f"Device: {DEVICE}")

    # ── Load data ─────────────────────────────────────────────────────────────
    static_df = pd.read_parquet(DATA / "CNUH_survival_static.parquet")
    traj_df   = pd.read_parquet(DATA / "CNUH_trajectory_features.parquet")

    t = static_df["os_time"].values.astype(float)
    e = static_df["os_event"].values.astype(int)
    log.info(f"N={len(t)}, events={e.sum()}")

    # 28 admission features
    X28 = static_df[STATIC_FEATS].values.astype(np.float32)

    # 148 combined features (28 static + 120 trajectory)
    traj_feat_cols = [c for c in traj_df.columns
                      if c not in ("Patient", "os_time", "os_event")]
    merged = static_df[["Patient"] + STATIC_FEATS].merge(
        traj_df[["Patient"] + traj_feat_cols], on="Patient")
    X148 = merged[STATIC_FEATS + traj_feat_cols].values.astype(np.float32)
    log.info(f"X28: {X28.shape}, X148: {X148.shape}")

    results  = []
    all_losses_28  = []
    all_losses_148 = []

    # ── DeepSurv (28 feat) ────────────────────────────────────────────────────
    log.info("\n══ DeepSurv (28 feat) ══════════════════════════════════════════")
    oof_p28, oof_S28, losses28 = oof_deepsurv(
        X28, t, e, EVAL_TIMES, name="DeepSurv-28",
        hidden=[256, 128, 64], dropout=0.3,
        lr=1e-3, weight_decay=1e-4, n_epochs=300, patience=40,
    )
    all_losses_28 = losses28
    m28 = compute_metrics("DeepSurv (28 feat)", "DL", oof_p28, oof_S28, t, e, EVAL_TIMES)
    results.append(m28)

    # ── DeepSurv (148 feat) ───────────────────────────────────────────────────
    log.info("\n══ DeepSurv (148 feat) ═════════════════════════════════════════")
    oof_p148, oof_S148, losses148 = oof_deepsurv(
        X148, t, e, EVAL_TIMES, name="DeepSurv-148",
        hidden=[256, 128, 64], dropout=0.3,
        lr=1e-3, weight_decay=1e-4, n_epochs=300, patience=40,
    )
    all_losses_148 = losses148
    m148 = compute_metrics("DeepSurv (148 feat)", "DL", oof_p148, oof_S148, t, e, EVAL_TIMES)
    results.append(m148)

    # ── Loss curves ───────────────────────────────────────────────────────────
    plot_loss_curves(all_losses_28, all_losses_148)

    # ── Append to main CSV ────────────────────────────────────────────────────
    csv_path = TBL_DIR / "cnuh_comprehensive_results.csv"
    existing  = pd.read_csv(csv_path)
    new_names = [r["Model"] for r in results]
    existing  = existing[~existing["Model"].isin(new_names)]
    new_df    = pd.DataFrame(results)
    for col in existing.columns:
        if col not in new_df.columns:
            new_df[col] = np.nan
    # Fix BS column names (stored as BS_24h_lo not BS_24h_lo)
    rename_map = {}
    for vt in EVAL_TIMES:
        k_old = f"BS_{int(vt)}h_lo"
        k_new = f"BS_{int(vt)}h_lo"
        # already correct; just ensure consistent naming
    new_df = new_df.reindex(columns=existing.columns)
    combined = pd.concat([existing, new_df], ignore_index=True)
    combined.to_csv(csv_path, index=False)
    log.info(f"\nSaved → {csv_path}  ({len(combined)} rows total)")

    # ── Summary ───────────────────────────────────────────────────────────────
    log.info("\n── DeepSurv Results ────────────────────────────────────────────")
    for r in results:
        log.info(f"  {r['Model']:<25}  C={r['C_str']}  "
                 f"tdAUC={r['tdAUC_str']}  IBS={r['IBS_str']}")


if __name__ == "__main__":
    main()
