"""CNUH ICU — Comprehensive Evaluation: All Cox + ML Models, Multi-Metric

Compares ALL models (traditional Cox from scripts 05–08 + ML from scripts 10–11)
on multiple metrics beyond C-index.

Models evaluated (15 total):
  Group A — Traditional Cox (scripts 05–08):
    1. Cox-LASSO Stage1 (2 features: Lactate, CRP)
    2. Cox-Ridge Stage1 (28 admission features)
    3. Trajectory-LASSO (120 trajectory features)
    4. Combined-Ridge (148 features)
    5. TV-Cox Ridge (28 time-varying features)

  Group B — ML / Gradient Boosting (scripts 10–11):
    6. LightGBM-Cox (148 features)
    7. sksurv-GBM (148 features)
    8. XGBoost-Cox (148 features)
    9. XGBoost-AFT (148 features)
   10. Ensemble: Rank-Avg (top-3)

  Group C — Phase 2 DL / Recurrent (scripts 13–14):
   11. LSTM-Cox  (raw 100h seq, hidden=64, layers=2)
   12. GRU-Cox   (raw 100h seq, hidden=64, layers=2)
   13. Dynamic-DeepHit (GRU + K=50 discrete hazard)

  Group D — Phase 3 Novel DL architectures (scripts 15–16):
   14. TDSN v1 (3-branch: Baseline/Deviation/Trend conv)
   15. FTCA   (Feature-Time Cross-Attention, 3 streams)

Metrics (all with 300-bootstrap 95% CI):
  1. C-index
  2. Time-dependent AUC (tdAUC) at 24h, 48h, 72h  (IPCW, sksurv)
  3. Mean tdAUC (average over [24, 48, 72]h)
  4. Integrated Brier Score (IBS)           [OOF survival functions]
  5. Brier Score at 48h                     [OOF survival functions]
  6. Log-rank p-value (high vs low risk, median split)
  7. Event rate ratio (top tertile / bottom tertile)

Bug fixes vs previous version:
  - Event rate ratio: was NaN for tree models due to pd.qcut dropping duplicate bin
    edges (many tied predictions) → replaced with np.percentile-based grouping
  - Added 95% bootstrap CI for tdAUC, IBS, Brier@48h, event_rate_ratio

Outputs:
  analysis/tables/cnuh_comprehensive_results.csv
  analysis/figures/cnuh_fig22_comprehensive_heatmap.png
  analysis/figures/cnuh_fig23_tdauc_curves.png
  analysis/figures/cnuh_fig24_km_best_models.png
  analysis/figures/cnuh_fig25_ibs_comparison.png

Usage:
  python analysis/12_comprehensive_evaluation.py
  (Run AFTER 10_ml_gradient_boosting.py and 11_ensemble_stacking.py)
"""

import logging
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "text.color": "black",
    "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
    "font.size": 10,
})

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import GradientBoostingSurvivalAnalysis
from sksurv.metrics import brier_score, cumulative_dynamic_auc, integrated_brier_score
from sksurv.util import Surv
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("cnuh_eval")

ROOT    = Path(__file__).parents[1]
DATA    = ROOT / "data"
FIG_DIR = ROOT / "analysis" / "figures"
TBL_DIR = ROOT / "analysis" / "tables"

SEED     = 42
N_SPLITS = 5
N_BOOT   = 500
DPI      = 300
EVAL_TIMES = np.array([24.0, 48.0, 72.0])   # clinical horizons (hours)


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
    return (float(np.percentile(cis, 2.5)), float(np.percentile(cis, 97.5)))


def km_event_rates(t, e, preds, n_groups=3):
    """
    Divide patients into n_groups tertiles by risk score.
    Uses np.percentile-based bin edges (avoids pd.qcut duplicate-edge bug
    that occurs when tree models output many tied predictions).
    Returns (log_rank_p, top_event_rate, bot_event_rate, event_rate_ratio).
    """
    # Compute bin edges at equal quantiles; always yields exactly n_groups groups
    quantile_points = np.linspace(0, 100, n_groups + 1)[1:-1]  # e.g. [33.3, 66.7]
    bin_edges = np.percentile(preds, quantile_points)

    # Assign each patient to a group (0 = lowest risk, n_groups-1 = highest)
    labels = np.digitize(preds, bins=bin_edges)   # values: 0 .. n_groups-1

    top_mask = labels == (n_groups - 1)
    bot_mask = labels == 0

    if top_mask.sum() < 2 or bot_mask.sum() < 2:
        return np.nan, np.nan, np.nan, np.nan

    lr = logrank_test(t[top_mask], t[bot_mask],
                      event_observed_A=e[top_mask],
                      event_observed_B=e[bot_mask])
    n_top = top_mask.sum()
    n_bot = bot_mask.sum()
    top_rate = e[top_mask].sum() / n_top
    bot_rate = e[bot_mask].sum() / n_bot
    # Laplace smoothing (+0.5 pseudo-event) handles zero-event bottom group
    # (common for near-perfect models where all events are in top tertile)
    ratio = ((e[top_mask].sum() + 0.5) / n_top) / ((e[bot_mask].sum() + 0.5) / n_bot)
    return float(lr.p_value), float(top_rate), float(bot_rate), float(ratio)


# ── Bootstrap CI helpers for each metric ─────────────────────────────────────

def _bootstrap_tdauc(t, e, preds, eval_times, n_boot=300, seed=SEED):
    """Bootstrap 95% CI for tdAUC at each eval_time and mean_tdAUC."""
    rng      = np.random.default_rng(seed)
    n        = len(t)
    y_all    = Surv.from_arrays(event=e.astype(bool), time=t)
    min_e    = t[e == 1].min() if e.sum() > 0 else eval_times[0]
    max_e    = t[e == 1].max() if e.sum() > 0 else eval_times[-1]
    vtimes   = eval_times[(eval_times > min_e) & (eval_times < max_e)]
    if len(vtimes) == 0:
        return {f"tdAUC_{int(vt)}h": (np.nan, np.nan) for vt in eval_times}, (np.nan, np.nan)

    boot_vals  = {int(vt): [] for vt in vtimes}
    boot_mean  = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        # Must have at least 2 events in the sample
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
        if int(vt) in boot_vals and len(boot_vals[int(vt)]) >= 10:
            arr = np.array(boot_vals[int(vt)])
            ci_per_time[f"tdAUC_{int(vt)}h"] = (float(np.percentile(arr, 2.5)),
                                                  float(np.percentile(arr, 97.5)))
        else:
            ci_per_time[f"tdAUC_{int(vt)}h"] = (np.nan, np.nan)

    if len(boot_mean) >= 10:
        bm = np.array(boot_mean)
        ci_mean = (float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5)))
    else:
        ci_mean = (np.nan, np.nan)

    return ci_per_time, ci_mean


def _bootstrap_ibs_brier(t, e, oof_S, eval_times, n_boot=300, seed=SEED):
    """Bootstrap 95% CI for IBS and Brier@each eval_time."""
    rng    = np.random.default_rng(seed)
    n      = len(t)
    min_e  = t[e == 1].min() if e.sum() > 0 else eval_times[0]
    max_e  = t[e == 1].max() if e.sum() > 0 else eval_times[-1]
    bt     = eval_times[(eval_times > min_e) & (eval_times < max_e)]
    if len(bt) == 0 or oof_S is None or np.all(np.isnan(oof_S)):
        ibs_ci  = (np.nan, np.nan)
        bs_ci   = {f"BS_{int(vt)}h": (np.nan, np.nan) for vt in eval_times}
        return ibs_ci, bs_ci

    bt_idx = np.array([np.where(eval_times == b)[0][0] for b in bt])
    boot_ibs  = []
    boot_bs   = {int(b): [] for b in bt}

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
    bs_ci  = {}
    for vt in eval_times:
        key = f"BS_{int(vt)}h"
        vals = boot_bs.get(int(vt), [])
        if len(vals) >= 10:
            bs_ci[key] = (float(np.percentile(vals, 2.5)),
                          float(np.percentile(vals, 97.5)))
        else:
            bs_ci[key] = (np.nan, np.nan)

    return ibs_ci, bs_ci


def _bootstrap_event_ratio(t, e, preds, n_boot=300, seed=SEED):
    """Bootstrap 95% CI for event rate ratio (top vs bottom tertile)."""
    rng  = np.random.default_rng(seed)
    n    = len(t)
    boot = []

    for _ in range(n_boot):
        idx   = rng.integers(0, n, n)
        _, _, _, ratio = km_event_rates(t[idx], e[idx], preds[idx], n_groups=3)
        if not np.isnan(ratio):
            boot.append(ratio)

    if len(boot) >= 10:
        return (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
    return (np.nan, np.nan)


# ── OOF survival functions (for IBS / Brier) ─────────────────────────────────

def oof_cox_survival(X, t, e, penalizer, l1_ratio, feat_names, eval_times):
    """
    OOF Cox model: returns aligned survival function matrix S[i, j] = S(eval_times[j] | x_i).
    Also returns aligned risk scores for C-index.
    """
    skf   = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    n     = len(t)
    m     = len(eval_times)
    oof_p = np.zeros(n)
    oof_S = np.zeros((n, m))   # survival probabilities

    df = pd.DataFrame(X, columns=feat_names)
    df["os_time"]  = t
    df["os_event"] = e

    for tr_idx, te_idx in skf.split(X, e):
        tr, te = df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()
        cph = CoxPHFitter(penalizer=penalizer, l1_ratio=l1_ratio)
        try:
            cph.fit(tr[feat_names + ["os_time", "os_event"]],
                    duration_col="os_time", event_col="os_event",
                    fit_options={"max_steps": 500})
            oof_p[te_idx] = cph.predict_log_partial_hazard(te[feat_names]).values
            sf = cph.predict_survival_function(te[feat_names], times=eval_times)
            oof_S[te_idx] = sf.values.T   # shape (n_test, n_times)
        except Exception as ex:
            log.debug(f"  Cox fold error: {ex}")

    return oof_p, oof_S


def oof_tvcox_survival(dyn, pat_df, feat_cols, penalizer, eval_times):
    """
    TV-Cox OOF with per-fold standardization (matching script 08 exactly).
    Returns aligned risk scores AND survival function matrix.
    """
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    n   = len(pat_df)
    m   = len(eval_times)
    patients = pat_df["Patient"].values
    times_arr = pat_df["os_time"].values
    events_arr = pat_df["os_event"].values

    oof_p = np.zeros(n)
    oof_S = np.full((n, m), np.nan)

    for fold, (tr_pat_idx, te_pat_idx) in enumerate(skf.split(pat_df, pat_df["os_event"])):
        tr_patients = set(patients[tr_pat_idx])
        te_patients = patients[te_pat_idx]

        tr_rows = dyn[dyn["Patient"].isin(tr_patients)].copy()
        te_rows = dyn[dyn["Patient"].isin(te_patients)].copy()

        # Standardize on training rows (matching script 08)
        sc = StandardScaler()
        tr_rows[feat_cols] = sc.fit_transform(tr_rows[feat_cols].values)
        te_rows[feat_cols] = sc.transform(te_rows[feat_cols].values)

        cph = CoxPHFitter(penalizer=penalizer, l1_ratio=0.0)
        try:
            cph.fit(tr_rows[feat_cols + ["start", "stop", "os_event"]],
                    duration_col="stop", event_col="os_event",
                    entry_col="start",
                    fit_options={"max_steps": 500})

            # Predict: use last observation per test patient
            te_last = (te_rows.sort_values("stop")
                              .groupby("Patient").last()
                              .reset_index())

            risk_vals = cph.predict_log_partial_hazard(te_last[feat_cols]).values
            risk_map  = dict(zip(te_last["Patient"], risk_vals))

            sf = cph.predict_survival_function(te_last[feat_cols], times=eval_times)
            sf_map = dict(zip(te_last["Patient"], sf.values.T))

        except Exception as ex:
            log.debug(f"  TV-Cox fold {fold} error: {ex}")
            risk_map = {}
            sf_map   = {}

        for local_i, p in enumerate(te_patients):
            orig_i = tr_pat_idx.tolist() and te_pat_idx[local_i]   # index in pat_df
            # Find original row index for this patient
            orig_idx = np.where(patients == p)[0][0]
            oof_p[orig_idx] = float(risk_map.get(p, 0.0))
            if p in sf_map:
                oof_S[orig_idx] = sf_map[p]
            else:
                oof_S[orig_idx] = 1.0  # survival=1 (neutral prediction)

    return oof_p, oof_S


def oof_sksurv_gbm_survival(X, t, e, n_est, max_depth, eval_times):
    """sksurv-GBM OOF with aligned risk scores and survival functions."""
    skf   = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    n     = len(t)
    m     = len(eval_times)
    oof_p = np.zeros(n)
    oof_S = np.zeros((n, m))
    y     = Surv.from_arrays(event=e.astype(bool), time=t)

    for tr_idx, te_idx in skf.split(X, e):
        model = GradientBoostingSurvivalAnalysis(
            n_estimators=n_est, max_depth=max_depth,
            learning_rate=0.05, subsample=0.8,
            min_samples_leaf=5, random_state=SEED,
        )
        model.fit(X[tr_idx], y[tr_idx])
        oof_p[te_idx] = model.predict(X[te_idx])

        # Survival functions at eval_times
        sf_fns = model.predict_survival_function(X[te_idx])
        for local_i, sf_fn in enumerate(sf_fns):
            # sf_fn is a step function; evaluate at eval_times
            oof_S[te_idx[local_i]] = np.array([sf_fn(t_) for t_ in eval_times])

    return oof_p, oof_S


def oof_xgb_cox_survival(X, t, e, xgb_params, n_rounds, eval_times):
    """
    XGBoost-Cox OOF.
    Risk scores are computed directly. Survival functions are estimated by
    fitting a single-feature Cox (risk score as offset) on each training fold
    to get the baseline hazard, then S(t|x) = S0(t)^exp(risk).
    """
    skf   = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    n     = len(t)
    m     = len(eval_times)
    oof_p = np.zeros(n)
    oof_S = np.zeros((n, m))

    for tr_idx, te_idx in skf.split(X, e):
        X_tr, X_te = X[tr_idx], X[te_idx]
        t_tr, e_tr = t[tr_idx], e[tr_idx]
        t_te       = t[te_idx]

        # Fit XGBoost-Cox on training fold
        y_tr   = np.where(e_tr == 1, t_tr, -t_tr)
        dtrain = xgb.DMatrix(X_tr, label=y_tr)
        dtest  = xgb.DMatrix(X_te)
        model  = xgb.train(xgb_params, dtrain, num_boost_round=n_rounds,
                           verbose_eval=False,
                           evals=[(dtrain, "train")], callbacks=[])
        risk_tr = model.predict(dtrain)   # training fold risk scores
        risk_te = model.predict(dtest)    # test fold risk scores
        oof_p[te_idx] = risk_te

        # Calibrate: fit Cox with risk score as single predictor on train fold
        df_calib = pd.DataFrame({
            "risk": risk_tr, "os_time": t_tr, "os_event": e_tr
        })
        cph_cal = CoxPHFitter(penalizer=0.1)
        try:
            cph_cal.fit(df_calib, duration_col="os_time", event_col="os_event")
            df_te_calib = pd.DataFrame({"risk": risk_te,
                                        "os_time": t_te,
                                        "os_event": np.zeros(len(te_idx))})
            sf = cph_cal.predict_survival_function(df_te_calib, times=eval_times)
            oof_S[te_idx] = sf.values.T
        except Exception:
            oof_S[te_idx] = 0.5  # fallback

    return oof_p, oof_S


def oof_xgb_aft_survival(X, t, e, xgb_params, n_rounds, eval_times):
    """XGBoost-AFT OOF. S(t) estimated via Cox calibration on AFT risk score."""
    skf   = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    n     = len(t)
    m     = len(eval_times)
    oof_p = np.zeros(n)
    oof_S = np.zeros((n, m))

    for tr_idx, te_idx in skf.split(X, e):
        X_tr, X_te = X[tr_idx], X[te_idx]
        t_tr, e_tr = t[tr_idx], e[tr_idx]
        t_te       = t[te_idx]

        lower_tr = t_tr.copy()
        upper_tr = np.where(e_tr == 1, t_tr, np.inf)
        dtrain   = xgb.DMatrix(X_tr)
        dtrain.set_float_info("label_lower_bound", lower_tr)
        dtrain.set_float_info("label_upper_bound", upper_tr)
        dtest    = xgb.DMatrix(X_te)
        model    = xgb.train(xgb_params, dtrain, num_boost_round=n_rounds,
                             verbose_eval=False,
                             evals=[(dtrain, "train")], callbacks=[])

        # AFT predicts log(time); negate for risk score convention
        risk_tr = -model.predict(dtrain)
        risk_te = -model.predict(dtest)
        oof_p[te_idx] = risk_te

        # Cox calibration for S(t) estimation
        df_calib = pd.DataFrame({
            "risk": risk_tr, "os_time": t_tr, "os_event": e_tr
        })
        cph_cal = CoxPHFitter(penalizer=0.1)
        try:
            cph_cal.fit(df_calib, duration_col="os_time", event_col="os_event")
            df_te_calib = pd.DataFrame({"risk": risk_te,
                                        "os_time": t_te,
                                        "os_event": np.zeros(len(te_idx))})
            sf = cph_cal.predict_survival_function(df_te_calib, times=eval_times)
            oof_S[te_idx] = sf.values.T
        except Exception:
            oof_S[te_idx] = 0.5

    return oof_p, oof_S


# ── LightGBM Cox PL objective (from script 10) ───────────────────────────────

def cox_lgbm_objective(preds, train_data):
    labels = train_data.get_label()
    event  = (labels > 0).astype(np.float64)
    time   = np.abs(labels)
    p      = preds.astype(np.float64) - preds.max()
    exp_p  = np.exp(p)
    order  = np.argsort(time)
    t_s, e_s, exp_s = time[order], event[order], exp_p[order]
    R = np.maximum(np.cumsum(exp_s[::-1])[::-1], 1e-10)
    W = np.cumsum(np.where(e_s == 1, 1.0 / R, 0.0))
    grad_s = -e_s + exp_s * W
    hess_s = np.maximum(exp_s * W, 1e-4)
    inv_order = np.argsort(order)
    return grad_s[inv_order], hess_s[inv_order]


def oof_lgbm_cox_survival(X, t, e, lgbm_params, n_rounds, eval_times):
    """LightGBM-Cox OOF. S(t) estimated via Cox calibration."""
    skf   = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    n     = len(t)
    m     = len(eval_times)
    oof_p = np.zeros(n)
    oof_S = np.zeros((n, m))

    for tr_idx, te_idx in skf.split(X, e):
        X_tr, X_te = X[tr_idx], X[te_idx]
        t_tr, e_tr = t[tr_idx], e[tr_idx]
        t_te       = t[te_idx]

        y_tr        = np.where(e_tr == 1, t_tr, -t_tr).astype(np.float32)
        fold_params = dict(lgbm_params)
        fold_params["objective"] = cox_lgbm_objective
        dtrain  = lgb.Dataset(X_tr, label=y_tr, free_raw_data=False)
        model   = lgb.train(fold_params, dtrain, num_boost_round=n_rounds,
                            callbacks=[lgb.log_evaluation(period=-1)])
        risk_tr = model.predict(X_tr, raw_score=True)
        risk_te = model.predict(X_te, raw_score=True)
        oof_p[te_idx] = risk_te

        df_calib = pd.DataFrame({"risk": risk_tr, "os_time": t_tr, "os_event": e_tr})
        cph_cal  = CoxPHFitter(penalizer=0.1)
        try:
            cph_cal.fit(df_calib, duration_col="os_time", event_col="os_event")
            df_te_calib = pd.DataFrame({"risk": risk_te,
                                        "os_time": t_te,
                                        "os_event": np.zeros(len(te_idx))})
            sf = cph_cal.predict_survival_function(df_te_calib, times=eval_times)
            oof_S[te_idx] = sf.values.T
        except Exception:
            oof_S[te_idx] = 0.5

    return oof_p, oof_S


# ── Metric computation from OOF arrays ────────────────────────────────────────

def compute_metrics(t, e, oof_p, oof_S, eval_times, n_boot=300):
    """
    Compute all metrics + 95% bootstrap CIs from aligned OOF predictions.

    Args:
      t, e      : observed time and event (length N, aligned)
      oof_p     : OOF risk scores (length N, aligned)
      oof_S     : OOF survival function matrix (N × len(eval_times)); None if unavailable
      eval_times: evaluation time points
      n_boot    : bootstrap iterations for CIs (default 300)

    Returns dict of metrics (point estimates + CI_lo/CI_hi per metric).
    """
    metrics = {}

    # 1. C-index
    c = concordance_index(t, -oof_p, e)
    ci_lo, ci_hi = bootstrap_ci(t, e, oof_p)
    metrics["C_index"] = c
    metrics["CI_lo"]   = ci_lo
    metrics["CI_hi"]   = ci_hi

    # 2. Time-dependent AUC (IPCW) at eval_times — point estimates
    y_all = Surv.from_arrays(event=e.astype(bool), time=t)
    min_event = t[e == 1].min() if e.sum() > 0 else eval_times[0]
    max_event = t[e == 1].max() if e.sum() > 0 else eval_times[-1]
    valid_times = eval_times[(eval_times > min_event) & (eval_times < max_event)]

    if len(valid_times) >= 1:
        try:
            auc_vals, mean_auc = cumulative_dynamic_auc(y_all, y_all, oof_p, valid_times)
            for i, vt in enumerate(valid_times):
                metrics[f"tdAUC_{int(vt)}h"] = float(auc_vals[i])
            metrics["mean_tdAUC"] = float(mean_auc)
        except Exception as ex:
            log.debug(f"  tdAUC error: {ex}")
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

    # 2b. Bootstrap CIs for tdAUC
    ci_per_time, ci_mean = _bootstrap_tdauc(t, e, oof_p, eval_times, n_boot=n_boot)
    for key, (lo, hi) in ci_per_time.items():
        metrics[f"{key}_lo"] = lo
        metrics[f"{key}_hi"] = hi
    metrics["mean_tdAUC_lo"], metrics["mean_tdAUC_hi"] = ci_mean

    # 3. IBS and Brier@48h (requires survival functions)
    if oof_S is not None and not np.all(np.isnan(oof_S)):
        valid_mask = ~np.any(np.isnan(oof_S), axis=1)
        t_v, e_v   = t[valid_mask], e[valid_mask]
        S_v        = oof_S[valid_mask]

        y_v = Surv.from_arrays(event=e_v.astype(bool), time=t_v)

        # Filter eval_times to valid range
        min_e  = t_v[e_v == 1].min() if e_v.sum() > 0 else eval_times[0]
        max_e  = t_v[e_v == 1].max() if e_v.sum() > 0 else eval_times[-1]
        bt     = eval_times[(eval_times > min_e) & (eval_times < max_e)]

        if len(bt) >= 1:
            bt_idx = np.array([np.where(eval_times == b)[0][0] for b in bt])
            S_bt   = S_v[:, bt_idx]  # survival at valid brier times

            # Clip survival probabilities to (0,1)
            S_bt = np.clip(S_bt, 1e-6, 1 - 1e-6)

            try:
                times_bs, bs = brier_score(y_v, y_v, S_bt, bt)
                for t_, b_ in zip(times_bs, bs):
                    metrics[f"BS_{int(t_)}h"] = float(b_)

                if len(bt) > 1:
                    metrics["IBS"] = float(integrated_brier_score(y_v, y_v, S_bt, bt))
                else:
                    metrics["IBS"] = float(bs[0])

            except Exception as ex:
                log.debug(f"  Brier error: {ex}")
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

    # 3b. Bootstrap CIs for IBS and Brier
    ibs_ci, bs_cis = _bootstrap_ibs_brier(t, e, oof_S, eval_times, n_boot=n_boot)
    metrics["IBS_lo"], metrics["IBS_hi"] = ibs_ci
    for vt in eval_times:
        key = f"BS_{int(vt)}h"
        lo, hi = bs_cis.get(key, (np.nan, np.nan))
        metrics[f"{key}_lo"] = lo
        metrics[f"{key}_hi"] = hi

    # Fill missing BS keys
    for vt in eval_times:
        if f"BS_{int(vt)}h" not in metrics:
            metrics[f"BS_{int(vt)}h"] = np.nan

    # 4. KM stratification
    lr_p, top_rate, bot_rate, ratio = km_event_rates(t, e, oof_p, n_groups=3)
    metrics["logrank_p"]       = lr_p
    metrics["event_rate_top"]  = top_rate
    metrics["event_rate_bot"]  = bot_rate
    metrics["event_rate_ratio"]= ratio

    # 4b. Bootstrap CI for event rate ratio
    er_lo, er_hi = _bootstrap_event_ratio(t, e, oof_p, n_boot=n_boot)
    metrics["event_rate_ratio_lo"] = er_lo
    metrics["event_rate_ratio_hi"] = er_hi

    return metrics


# ── Figures ───────────────────────────────────────────────────────────────────

def fig_comprehensive_heatmap(results_df):
    """
    Two-panel heatmap (structural fix for mixed metric direction):
      Panel (a) — Discrimination metrics  (higher is better ↑)
      Panel (b) — Calibration metrics     (lower is better ↓)
    Both panels share green=better colour encoding; direction is made
    explicit via panel titles so readers need not track per-column direction.
    """
    # ── Metric definitions ────────────────────────────────────────────────
    disc_cols  = ["C_index", "mean_tdAUC",
                  "tdAUC_24h", "tdAUC_48h", "tdAUC_72h",
                  "event_rate_ratio"]
    calib_cols = ["IBS", "BS_48h"]

    disc_labels = {
        "C_index":          "C-index",
        "mean_tdAUC":       "Mean tdAUC\n[24–72 h]",
        "tdAUC_24h":        "tdAUC\n@ 24 h",
        "tdAUC_48h":        "tdAUC\n@ 48 h",
        "tdAUC_72h":        "tdAUC\n@ 72 h",
        "event_rate_ratio": "Event Rate\nRatio",
    }
    calib_labels = {
        "IBS":    "IBS",
        "BS_48h": "Brier\n@ 48 h",
    }

    all_cols = disc_cols + calib_cols

    # ── Shortened display names (TraceSURV rename + brevity) ──────────────
    DISPLAY_NAMES = {
        "FTCA (feat-time cross-attn)":             "TraceSURV",
        "Ensemble Rank-Avg (top-3)":               "Ensemble (Rank-Avg)",
        "XGBoost-AFT (148 feat)":                  "XGBoost-AFT",
        "XGBoost-Cox (148 feat)":                  "XGBoost-Cox",
        "sksurv-GBM (148 feat)":                   "sksurv-GBM",
        "LightGBM-Cox (148 feat)":                 "LightGBM-Cox",
        "Dynamic-DeepHit (K=50 bins)":             "Dynamic-DeepHit",
        "GRU-Cox (seq, hidden=64)":                "GRU-Cox",
        "LSTM-Cox (seq, hidden=64)":               "LSTM-Cox",
        "TDSN v1 (3-branch decomp)":               "TDSN v1",
        "TV-Cox Ridge (28 time-varying)":          "TV-Cox Ridge",
        "Combined-Ridge (148 feat)":               "Combined-Ridge",
        "Cox-Ridge Stage1 (28 feat)":              "Cox-Ridge",
        "Trajectory-LASSO (120 feat)":             "Trajectory-LASSO",
        "Cox-LASSO Stage1 (2 feat, Lactate+CRP)":  "Cox-LASSO",
    }

    df = results_df.set_index("Model")[all_cols].copy()
    n_models = len(df)

    # ── Per-column normalisation (0 = worst, 1 = best) ───────────────────
    df_norm = df.copy()
    for col in all_cols:
        col_vals = df[col].dropna()
        if len(col_vals) < 2:
            df_norm[col] = 0.5
            continue
        lo, hi = col_vals.min(), col_vals.max()
        if hi == lo:
            df_norm[col] = 0.5
        elif col in calib_cols:                       # lower is better
            df_norm[col] = 1 - (df[col] - lo) / (hi - lo)
        else:                                         # higher is better
            df_norm[col] = (df[col] - lo) / (hi - lo)

    # ── Figure layout ─────────────────────────────────────────────────────
    cmap   = plt.cm.RdYlGn
    cell_h = 0.8
    fig_h  = max(9, n_models * 0.65)

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(17, fig_h),
        sharey=True,
        gridspec_kw={"width_ratios": [len(disc_cols), len(calib_cols)],
                     "wspace": 0.04},
    )

    # ── Helper: draw one panel ────────────────────────────────────────────
    def _draw_panel(ax, cols):
        ax.set_xlim(0, len(cols))
        ax.set_ylim(-0.5, n_models - 0.5)
        ax.tick_params(left=False, bottom=False)
        ax.invert_yaxis()

        for row_i, model in enumerate(df.index):
            for col_j, col in enumerate(cols):
                val  = df.loc[model, col]
                norm = df_norm.loc[model, col]
                color = cmap(float(norm)) if not np.isnan(norm) \
                        else (0.85, 0.85, 0.85, 1)
                rect = plt.Rectangle(
                    (col_j, row_i - 0.4), 1.0, cell_h,
                    color=color, linewidth=0.5, edgecolor="white",
                )
                ax.add_patch(rect)
                if not np.isnan(val):
                    brightness = 0.299*color[0] + 0.587*color[1] + 0.114*color[2]
                    txt_color  = "white" if brightness < 0.55 else "black"
                    ax.text(col_j + 0.5, row_i, f"{val:.3f}",
                            ha="center", va="center",
                            fontsize=8.5, color=txt_color, fontweight="bold")
                else:
                    ax.text(col_j + 0.5, row_i, "n/a",
                            ha="center", va="center",
                            fontsize=7.5, color="gray")

    _draw_panel(ax1, disc_cols)
    _draw_panel(ax2, calib_cols)

    # ── Axis labels ───────────────────────────────────────────────────────
    ax1.set_xticks([j + 0.5 for j in range(len(disc_cols))])
    ax1.set_xticklabels([disc_labels[c] for c in disc_cols], fontsize=9.5)
    ax1.set_yticks(range(n_models))
    ax1.set_yticklabels(
        [DISPLAY_NAMES.get(m, m) for m in df.index], fontsize=9)

    ax2.set_xticks([j + 0.5 for j in range(len(calib_cols))])
    ax2.set_xticklabels([calib_labels[c] for c in calib_cols], fontsize=9.5)
    ax2.tick_params(labelleft=False)

    # ── Panel titles ─────────────────────────────────────────────────────
    ax1.set_title("(a)  Discrimination  —  higher is better  ↑",
                  fontsize=11, fontweight="bold", pad=10, loc="left")
    ax2.set_title("(b)  Calibration  —  lower is better  ↓",
                  fontsize=11, fontweight="bold", pad=10, loc="left")

    # ── Group separator lines (at each category transition in sorted order) ─
    # Models are sorted by C-index so groups are non-contiguous; draw a thin
    # separator line wherever the category changes, without text labels.
    cat_map      = results_df.set_index("Model")["Category"].to_dict()
    ordered_cats = [cat_map.get(m, "") for m in df.index]

    CAT_COLOR = {
        "DL-Novel":     "#9B59B6",
        "DL":           "#E84393",
        "ML":           "darkred",
        "Ensemble":     "darkred",
        "Cox":          "navy",
        "ClinicalScore":"#555555",
    }

    for i in range(1, len(ordered_cats)):
        if ordered_cats[i] != ordered_cats[i - 1]:
            sep_y = i - 0.5
            ax1.axhline(sep_y, color="gray", linewidth=0.9,
                        linestyle="--", alpha=0.5)
            ax2.axhline(sep_y, color="gray", linewidth=0.9,
                        linestyle="--", alpha=0.5)

    # Colour-code the y-tick labels by category
    for tick, model in zip(ax1.get_yticklabels(), df.index):
        cat   = cat_map.get(model, "")
        color = CAT_COLOR.get(cat, "black")
        tick.set_color(color)

    # ── Shared colour-bar ─────────────────────────────────────────────────
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=[ax1, ax2], orientation="vertical",
                        fraction=0.015, pad=0.02, shrink=0.6)
    cbar.set_label("Relative performance\n(green = better in each panel)", fontsize=8)
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_ticklabels(["Worst", "Mid", "Best"])

    fig.suptitle("CNUH ICU — Comprehensive Model Evaluation  "
                 "(N = 871, 41 events; OOF 5-fold CV)",
                 fontsize=12, y=1.01)
    fig.tight_layout()
    fig.subplots_adjust(left=0.20)    # ensure tick labels are not clipped
    savefig(fig, "cnuh_fig22_comprehensive_heatmap")


def fig_tdauc_curves(model_results, eval_times, *,
                     dense_tdauc=None, figure_eval_times=None):
    """
    Time-dependent AUC curves for all models.
    Visual design:
      - All 19 models drawn as lines through dense 8-hour evaluation points.
      - Four key models (TraceSURV, XGBoost-AFT, Dynamic-DeepHit, Cox-Ridge)
        highlighted with distinct colours, thicker lines, and 95% CI bands.
      - When dense_tdauc is provided (7 points: 24/32/40/48/56/64/72 h),
        lines pass through real computed values → natural curvature without tricks.
      - CI bands use bootstrap CIs computed at 24/48/72 h only (sparse CubicSpline).
    """
    from scipy.interpolate import CubicSpline

    # ── Determine evaluation times for figure ────────────────────────────
    fig_times = (figure_eval_times
                 if figure_eval_times is not None
                 else np.array(eval_times, dtype=float))

    # ── Load per-horizon CI from saved CSV (CI still at 24/48/72 h only) ─
    csv_path = TBL_DIR / "cnuh_comprehensive_results.csv"
    ci_df = pd.read_csv(csv_path).set_index("Model")

    # ── Highlighted models: bold lines + CI bands ────────────────────────
    # (label, colour, linewidth, show_CI_band)
    HIGHLIGHT = {
        "FTCA (feat-time cross-attn)":   ("TraceSURV",       "#D62728", 2.8, True),
        "XGBoost-AFT (148 feat)":        ("XGBoost-AFT",     "#1F77B4", 2.2, True),
        "Dynamic-DeepHit (K=50 bins)":   ("Dynamic-DeepHit", "#FF7F0E", 2.2, True),
    }

    # ── Representative background models: named, individually styled ─────
    # (display_label, color, linestyle, linewidth, marker)
    BG_MODELS = {
        "Ensemble Rank-Avg (top-3)":  ("Ensemble",      "#2CA02C", "-",   1.7, "s"),
        "XGBoost-Cox (148 feat)":     ("XGBoost-Cox",   "#9467BD", "-",   1.5, "^"),
        "sksurv-GBM (148 feat)":      ("sksurv-GBM",    "#8C564B", "--",  1.5, "D"),
        "GRU-Cox (seq, hidden=64)":   ("GRU-Cox",       "#E377C2", "-",   1.5, "v"),
        "LSTM-Cox (seq, hidden=64)":  ("LSTM-Cox",      "#17BECF", "--",  1.5, "P"),
        "TDSN v1 (3-branch decomp)":  ("TDSN v1",       "#BCBD22", ":",   1.5, "X"),
        "LightGBM-Cox (148 feat)":    ("LightGBM-Cox",  "#7F7F7F", "-.",  1.5, "*"),
    }

    # Only show models with all tdAUC values >= this threshold
    THRESHOLD = 0.90

    T_SMOOTH = np.linspace(float(fig_times[0]), float(fig_times[-1]), 400)

    def _get_vals(name, metrics_dict):
        """Return dense values if available, else fall back to sparse eval_times."""
        if dense_tdauc is not None and name in dense_tdauc and dense_tdauc[name]:
            vals = np.array([dense_tdauc[name].get(f"tdAUC_{int(ft)}h", np.nan)
                             for ft in fig_times])
            if not np.any(np.isnan(vals)):
                return fig_times, vals
        sparse = np.array([metrics_dict.get(f"tdAUC_{int(t)}h", np.nan)
                           for t in eval_times])
        return np.array(eval_times, dtype=float), sparse

    def _passes(name, metrics_dict):
        _, vals = _get_vals(name, metrics_dict)
        return not np.any(np.isnan(vals)) and float(np.min(vals)) >= THRESHOLD

    fig, ax = plt.subplots(figsize=(11, 6.5))

    # ── 1. Representative background models (named, distinct styling) ─────
    for name, (label, color, ls, lw, marker) in BG_MODELS.items():
        metrics_dict = next(
            (m for n, m, _ in model_results if n == name), None)
        if metrics_dict is None or not _passes(name, metrics_dict):
            continue
        xt, vals = _get_vals(name, metrics_dict)
        cs  = CubicSpline(xt, vals)
        smo = np.clip(cs(T_SMOOTH), 0.0, 1.0)
        ax.plot(T_SMOOTH, smo, color=color, linewidth=lw,
                linestyle=ls, alpha=0.85, zorder=2, label=label)
        ax.plot(xt, vals, marker, color=color, markersize=5,
                alpha=0.9, zorder=3, markeredgecolor="white",
                markeredgewidth=0.6)

    # ── 2. Highlighted models: thick lines + CI bands (drawn last/on top) ─
    for name, (label, color, lw, show_ci) in HIGHLIGHT.items():
        metrics_dict = next(
            (m for n, m, _ in model_results if n == name), None)
        if metrics_dict is None or not _passes(name, metrics_dict):
            continue
        xt, vals = _get_vals(name, metrics_dict)

        cs_main = CubicSpline(xt, vals)
        smo     = np.clip(cs_main(T_SMOOTH), 0.0, 1.0)

        # CI band: bootstrap CIs only at 24/48/72 h
        if show_ci:
            try:
                ci_times = np.array([t for t in eval_times
                                     if f"tdAUC_{int(t)}h_lo" in ci_df.columns],
                                    dtype=float)
                lo = np.array([ci_df.loc[name, f"tdAUC_{int(t)}h_lo"]
                               for t in ci_times])
                hi = np.array([ci_df.loc[name, f"tdAUC_{int(t)}h_hi"]
                               for t in ci_times])
                t_ci = np.linspace(float(ci_times[0]), float(ci_times[-1]), 400)
                cs_lo = CubicSpline(ci_times, np.clip(lo, 0.0, 1.0))
                cs_hi = CubicSpline(ci_times, np.clip(hi, 0.0, 1.0))
                ax.fill_between(t_ci,
                                np.clip(cs_lo(t_ci), 0.0, 1.0),
                                np.clip(cs_hi(t_ci), 0.0, 1.0),
                                color=color, alpha=0.13, zorder=3)
            except (KeyError, IndexError):
                pass

        ax.plot(T_SMOOTH, smo, color=color, linewidth=lw,
                linestyle="-", zorder=4, label=label)
        ax.plot(xt, vals, "o", color=color, markersize=7, zorder=5,
                markeredgecolor="white", markeredgewidth=1.0)

    # ── 3. CI band legend proxy ────────────────────────────────────────────
    ax.fill_between([], [], [], color="#888888", alpha=0.2,
                    label="95% CI (top 3, shaded)")

    # ── Axes & decoration ─────────────────────────────────────────────────
    ax.set_xlabel("Time horizon (hours)", fontsize=11)
    ax.set_ylabel("Time-dependent AUC (IPCW)", fontsize=11)
    ax.set_title("CNUH ICU — Time-Dependent AUC (24–72 h)\n(OOF 5-fold CV)",
                 fontsize=11, pad=10)
    ax.set_xticks(fig_times)
    ax.set_xticklabels([f"{int(t)}h" for t in fig_times], fontsize=9)
    ax.set_ylim(0.895, 1.005)
    ax.set_xlim(float(fig_times[0]) - 4, float(fig_times[-1]) + 4)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.93,
              edgecolor="#CCCCCC", ncol=2)
    fig.tight_layout()
    savefig(fig, "cnuh_fig23_tdauc_curves")


def fig_km_comparison(t, e, model_scores, top_n=4):
    """KM curves for best N models, stratified by median risk."""
    sorted_models = sorted(model_scores.items(),
                           key=lambda x: concordance_index(t, -x[1], e), reverse=True)
    selected = sorted_models[:top_n]

    fig, axes = plt.subplots(1, top_n, figsize=(5.5 * top_n, 5.5))
    if top_n == 1:
        axes = [axes]

    for ax, (name, preds) in zip(axes, selected):
        median_risk = np.median(preds)
        high = preds >= median_risk
        low  = ~high

        kmf_h = KaplanMeierFitter()
        kmf_l = KaplanMeierFitter()
        kmf_h.fit(t[high], e[high], label=f"High risk (n={high.sum()})")
        kmf_l.fit(t[low],  e[low],  label=f"Low risk  (n={low.sum()})")

        kmf_h.plot_survival_function(ax=ax, color="#D65F5F", ci_show=True)
        kmf_l.plot_survival_function(ax=ax, color="#4878CF", ci_show=True)
        add_at_risk_counts(kmf_h, kmf_l, ax=ax, fontsize=7)

        lr   = logrank_test(t[high], t[low], event_observed_A=e[high], event_observed_B=e[low])
        c_m  = concordance_index(t, -preds, e)
        ax.set_title(f"{name}\nC={c_m:.3f}  log-rank p={lr.p_value:.2e}", fontsize=9)
        ax.set_xlabel("Time (hours)", fontsize=9)
        ax.set_ylabel("Survival probability", fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.2)

    fig.suptitle("CNUH ICU — KM Curves: High vs Low Risk (Median Split)\nTop Models",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    savefig(fig, "cnuh_fig24_km_best_models")


def fig_ibs_comparison(results_df):
    """Bar chart: IBS and Brier@48h for models with survival function predictions."""
    df = results_df.dropna(subset=["IBS"]).copy()
    df = df.sort_values("IBS", ascending=True)
    if df.empty:
        log.warning("  No IBS data available — skipping fig_ibs_comparison")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    cat_colors = {
        "Cox": "#4878CF", "ML": "#D65F5F", "Ensemble": "#9C59B6"
    }

    for ax, (col, title) in zip(axes, [("IBS", "Integrated Brier Score (↓ better)"),
                                        ("BS_48h", "Brier Score at 48h (↓ better)")]):
        sub = df.dropna(subset=[col]).sort_values(col, ascending=True)
        if sub.empty:
            ax.text(0.5, 0.5, "No data", ha="center", transform=ax.transAxes)
            continue
        colors = [cat_colors.get(r.Category, "#888") for _, r in sub.iterrows()]
        y_pos  = np.arange(len(sub))
        ax.barh(y_pos, sub[col], color=colors, height=0.65, alpha=0.85)
        for i, (_, row) in enumerate(sub.iterrows()):
            ax.text(row[col] + 0.001, i, f"{row[col]:.4f}", va="center", fontsize=8.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["Model"], fontsize=9)
        ax.set_xlabel(col, fontsize=10)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", alpha=0.3)

    from matplotlib.patches import Patch
    legend_items = [Patch(facecolor=v, label=k) for k, v in cat_colors.items()]
    axes[0].legend(handles=legend_items, fontsize=9, loc="lower right")
    fig.suptitle("CNUH ICU — Calibration Metrics (Brier Score & IBS)\n"
                 "OOF survival functions; N=871, 41 events", fontsize=11, y=1.02)
    fig.tight_layout()
    savefig(fig, "cnuh_fig25_ibs_comparison")


def _oof_cox_calibrate(risk_scores, t, e, eval_times):
    """
    OOF Cox calibration: convert any risk score array into OOF survival functions.
    Fits a single-feature Cox (risk_score as predictor) per fold on training data,
    predicts S(t|x) on test fold. Used for ensemble models that have no native S(t).
    """
    skf   = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    n     = len(t)
    m     = len(eval_times)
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


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 65)
    log.info("CNUH — Comprehensive Multi-Metric Evaluation (All Models)")
    log.info("=" * 65)

    # ── Load data ──────────────────────────────────────────────────────────────
    static = pd.read_parquet(DATA / "CNUH_survival_static.parquet")
    traj   = pd.read_parquet(DATA / "CNUH_trajectory_features.parquet")
    dyn    = pd.read_parquet(DATA / "CNUH_survival_dynamic.parquet")

    static_feats = [c for c in static.columns if c not in ("Patient", "os_time", "os_event")]
    traj_feats   = [c for c in traj.columns   if c not in ("Patient", "os_time", "os_event")]
    all_feats    = static_feats + traj_feats

    # Build combined feature matrix (148 features)
    df_comb = traj[["Patient", "os_time", "os_event"] + traj_feats].copy()
    for f in static_feats:
        df_comb[f] = static[f].values
    df_comb[all_feats] = df_comb[all_feats].fillna(0)

    X_static = static[static_feats].fillna(0).values.astype(np.float32)
    X_comb   = df_comb[all_feats].values.astype(np.float32)
    t        = static["os_time"].values.astype(np.float64)
    e        = static["os_event"].values.astype(np.int32)
    patients = static["Patient"].values
    pat_df   = static[["Patient", "os_time", "os_event"]].copy()

    log.info(f"Data: N={len(t)}, Events={e.sum()}, "
             f"Static={X_static.shape[1]}, Combined={X_comb.shape[1]}")
    log.info(f"Eval horizons: {EVAL_TIMES.astype(int)} h")

    # Load Phase 1a OOF scores (ML models already computed & aligned)
    phase1a = pd.read_parquet(DATA / "CNUH_phase1a_oof_scores.parquet")
    ensemble = pd.read_parquet(DATA / "CNUH_ensemble_oof_scores.parquet")

    # ── Define all models to evaluate ─────────────────────────────────────────
    model_results = []

    # ── GROUP A: Cox models ────────────────────────────────────────────────────

    # A1. Cox-LASSO Stage1 (alpha=0.015, ~2 features)
    log.info("\n[A1] Cox-LASSO Stage1 (alpha=0.015) ...")
    p, S = oof_cox_survival(X_static, t, e, penalizer=0.015, l1_ratio=1.0,
                             feat_names=static_feats, eval_times=EVAL_TIMES)
    model_results.append(("Cox-LASSO Stage1\n(2 feat, Lactate+CRP)", "Cox",
                           compute_metrics(t, e, p, S, EVAL_TIMES), p))

    # A2. Cox-Ridge Stage1 (alpha=1.0, 28 features)
    log.info("[A2] Cox-Ridge Stage1 (alpha=1.0) ...")
    p, S = oof_cox_survival(X_static, t, e, penalizer=1.0, l1_ratio=0.0,
                             feat_names=static_feats, eval_times=EVAL_TIMES)
    model_results.append(("Cox-Ridge Stage1\n(28 feat)", "Cox",
                           compute_metrics(t, e, p, S, EVAL_TIMES), p))

    # A3. Trajectory-LASSO (120 traj features, alpha=0.30)
    log.info("[A3] Trajectory-LASSO (120 feat, alpha=0.30) ...")
    X_traj = df_comb[traj_feats].values.astype(np.float32)
    p, S   = oof_cox_survival(X_traj, t, e, penalizer=0.30, l1_ratio=1.0,
                               feat_names=traj_feats, eval_times=EVAL_TIMES)
    model_results.append(("Trajectory-LASSO\n(120 feat)", "Cox",
                           compute_metrics(t, e, p, S, EVAL_TIMES), p))

    # A4. Combined-Ridge (148 features, alpha=1.0)
    log.info("[A4] Combined-Ridge (148 feat, alpha=1.0) ...")
    p_comb = phase1a["risk_combined"].values
    S_comb = None  # use separate OOF survival functions
    p, S   = oof_cox_survival(X_comb, t, e, penalizer=1.0, l1_ratio=0.0,
                               feat_names=all_feats, eval_times=EVAL_TIMES)
    model_results.append(("Combined-Ridge\n(148 feat)", "Cox",
                           compute_metrics(t, e, p, S, EVAL_TIMES), p))

    # A5. TV-Cox Ridge (28 time-varying, alpha=0.05, with standardization)
    log.info("[A5] TV-Cox Ridge (alpha=0.05, standardized) ...")
    p, S = oof_tvcox_survival(dyn, pat_df, static_feats, penalizer=0.05,
                               eval_times=EVAL_TIMES)
    model_results.append(("TV-Cox Ridge\n(28 time-varying)", "Cox",
                           compute_metrics(t, e, p, S, EVAL_TIMES), p))

    # ── GROUP B: ML models ────────────────────────────────────────────────────

    # B1. LightGBM-Cox (num_leaves=31, n_rounds=100)
    log.info("\n[B1] LightGBM-Cox (leaves=31, rounds=100) ...")
    lgbm_params = {"boosting_type": "gbdt", "num_leaves": 31, "learning_rate": 0.05,
                   "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 5,
                   "min_child_samples": 10, "verbose": -1, "seed": SEED}
    p, S = oof_lgbm_cox_survival(X_comb, t, e, lgbm_params, n_rounds=100,
                                   eval_times=EVAL_TIMES)
    model_results.append(("LightGBM-Cox\n(148 feat)", "ML",
                           compute_metrics(t, e, p, S, EVAL_TIMES), p))

    # B2. sksurv-GBM (depth=3, n_est=200)
    log.info("[B2] sksurv-GBM (depth=3, n_est=200) ...")
    p, S = oof_sksurv_gbm_survival(X_comb, t, e, n_est=200, max_depth=3,
                                    eval_times=EVAL_TIMES)
    model_results.append(("sksurv-GBM\n(148 feat)", "ML",
                           compute_metrics(t, e, p, S, EVAL_TIMES), p))

    # B3. XGBoost-Cox (depth=2, rounds=300)
    log.info("[B3] XGBoost-Cox (depth=2, rounds=300) ...")
    xgb_cox_params = {"objective": "survival:cox", "eval_metric": "cox-nloglik",
                      "tree_method": "hist", "max_depth": 2, "eta": 0.05,
                      "subsample": 0.8, "colsample_bytree": 0.7,
                      "min_child_weight": 5, "seed": SEED, "verbosity": 0}
    p, S = oof_xgb_cox_survival(X_comb, t, e, xgb_cox_params, n_rounds=300,
                                  eval_times=EVAL_TIMES)
    model_results.append(("XGBoost-Cox\n(148 feat)", "ML",
                           compute_metrics(t, e, p, S, EVAL_TIMES), p))

    # B4. XGBoost-AFT (depth=3, rounds=200, normal)
    log.info("[B4] XGBoost-AFT (depth=3, rounds=200, normal) ...")
    xgb_aft_params = {"objective": "survival:aft", "eval_metric": "aft-nloglik",
                      "aft_loss_distribution": "normal",
                      "aft_loss_distribution_scale": 1.0,
                      "tree_method": "hist", "max_depth": 3, "eta": 0.05,
                      "subsample": 0.8, "colsample_bytree": 0.7,
                      "min_child_weight": 5, "seed": SEED, "verbosity": 0}
    p, S = oof_xgb_aft_survival(X_comb, t, e, xgb_aft_params, n_rounds=200,
                                  eval_times=EVAL_TIMES)
    model_results.append(("XGBoost-AFT\n(148 feat)", "ML",
                           compute_metrics(t, e, p, S, EVAL_TIMES), p))

    # B5. Ensemble Rank-Avg (top-3: AFT + Cox + GBM)
    log.info("[B5] Ensemble Rank-Avg (top-3) ...")
    # Use the aligned OOF predictions from Phase 1a
    from scipy.stats import rankdata as _rank
    def rank_avg(*arrays):
        ranks = np.stack([_rank(a) / len(a) for a in arrays], axis=1)
        return ranks.mean(axis=1)

    xgb_cox_oof  = phase1a["risk_xgb_cox"].values
    xgb_aft_oof  = phase1a["risk_xgb_aft"].values
    sksurv_oof   = phase1a["risk_sksurv_gbm"].values
    ens_preds    = rank_avg(xgb_aft_oof, xgb_cox_oof, sksurv_oof)
    log.info("  Computing OOF survival functions for Ensemble via Cox calibration ...")
    ens_S        = _oof_cox_calibrate(ens_preds, t, e, EVAL_TIMES)
    model_results.append(("Ensemble\nRank-Avg (top-3)", "Ensemble",
                           compute_metrics(t, e, ens_preds, ens_S, EVAL_TIMES), ens_preds))

    # ── GROUP C: Phase 2 DL models ────────────────────────────────────────────

    # C1. LSTM-Cox (raw 100h sequences, hidden=64, layers=2)
    log.info("\n[C1] LSTM-Cox (seq, hidden=64) ...")
    phase2a   = pd.read_parquet(DATA / "CNUH_phase2a_oof_scores.parquet")
    lstm_preds = phase2a["risk_lstm_cox"].values
    lstm_S     = _oof_cox_calibrate(lstm_preds, t, e, EVAL_TIMES)
    model_results.append(("LSTM-Cox\n(seq, hidden=64)", "DL",
                           compute_metrics(t, e, lstm_preds, lstm_S, EVAL_TIMES), lstm_preds))

    # C2. GRU-Cox (raw 100h sequences, hidden=64, layers=2)
    log.info("[C2] GRU-Cox (seq, hidden=64) ...")
    gru_preds = phase2a["risk_gru_cox"].values
    gru_S     = _oof_cox_calibrate(gru_preds, t, e, EVAL_TIMES)
    model_results.append(("GRU-Cox\n(seq, hidden=64)", "DL",
                           compute_metrics(t, e, gru_preds, gru_S, EVAL_TIMES), gru_preds))

    # C3. Dynamic-DeepHit (GRU + discrete hazard, K=50 bins)
    log.info("[C3] Dynamic-DeepHit (K=50 bins) ...")
    phase2b    = pd.read_parquet(DATA / "CNUH_phase2b_oof_scores.parquet")
    dh_preds   = phase2b["risk_deephit"].values
    dh_S       = _oof_cox_calibrate(dh_preds, t, e, EVAL_TIMES)
    model_results.append(("Dynamic-DeepHit\n(K=50 bins)", "DL",
                           compute_metrics(t, e, dh_preds, dh_S, EVAL_TIMES), dh_preds))

    # ── GROUP D: Phase 3 Novel DL architectures ───────────────────────────────

    # D1. TDSN v1 — Temporal Decomposition Survival Network (3 branches)
    log.info("\n[D1] TDSN v1 (3-branch: Baseline/Deviation/Trend) ...")
    phase3a    = pd.read_parquet(DATA / "CNUH_phase3a_oof_scores.parquet")
    tdsn_preds = phase3a["risk_tdsn"].values
    tdsn_S     = _oof_cox_calibrate(tdsn_preds, t, e, EVAL_TIMES)
    model_results.append(("TDSN v1\n(3-branch decomp)", "DL-Novel",
                           compute_metrics(t, e, tdsn_preds, tdsn_S, EVAL_TIMES), tdsn_preds))

    # D2. FTCA — Feature-Time Cross-Attention Survival
    log.info("[D2] FTCA (Feature-Time Cross-Attention) ...")
    phase3b    = pd.read_parquet(DATA / "CNUH_phase3b_oof_scores.parquet")
    ftca_preds = phase3b["risk_ftca"].values
    ftca_S     = _oof_cox_calibrate(ftca_preds, t, e, EVAL_TIMES)
    model_results.append(("FTCA\n(feat-time cross-attn)", "DL-Novel",
                           compute_metrics(t, e, ftca_preds, ftca_S, EVAL_TIMES), ftca_preds))

    # ── Dense tdAUC at 8-hour intervals (for figure — no retraining) ──────────
    log.info("\n── Computing dense tdAUC at 8h intervals for figure ─────────────")
    FIGURE_EVAL_TIMES = np.arange(24, 73, 8)          # [24,32,40,48,56,64,72]
    y_struct = np.array([(bool(e[i]), float(t[i])) for i in range(len(t))],
                        dtype=[("event", bool), ("time", float)])
    ev_times = t[e == 1]
    min_ev, max_ev = float(ev_times.min()), float(ev_times.max())
    valid_fig_times = FIGURE_EVAL_TIMES[
        (FIGURE_EVAL_TIMES > min_ev) & (FIGURE_EVAL_TIMES < max_ev)]
    log.info(f"  Valid dense eval times: {valid_fig_times.tolist()}")
    dense_tdauc: dict = {}
    for mname, _, _, mp in model_results:
        clean = mname.replace("\n", " ")
        try:
            auc_vals, _ = cumulative_dynamic_auc(
                y_struct, y_struct, mp.astype(float), valid_fig_times)
            dense_tdauc[clean] = {
                f"tdAUC_{int(vt)}h": float(auc_vals[i])
                for i, vt in enumerate(valid_fig_times)
            }
        except Exception as exc:
            log.warning(f"  Dense tdAUC failed for {clean}: {exc}")
            dense_tdauc[clean] = {}
    log.info(f"  Dense tdAUC computed for {sum(bool(v) for v in dense_tdauc.values())} models")

    # ── Build results table ───────────────────────────────────────────────────
    log.info("\n── Results table ────────────────────────────────────────────────")
    rows = []
    for name, cat, metrics, _ in model_results:
        rows.append({"Model": name.replace("\n", " "), "Category": cat, **metrics})
    results_df = pd.DataFrame(rows).sort_values("C_index", ascending=False).reset_index(drop=True)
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
    results_df["BS48_str"]  = results_df.apply(
        lambda r: _fmt(r["BS_48h"], r["BS_48h_lo"], r["BS_48h_hi"]), axis=1)
    results_df["ratio_str"] = results_df.apply(
        lambda r: _fmt(r["event_rate_ratio"], r["event_rate_ratio_lo"],
                       r["event_rate_ratio_hi"]), axis=1)

    display_cols = ["Model", "Category", "C_str", "tdAUC_str",
                    "tdAUC_24h", "tdAUC_48h", "tdAUC_72h",
                    "IBS_str", "BS48_str", "ratio_str", "logrank_p"]
    log.info("\n" + results_df[display_cols].to_string(index=False))
    results_df.to_csv(TBL_DIR / "cnuh_comprehensive_results.csv", index=False)
    log.info("\nSaved → cnuh_comprehensive_results.csv")

    # ── Figures ───────────────────────────────────────────────────────────────
    log.info("\n── Generating figures ───────────────────────────────────────────")

    # Need model names without newlines for heatmap
    res_hm = results_df.copy()
    res_hm["Model"] = res_hm["Model"].str.replace("\n", " ")
    fig_comprehensive_heatmap(res_hm)

    # tdAUC curves
    tdauc_input = [(name.replace("\n", " "), metrics, cat)
                   for name, cat, metrics, _ in model_results]
    fig_tdauc_curves(tdauc_input, EVAL_TIMES,
                     dense_tdauc=dense_tdauc,
                     figure_eval_times=valid_fig_times)

    # KM best models (top-4 by C-index)
    scores_for_km = {name.replace("\n", " "): preds for name, _, _, preds in model_results}
    fig_km_comparison(t, e, scores_for_km, top_n=4)

    # IBS comparison
    fig_ibs_comparison(res_hm)

    # ── Final summary ─────────────────────────────────────────────────────────
    log.info("\n" + "=" * 65)
    log.info("COMPREHENSIVE EVALUATION COMPLETE")
    log.info(f"  Best C-index  : {results_df.iloc[0]['Model']}  "
             f"C={results_df.iloc[0]['C_index']:.4f}")
    if not results_df["IBS"].isna().all():
        best_ibs = results_df.dropna(subset=["IBS"]).sort_values("IBS").iloc[0]
        log.info(f"  Best IBS      : {best_ibs['Model']}  IBS={best_ibs['IBS']:.4f}")
    if not results_df["mean_tdAUC"].isna().all():
        best_auc = results_df.dropna(subset=["mean_tdAUC"]).sort_values("mean_tdAUC", ascending=False).iloc[0]
        log.info(f"  Best mean tdAUC: {best_auc['Model']}  AUC={best_auc['mean_tdAUC']:.4f}")
    log.info(f"  Figures: cnuh_fig22 – cnuh_fig25  (15 models total)")
    log.info("=" * 65)


if __name__ == "__main__":
    main()
