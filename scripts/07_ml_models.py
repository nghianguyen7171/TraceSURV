"""CNUH ICU — Phase 1a: Gradient Boosting Survival Models

DL/ML Phase 1 (of 3) — Quick wins with tree-based methods on 148 features.

Models evaluated (5-fold OOF, 500-bootstrap 95% CI):
  1. XGBoost-Cox      — native survival:cox objective (partial likelihood)
  2. XGBoost-AFT      — native survival:aft objective (Weibull / log-normal)
  3. LightGBM-Cox     — custom Cox PL objective (Breslow gradient/hessian)
  4. sksurv-GBM       — GradientBoostingSurvivalAnalysis (scikit-survival)

All models use the 148-feature combined set (28 admission + 120 trajectory).
Baselines loaded from CNUH_stage2_risk_scores.parquet for comparison.

Outputs:
  data/CNUH_phase1a_oof_scores.parquet      ← OOF risk scores for Phase 1b ensemble
  analysis/tables/cnuh_phase1a_results.csv
  analysis/figures/cnuh_fig16_ml_comparison.png
  analysis/figures/cnuh_fig17_xgb_feature_importance.png
  analysis/figures/cnuh_fig18_shap_summary.png

Usage:
  python analysis/10_ml_gradient_boosting.py

DL/ML Phase Plan (noted here for reference):
  Phase 1 (this script + 11_ensemble.py): XGBoost, LightGBM, GBM, Ensemble stacking
  Phase 2 (12_dl_lstm_cox.py + 13_dynamic_deephit.py): LSTM-Cox, Dynamic-DeepHit
  Phase 3 (14_transformer_survival.py + 15_ssl_pretrain.py): Transformer attention viz,
           self-supervised pre-training on censored majority
"""

import logging
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "text.color": "black",
    "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
    "font.size": 10,
})

import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold
from sksurv.ensemble import GradientBoostingSurvivalAnalysis
from sksurv.util import Surv

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("cnuh_phase1a")

ROOT    = Path(__file__).parents[1]
DATA    = ROOT / "data"
FIG_DIR = ROOT / "analysis" / "figures"
TBL_DIR = ROOT / "analysis" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TBL_DIR.mkdir(parents=True, exist_ok=True)

SEED     = 42
N_SPLITS = 5
N_BOOT   = 500
DPI      = 300


# ── Utilities ─────────────────────────────────────────────────────────────────

def savefig(fig, name):
    p = FIG_DIR / f"{name}.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info(f"  Saved → {p.name}")


def bootstrap_ci(t, e, preds, n_boot=N_BOOT, seed=SEED):
    """Bootstrap 95% CI on concordance index (no model refit)."""
    rng = np.random.default_rng(seed)
    n   = len(t)
    cis = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if e[idx].sum() < 2:
            continue
        try:
            cis.append(concordance_index(t[idx], -preds[idx], e[idx]))
        except Exception:
            pass
    cis = np.array(cis)
    return float(np.percentile(cis, 2.5)), float(np.percentile(cis, 97.5))


def ci_summary(t, e, preds):
    """Return (c, lo, hi) from prediction arrays."""
    c       = concordance_index(t, -preds, e)
    lo, hi  = bootstrap_ci(t, e, preds)
    return c, lo, hi


# ── Cox-Ridge OOF (aligned) ───────────────────────────────────────────────────

def cox_ridge_oof_aligned(X, t, e, penalizer, feat_names):
    """
    5-fold OOF Cox-Ridge with ALIGNED predictions (stored at original row index).
    Fixes the misalignment issue in CNUH_stage2_risk_scores.parquet where
    predictions were stored in fold-order instead of patient-order.
    """
    from lifelines import CoxPHFitter
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_p = np.zeros(len(t))

    df_fit = pd.DataFrame(X, columns=feat_names)
    df_fit["os_time"]  = t
    df_fit["os_event"] = e

    for tr_idx, te_idx in skf.split(X, e):
        tr = df_fit.iloc[tr_idx].copy()
        te = df_fit.iloc[te_idx].copy()
        cph = CoxPHFitter(penalizer=penalizer, l1_ratio=0.0)
        try:
            cph.fit(tr[feat_names + ["os_time", "os_event"]],
                    duration_col="os_time", event_col="os_event",
                    fit_options={"max_steps": 500})
            preds = cph.predict_log_partial_hazard(te[feat_names]).values
        except Exception:
            preds = np.zeros(len(te_idx))
        oof_p[te_idx] = preds  # store at original indices — aligned

    return oof_p


# ── Data loading ───────────────────────────────────────────────────────────────

def load_data():
    static = pd.read_parquet(DATA / "CNUH_survival_static.parquet")
    traj   = pd.read_parquet(DATA / "CNUH_trajectory_features.parquet")

    # Align by patient
    assert (static["Patient"].values == traj["Patient"].values).all(), \
        "Patient mismatch between static and trajectory files"

    static_feats = [c for c in static.columns if c not in ("Patient", "os_time", "os_event")]
    traj_feats   = [c for c in traj.columns   if c not in ("Patient", "os_time", "os_event")]
    all_feats    = static_feats + traj_feats

    # Build combined DataFrame
    df = traj[["Patient", "os_time", "os_event"] + traj_feats].copy()
    for f in static_feats:
        df[f] = static[f].values
    df = df[["Patient", "os_time", "os_event"] + all_feats]

    # Fill NaN (should be none, but safety)
    df[all_feats] = df[all_feats].fillna(0)

    X  = df[all_feats].values.astype(np.float32)
    t  = df["os_time"].values.astype(np.float64)
    e  = df["os_event"].values.astype(np.int32)
    patients = df["Patient"].values

    log.info(f"Data: {X.shape}  |  Events: {e.sum()}  |  EPV: {e.sum()/X.shape[1]:.3f}")
    return X, t, e, patients, all_feats, df


# ── LightGBM custom Cox objective ────────────────────────────────────────────

def cox_lgbm_objective(preds, train_data):
    """
    Custom LightGBM objective: Cox partial likelihood (Breslow approximation).

    Minimize -log PL(β):
      grad_k = -δ_k + exp(f_k) * W_k
      hess_k = exp(f_k) * W_k      (positive-definite approximation)

    where W_k = sum_{i: δ_i=1, t_i <= t_k} 1/R_i
          R_i = sum_{j: t_j >= t_i} exp(f_j)   (risk set sum)
    """
    labels = train_data.get_label()
    event  = (labels > 0).astype(np.float64)
    time   = np.abs(labels)
    n      = len(preds)

    # Numerical stability
    p = preds.astype(np.float64)
    p -= p.max()
    exp_p = np.exp(p)

    # Sort ascending time → risk set for obs i = all j with t_j >= t_i
    order    = np.argsort(time)
    t_s      = time[order]
    e_s      = event[order]
    exp_s    = exp_p[order]

    # Reverse cumsum: R[i] = sum_{j: j >= i} exp(f_j) (ascending sort, so j>=i means t_j>=t_i)
    R = np.cumsum(exp_s[::-1])[::-1]
    R = np.maximum(R, 1e-10)

    # W[k] = cumulative sum of 1/R_i for event obs i with i <= k
    inv_R_events = np.where(e_s == 1, 1.0 / R, 0.0)
    W = np.cumsum(inv_R_events)

    grad_s = -e_s + exp_s * W
    hess_s = np.maximum(exp_s * W, 1e-4)

    inv_order = np.argsort(order)
    return grad_s[inv_order], hess_s[inv_order]


def cox_lgbm_eval(preds, train_data):
    """Negative log partial likelihood for LightGBM eval metric."""
    labels = train_data.get_label()
    event  = (labels > 0).astype(np.float64)
    time   = np.abs(labels)

    p = preds.astype(np.float64)
    p -= p.max()
    exp_p = np.exp(p)

    order = np.argsort(time)
    e_s   = event[order]
    exp_s = exp_p[order]
    p_s   = p[order]

    R = np.cumsum(exp_s[::-1])[::-1]
    R = np.maximum(R, 1e-10)

    nlogpl = -np.sum(e_s * (p_s - np.log(R)))
    return "cox_nlogpl", float(nlogpl), False  # False = lower is better


# ── XGBoost-Cox OOF ───────────────────────────────────────────────────────────

def xgb_cox_oof(X, t, e, params, n_rounds):
    """5-fold OOF XGBoost-Cox — returns (t, e, aligned_preds)."""
    skf  = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_p = np.zeros(len(t))

    for tr_idx, te_idx in skf.split(X, e):
        X_tr, X_te = X[tr_idx], X[te_idx]
        t_tr, e_tr = t[tr_idx], e[tr_idx]

        y_tr   = np.where(e_tr == 1, t_tr, -t_tr)
        dtrain = xgb.DMatrix(X_tr, label=y_tr)
        dtest  = xgb.DMatrix(X_te)
        model  = xgb.train(params, dtrain, num_boost_round=n_rounds,
                           verbose_eval=False,
                           evals=[(dtrain, "train")], callbacks=[])
        oof_p[te_idx] = model.predict(dtest)  # aligned at original indices

    return t, e, oof_p


def tune_xgb_cox(X, t, e, param_grid, label="XGBoost-Cox"):
    """Grid search over n_rounds and max_depth for XGBoost-Cox."""
    log.info(f"  Tuning {label} ...")
    best_c, best_params, best_rounds, best_preds = -1, None, None, None

    for depth in param_grid["max_depth"]:
        for n_rounds in param_grid["n_rounds"]:
            params = {
                "objective":       "survival:cox",
                "eval_metric":     "cox-nloglik",
                "tree_method":     "hist",
                "max_depth":       depth,
                "eta":             0.05,
                "subsample":       0.8,
                "colsample_bytree": 0.7,
                "min_child_weight": 5,
                "seed":            SEED,
                "verbosity":       0,
            }
            try:
                oof_t, oof_e, oof_p = xgb_cox_oof(X, t, e, params, n_rounds)
                c = concordance_index(oof_t, -oof_p, oof_e)
                log.info(f"    depth={depth}  n_rounds={n_rounds}  OOF C={c:.4f}")
                if c > best_c:
                    best_c, best_params, best_rounds, best_preds = \
                        c, params, n_rounds, (oof_t, oof_e, oof_p)
            except Exception as ex:
                log.warning(f"    Failed (depth={depth}, rounds={n_rounds}): {ex}")

    log.info(f"  Best {label}: C={best_c:.4f}  depth={best_params['max_depth']}  rounds={best_rounds}")
    return best_params, best_rounds, best_preds


# ── XGBoost-AFT OOF ───────────────────────────────────────────────────────────

def xgb_aft_oof(X, t, e, params, n_rounds):
    """5-fold OOF XGBoost-AFT — returns (t, e, aligned_preds as risk scores)."""
    skf   = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_p = np.zeros(len(t))

    for tr_idx, te_idx in skf.split(X, e):
        X_tr, X_te = X[tr_idx], X[te_idx]
        t_tr, e_tr = t[tr_idx], e[tr_idx]

        lower  = t_tr.copy()
        upper  = np.where(e_tr == 1, t_tr, np.inf)
        dtrain = xgb.DMatrix(X_tr)
        dtrain.set_float_info("label_lower_bound", lower)
        dtrain.set_float_info("label_upper_bound", upper)
        dtest  = xgb.DMatrix(X_te)
        model  = xgb.train(params, dtrain, num_boost_round=n_rounds,
                           verbose_eval=False,
                           evals=[(dtrain, "train")], callbacks=[])
        # AFT predicts log(time); negate → risk score (higher = shorter survival)
        oof_p[te_idx] = -model.predict(dtest)

    return t, e, oof_p


def tune_xgb_aft(X, t, e, param_grid):
    """Grid search for XGBoost-AFT."""
    log.info("  Tuning XGBoost-AFT ...")
    best_c, best_params, best_rounds, best_preds = -1, None, None, None

    for dist in param_grid["distribution"]:
        for depth in param_grid["max_depth"]:
            for n_rounds in param_grid["n_rounds"]:
                params = {
                    "objective":                  "survival:aft",
                    "eval_metric":                "aft-nloglik",
                    "aft_loss_distribution":      dist,
                    "aft_loss_distribution_scale": 1.0,
                    "tree_method":                "hist",
                    "max_depth":                  depth,
                    "eta":                        0.05,
                    "subsample":                  0.8,
                    "colsample_bytree":           0.7,
                    "min_child_weight":           5,
                    "seed":                       SEED,
                    "verbosity":                  0,
                }
                try:
                    oof_t, oof_e, oof_p = xgb_aft_oof(X, t, e, params, n_rounds)
                    # oof_p already negated in xgb_aft_oof → higher = higher risk
                    c = concordance_index(oof_t, -oof_p, oof_e)
                    log.info(f"    dist={dist}  depth={depth}  n_rounds={n_rounds}  OOF C={c:.4f}")
                    if c > best_c:
                        best_c, best_params, best_rounds = c, params, n_rounds
                        best_preds = (oof_t, oof_e, oof_p)
                except Exception as ex:
                    log.warning(f"    Failed ({dist}, depth={depth}, rounds={n_rounds}): {ex}")

    log.info(f"  Best XGBoost-AFT: C={best_c:.4f}  dist={best_params['aft_loss_distribution']}  rounds={best_rounds}")
    return best_params, best_rounds, best_preds


# ── LightGBM-Cox OOF ──────────────────────────────────────────────────────────

def lgbm_cox_oof(X, t, e, lgbm_params, n_rounds):
    """5-fold OOF LightGBM-Cox — aligned predictions.
    LightGBM 4.x: custom objective passed via params['objective'] (not fobj kwarg).
    """
    skf   = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_p = np.zeros(len(t))

    for tr_idx, te_idx in skf.split(X, e):
        X_tr, X_te = X[tr_idx], X[te_idx]
        t_tr, e_tr = t[tr_idx], e[tr_idx]

        y_tr = np.where(e_tr == 1, t_tr, -t_tr).astype(np.float32)

        fold_params = dict(lgbm_params)
        fold_params["objective"] = cox_lgbm_objective  # LightGBM 4.x API

        dtrain = lgb.Dataset(X_tr, label=y_tr, free_raw_data=False)
        model  = lgb.train(
            fold_params,
            dtrain,
            num_boost_round=n_rounds,
            feval=cox_lgbm_eval,
            valid_sets=[dtrain],
            callbacks=[lgb.log_evaluation(period=-1)],
        )
        oof_p[te_idx] = model.predict(X_te, raw_score=True)

    return t, e, oof_p


def tune_lgbm_cox(X, t, e, param_grid):
    """Grid search for LightGBM-Cox."""
    log.info("  Tuning LightGBM-Cox ...")
    best_c, best_params, best_rounds, best_preds = -1, None, None, None

    for num_leaves in param_grid["num_leaves"]:
        for n_rounds in param_grid["n_rounds"]:
            params = {
                "boosting_type":    "gbdt",
                "num_leaves":       num_leaves,
                "learning_rate":    0.05,
                "feature_fraction": 0.7,
                "bagging_fraction": 0.8,
                "bagging_freq":     5,
                "min_child_samples": 10,
                "verbose":          -1,
                "seed":             SEED,
            }
            try:
                oof_t, oof_e, oof_p = lgbm_cox_oof(X, t, e, params, n_rounds)
                c = concordance_index(oof_t, -oof_p, oof_e)
                log.info(f"    num_leaves={num_leaves}  n_rounds={n_rounds}  OOF C={c:.4f}")
                if c > best_c:
                    best_c, best_params, best_rounds, best_preds = \
                        c, params, n_rounds, (oof_t, oof_e, oof_p)
            except Exception as ex:
                log.warning(f"    Failed (leaves={num_leaves}, rounds={n_rounds}): {ex}")

    log.info(f"  Best LightGBM-Cox: C={best_c:.4f}  num_leaves={best_params['num_leaves']}  rounds={best_rounds}")
    return best_params, best_rounds, best_preds


# ── sksurv GradientBoosting OOF ───────────────────────────────────────────────

def sksurv_gbm_oof(X, t, e, n_est, max_depth, learning_rate):
    """5-fold OOF sksurv GradientBoostingSurvivalAnalysis — aligned predictions."""
    skf   = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_p = np.zeros(len(t))
    y     = Surv.from_arrays(event=e.astype(bool), time=t)

    for tr_idx, te_idx in skf.split(X, e):
        model = GradientBoostingSurvivalAnalysis(
            n_estimators=n_est,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=0.8,
            min_samples_leaf=5,
            random_state=SEED,
        )
        model.fit(X[tr_idx], y[tr_idx])
        oof_p[te_idx] = model.predict(X[te_idx])

    return t, e, oof_p


def tune_sksurv_gbm(X, t, e, param_grid):
    """Grid search for sksurv GBM."""
    log.info("  Tuning sksurv-GBM ...")
    best_c, best_params, best_preds = -1, None, None

    for depth in param_grid["max_depth"]:
        for n_est in param_grid["n_estimators"]:
            try:
                oof_t, oof_e, oof_p = sksurv_gbm_oof(X, t, e, n_est, depth, 0.05)
                c = concordance_index(oof_t, -oof_p, oof_e)
                log.info(f"    depth={depth}  n_est={n_est}  OOF C={c:.4f}")
                if c > best_c:
                    best_c  = c
                    best_params = {"max_depth": depth, "n_estimators": n_est}
                    best_preds = (oof_t, oof_e, oof_p)
            except Exception as ex:
                log.warning(f"    Failed (depth={depth}, n_est={n_est}): {ex}")

    log.info(f"  Best sksurv-GBM: C={best_c:.4f}  {best_params}")
    return best_params, best_preds


# ── Feature importance (XGBoost full-data fit) ────────────────────────────────

def fit_xgb_full(X, t, e, params, n_rounds, feat_names):
    """Fit XGBoost-Cox on full data; return model + feature importance df."""
    y = np.where(e == 1, t, -t)
    dtrain = xgb.DMatrix(X, label=y, feature_names=feat_names)
    model  = xgb.train(params, dtrain, num_boost_round=n_rounds,
                       verbose_eval=False,
                       evals=[(dtrain, "train")], callbacks=[])
    imp = model.get_score(importance_type="gain")
    imp_df = pd.DataFrame({"feature": list(imp.keys()),
                            "importance": list(imp.values())})
    imp_df = imp_df.sort_values("importance", ascending=False).reset_index(drop=True)
    return model, imp_df


# ── SHAP analysis ─────────────────────────────────────────────────────────────

def shap_analysis(model, X, feat_names, top_n=20):
    """Compute SHAP values using XGBoost built-in explainer."""
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        X_df = pd.DataFrame(X, columns=feat_names)
        shap_values = explainer.shap_values(X_df)
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        shap_df = pd.DataFrame({
            "feature": feat_names,
            "mean_abs_shap": mean_abs_shap,
        }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        return shap_values, shap_df
    except Exception as ex:
        log.warning(f"SHAP failed: {ex}")
        return None, None


# ── Figures ───────────────────────────────────────────────────────────────────

def fig_model_comparison(results_df):
    """Horizontal bar chart comparing all models + baselines."""
    df = results_df.sort_values("C_index", ascending=True).reset_index(drop=True)

    colors = []
    for cat in df["Category"]:
        if cat == "Baseline-Cox":
            colors.append("#4878CF")
        elif cat == "XGBoost":
            colors.append("#D65F5F")
        elif cat == "LightGBM":
            colors.append("#E07B39")
        else:
            colors.append("#6ACC65")

    fig, ax = plt.subplots(figsize=(10, 7))
    y_pos = np.arange(len(df))
    bars  = ax.barh(y_pos, df["C_index"], color=colors, height=0.6, alpha=0.85)
    ax.errorbar(df["C_index"], y_pos,
                xerr=[df["C_index"] - df["CI_lo"], df["CI_hi"] - df["C_index"]],
                fmt="none", color="black", capsize=4, linewidth=1.2)

    # Value labels
    for bar, (_, row) in zip(bars, df.iterrows()):
        ax.text(row["C_index"] + 0.002, bar.get_y() + bar.get_height() / 2,
                f'{row["C_index"]:.3f}', va="center", ha="left", fontsize=8.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["Model"], fontsize=9)
    ax.set_xlabel("Out-of-Fold C-index (5-fold CV)", fontsize=11)
    ax.set_title("CNUH ICU — Phase 1a: Gradient Boosting vs Cox Baselines\n"
                 "(148 features: 28 admission + 120 trajectory; N=871, 41 events)",
                 fontsize=11, pad=12)
    ax.set_xlim(0.5, min(1.0, df["C_index"].max() + 0.05))
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.6, label="Chance")

    # Add legend for categories
    from matplotlib.patches import Patch
    legend_items = [
        Patch(facecolor="#4878CF", label="Cox Baselines"),
        Patch(facecolor="#D65F5F", label="XGBoost"),
        Patch(facecolor="#E07B39", label="LightGBM"),
        Patch(facecolor="#6ACC65", label="sksurv GBM"),
    ]
    ax.legend(handles=legend_items, loc="lower right", fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    savefig(fig, "cnuh_fig16_ml_comparison")


def fig_feature_importance(imp_df, top_n=25, title="XGBoost-Cox Feature Importance (Gain)"):
    """Horizontal bar chart of top feature importances."""
    top = imp_df.head(top_n).copy()
    top["source"] = top["feature"].apply(
        lambda f: "Admission" if not any(
            f.endswith(s) for s in ["_mean","_std","_min","_max","_last","_delta",
                                     "_slope","_mean_first24","_mean_last24",
                                     "_late_minus_early","_prop_abnormal"]
        ) and "_prop_" not in f else "Trajectory"
    )
    colors = ["#D65F5F" if s == "Trajectory" else "#4878CF" for s in top["source"]]

    fig, ax = plt.subplots(figsize=(10, 8))
    y_pos = np.arange(len(top))
    ax.barh(y_pos, top["importance"][::-1], color=colors[::-1], height=0.65, alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top["feature"].values[::-1], fontsize=8.5)
    ax.set_xlabel("Mean Gain", fontsize=11)
    ax.set_title(title, fontsize=11, pad=10)

    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#D65F5F", label="Trajectory"),
                        Patch(facecolor="#4878CF", label="Admission")],
              fontsize=9, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    savefig(fig, "cnuh_fig17_xgb_feature_importance")


def fig_shap_summary(shap_values, X, feat_names, top_n=20):
    """SHAP beeswarm summary plot."""
    try:
        import shap
        mean_abs = np.abs(shap_values).mean(axis=0)
        top_idx  = np.argsort(mean_abs)[::-1][:top_n]
        X_top    = pd.DataFrame(X[:, top_idx],
                                columns=[feat_names[i] for i in top_idx])
        sv_top   = shap_values[:, top_idx]

        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(sv_top, X_top, show=False, plot_type="dot",
                          color_bar=True, max_display=top_n)
        plt.title("SHAP Summary — XGBoost-Cox (Top 20 Features)", fontsize=11, pad=10)
        savefig(plt.gcf(), "cnuh_fig18_shap_summary")
    except Exception as ex:
        log.warning(f"SHAP summary plot failed: {ex}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 60)
    log.info("CNUH Phase 1a — Gradient Boosting Survival Models")
    log.info("=" * 60)

    # ── Load data ──────────────────────────────────────────────────────────────
    X, t, e, patients, feat_names, df = load_data()

    # ── Cox baselines: recompute aligned OOF predictions ─────────────────────
    # Note: CNUH_stage2_risk_scores.parquet stores preds in FOLD-ORDER (not
    # patient-order), making concordance_index invalid when loaded externally.
    # We recompute aligned predictions here (stored at original row indices).
    log.info("\n── Computing Cox-Ridge baselines (aligned OOF) ──────────────────")
    static = pd.read_parquet(DATA / "CNUH_survival_static.parquet")
    static_feats = [c for c in static.columns if c not in ("Patient", "os_time", "os_event")]
    X_static = static[static_feats].fillna(0).values.astype(np.float32)

    # Stage 1 Cox-Ridge (28 admission features, best alpha=1.0 from 05_static_cox.py)
    log.info("  Stage 1 Cox-Ridge (28 feat, alpha=1.0) ...")
    p_stage1 = cox_ridge_oof_aligned(X_static, t, e, penalizer=1.0, feat_names=static_feats)
    c_s1, lo_s1, hi_s1 = ci_summary(t, e, p_stage1)
    log.info(f"  Cox-Ridge (Stage 1): C={c_s1:.4f} [{lo_s1:.4f}–{hi_s1:.4f}]")

    # Combined Ridge (148 features, best alpha=1.0 from 07_ocg_cox.py)
    log.info("  Combined-Ridge (148 feat, alpha=1.0) ...")
    p_combined = cox_ridge_oof_aligned(X, t, e, penalizer=1.0, feat_names=feat_names)
    c_comb, lo_comb, hi_comb = ci_summary(t, e, p_combined)
    log.info(f"  Combined-Ridge (148 feat): C={c_comb:.4f} [{lo_comb:.4f}–{hi_comb:.4f}]")

    baselines = {
        "Cox-Ridge (Stage 1, 28 feat)": {
            "C_index": c_s1, "CI_lo": lo_s1, "CI_hi": hi_s1,
            "Category": "Baseline-Cox", "n_features": 28, "oof_preds": p_stage1},
        "Combined-Ridge (148 feat)": {
            "C_index": c_comb, "CI_lo": lo_comb, "CI_hi": hi_comb,
            "Category": "Baseline-Cox", "n_features": 148, "oof_preds": p_combined},
    }

    # ── XGBoost-Cox ───────────────────────────────────────────────────────────
    log.info("\n── XGBoost-Cox ──────────────────────────────────────────────────")
    xgb_cox_grid = {
        "max_depth": [2, 3, 4],
        "n_rounds":  [100, 200, 300],
    }
    xgb_cox_params, xgb_cox_rounds, xgb_cox_preds = tune_xgb_cox(X, t, e, xgb_cox_grid)
    c_xgbc, lo_xgbc, hi_xgbc = ci_summary(*xgb_cox_preds)
    log.info(f"XGBoost-Cox  OOF C={c_xgbc:.4f} [{lo_xgbc:.4f}–{hi_xgbc:.4f}]")

    # ── XGBoost-AFT ───────────────────────────────────────────────────────────
    log.info("\n── XGBoost-AFT ──────────────────────────────────────────────────")
    xgb_aft_grid = {
        "distribution": ["normal", "logistic"],
        "max_depth":    [2, 3],
        "n_rounds":     [100, 200],
    }
    xgb_aft_params, xgb_aft_rounds, xgb_aft_preds = tune_xgb_aft(X, t, e, xgb_aft_grid)
    c_xgba, lo_xgba, hi_xgba = ci_summary(*xgb_aft_preds)
    log.info(f"XGBoost-AFT  OOF C={c_xgba:.4f} [{lo_xgba:.4f}–{hi_xgba:.4f}]")

    # ── LightGBM-Cox ──────────────────────────────────────────────────────────
    log.info("\n── LightGBM-Cox (custom Cox PL objective) ───────────────────────")
    lgbm_grid = {
        "num_leaves": [15, 31, 63],
        "n_rounds":   [100, 200, 300],
    }
    lgbm_params, lgbm_rounds, lgbm_preds = tune_lgbm_cox(X, t, e, lgbm_grid)
    c_lgbm, lo_lgbm, hi_lgbm = ci_summary(*lgbm_preds)
    log.info(f"LightGBM-Cox OOF C={c_lgbm:.4f} [{lo_lgbm:.4f}–{hi_lgbm:.4f}]")

    # ── sksurv GBM ────────────────────────────────────────────────────────────
    log.info("\n── sksurv GradientBoostingSurvivalAnalysis ──────────────────────")
    sksurv_grid = {
        "max_depth":    [2, 3],
        "n_estimators": [100, 200],
    }
    sksurv_params, sksurv_preds = tune_sksurv_gbm(X, t, e, sksurv_grid)
    c_skgbm, lo_skgbm, hi_skgbm = ci_summary(*sksurv_preds)
    log.info(f"sksurv-GBM   OOF C={c_skgbm:.4f} [{lo_skgbm:.4f}–{hi_skgbm:.4f}]")

    # ── Build results table ───────────────────────────────────────────────────
    log.info("\n── Results Summary ──────────────────────────────────────────────")
    new_models = {
        "XGBoost-Cox (148 feat)":     {"C_index": c_xgbc, "CI_lo": lo_xgbc, "CI_hi": hi_xgbc,
                                        "Category": "XGBoost",   "n_features": 148},
        "XGBoost-AFT (148 feat)":     {"C_index": c_xgba, "CI_lo": lo_xgba, "CI_hi": hi_xgba,
                                        "Category": "XGBoost",   "n_features": 148},
        "LightGBM-Cox (148 feat)":    {"C_index": c_lgbm, "CI_lo": lo_lgbm, "CI_hi": hi_lgbm,
                                        "Category": "LightGBM",  "n_features": 148},
        "sksurv-GBM (148 feat)":      {"C_index": c_skgbm, "CI_lo": lo_skgbm, "CI_hi": hi_skgbm,
                                        "Category": "sksurv-GBM","n_features": 148},
    }
    # Strip oof_preds from baselines before building results table
    baselines_clean = {k: {kk: vv for kk, vv in v.items() if kk != "oof_preds"}
                       for k, v in baselines.items()}
    all_models = {**baselines_clean, **new_models}
    results_df = pd.DataFrame([
        {"Model": k, **v} for k, v in all_models.items()
    ]).sort_values("C_index", ascending=False).reset_index(drop=True)

    # Add CI string
    results_df["CI_str"] = results_df.apply(
        lambda r: f"[{r.CI_lo:.3f}–{r.CI_hi:.3f}]", axis=1)

    log.info("\n" + results_df[["Model", "C_index", "CI_str", "n_features"]].to_string(index=False))
    results_df.to_csv(TBL_DIR / "cnuh_phase1a_results.csv", index=False)
    log.info("\nSaved → cnuh_phase1a_results.csv")

    # ── Save OOF scores for Phase 1b ensemble ────────────────────────────────
    oof_scores = pd.DataFrame({
        "Patient":        patients,
        "os_time":        t,
        "os_event":       e,
        "risk_stage1":    baselines["Cox-Ridge (Stage 1, 28 feat)"]["oof_preds"],
        "risk_combined":  baselines["Combined-Ridge (148 feat)"]["oof_preds"],
        "risk_xgb_cox":   xgb_cox_preds[2],
        "risk_xgb_aft":   xgb_aft_preds[2],
        "risk_lgbm_cox":  lgbm_preds[2],
        "risk_sksurv_gbm": sksurv_preds[2],
    })
    oof_scores.to_parquet(DATA / "CNUH_phase1a_oof_scores.parquet", index=False)
    log.info("Saved → CNUH_phase1a_oof_scores.parquet")

    # ── Figures ───────────────────────────────────────────────────────────────
    log.info("\n── Generating figures ───────────────────────────────────────────")

    # Fig 16: Model comparison
    fig_model_comparison(results_df)

    # Fig 17: XGBoost-Cox feature importance (full-data fit)
    log.info("  Fitting XGBoost-Cox on full data for feature importance ...")
    feat_names_clean = [f.replace("[", "").replace("]", "").replace("<", "lt")
                        for f in feat_names]  # XGBoost doesn't allow brackets
    xgb_full_model, imp_df = fit_xgb_full(X, t, e, xgb_cox_params, xgb_cox_rounds,
                                            feat_names_clean)
    fig_feature_importance(imp_df, top_n=25)

    # Fig 18: SHAP summary
    shap_values, shap_df = shap_analysis(xgb_full_model, X, feat_names_clean, top_n=20)
    if shap_values is not None:
        fig_shap_summary(shap_values, X, feat_names_clean, top_n=20)
        shap_df.to_csv(TBL_DIR / "cnuh_phase1a_shap.csv", index=False)
        log.info("  Saved → cnuh_phase1a_shap.csv")

    # ── Final summary ─────────────────────────────────────────────────────────
    best_new = results_df[results_df["Category"] != "Baseline-Cox"].iloc[0]
    best_base = results_df[results_df["Category"] == "Baseline-Cox"].iloc[0]
    log.info("\n" + "=" * 60)
    log.info("PHASE 1a COMPLETE")
    log.info(f"  Best new model : {best_new['Model']} — C={best_new['C_index']:.4f}")
    log.info(f"  Best baseline  : {best_base['Model']} — C={best_base['C_index']:.4f}")
    delta = best_new["C_index"] - best_base["C_index"]
    log.info(f"  Delta vs best baseline: {delta:+.4f}")
    log.info(f"  OOF scores saved for ensemble → CNUH_phase1a_oof_scores.parquet")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
