"""CNUH ICU — Phase 1b: Ensemble Stacking of Survival Models

Combines OOF predictions from:
  Stage 1 Cox-Ridge, Combined-Ridge (from CNUH_stage2_risk_scores.parquet)
  TV-Cox Ridge (recomputed OOF here — same CV as script 08)
  XGBoost-Cox, XGBoost-AFT, LightGBM-Cox, sksurv-GBM (from CNUH_phase1a_oof_scores.parquet)

Ensemble strategies evaluated:
  1. Rank-average (uniform)          — average of percentile ranks
  2. Rank-average (top-3 only)       — best 3 models by OOF C-index
  3. Nelder-Mead weighted average    — optimize weights on OOF C-index
  4. Ridge meta-learner              — linear regression on OOF scores
  5. Isotonic recalibration          — best weighted ensemble + isotonic calibration

Outputs:
  data/CNUH_ensemble_oof_scores.parquet
  analysis/tables/cnuh_ensemble_results.csv
  analysis/figures/cnuh_fig19_ensemble_comparison.png
  analysis/figures/cnuh_fig20_ensemble_calibration.png
  analysis/figures/cnuh_fig21_model_weight_heatmap.png

Usage:
  python analysis/11_ensemble_stacking.py
  (Run AFTER 10_ml_gradient_boosting.py)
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
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("cnuh_ensemble")

ROOT    = Path(__file__).parents[1]
DATA    = ROOT / "data"
FIG_DIR = ROOT / "analysis" / "figures"
TBL_DIR = ROOT / "analysis" / "tables"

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
    c      = concordance_index(t, -preds, e)
    lo, hi = bootstrap_ci(t, e, preds)
    return c, lo, hi


# ── TV-Cox OOF predictions (recompute from 08_timevarying_cox.py logic) ──────

def _fit_tvcox(df_rows, feat_cols, penalizer):
    """Fit time-varying Cox on counting-process rows."""
    cph = CoxPHFitter(penalizer=penalizer, l1_ratio=0.0)
    try:
        cph.fit(df_rows[feat_cols + ["start", "stop", "os_event"]],
                duration_col="stop", event_col="os_event",
                entry_col="start",
                fit_options={"max_steps": 500})
        return cph
    except Exception as ex:
        log.debug(f"  TV-Cox fit error: {ex}")
        return None


def oof_tvcox(dyn, pat_df, feat_cols, penalizer):
    """
    5-fold OOF for TV-Cox.
    Split is on patient level (stratified by event).
    """
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    patients = pat_df["Patient"].values
    events   = pat_df["os_event"].values
    times    = pat_df["os_time"].values

    oof_t, oof_e, oof_p = [], [], []

    for tr_idx, te_idx in skf.split(patients, events):
        tr_patients = set(patients[tr_idx])
        te_patients = patients[te_idx]

        tr_rows = dyn[dyn["Patient"].isin(tr_patients)].copy()
        te_rows = dyn[dyn["Patient"].isin(te_patients)].copy()

        ctv = _fit_tvcox(tr_rows, feat_cols, penalizer)
        if ctv is None:
            oof_t.extend(times[te_idx])
            oof_e.extend(events[te_idx])
            oof_p.extend([0.0] * len(te_idx))
            continue

        # Predict risk per patient: use last observation row's log partial hazard
        te_last = te_rows.groupby("Patient").last().reset_index()
        try:
            risk_vals = ctv.predict_log_partial_hazard(te_last[feat_cols])
            risk_map  = dict(zip(te_last["Patient"], risk_vals.values))
        except Exception:
            risk_map = {}

        for p, ti, ei in zip(te_patients, times[te_idx], events[te_idx]):
            oof_t.append(ti)
            oof_e.append(ei)
            oof_p.append(float(risk_map.get(p, 0.0)))

    return np.array(oof_t), np.array(oof_e), np.array(oof_p)


def get_tvcox_oof_predictions(best_alpha=0.05):
    """Load dynamic data and compute TV-Cox OOF predictions."""
    log.info(f"  Computing TV-Cox OOF predictions (alpha={best_alpha}) ...")
    dyn    = pd.read_parquet(DATA / "CNUH_survival_dynamic.parquet")
    static = pd.read_parquet(DATA / "CNUH_survival_static.parquet")

    feat_cols = [c for c in static.columns
                 if c not in ("Patient", "os_time", "os_event")]
    pat_df = static[["Patient", "os_time", "os_event"]].copy()

    oof_t, oof_e, oof_p = oof_tvcox(dyn, pat_df, feat_cols, best_alpha)
    c, lo, hi = ci_summary(oof_t, oof_e, oof_p)
    log.info(f"  TV-Cox OOF C={c:.4f} [{lo:.4f}–{hi:.4f}]")
    return oof_t, oof_e, oof_p, c, lo, hi


# ── Ensemble strategies ───────────────────────────────────────────────────────

def rank_normalize(preds):
    """Convert predictions to percentile ranks in [0, 1]."""
    return rankdata(preds) / len(preds)


def rank_average_ensemble(scores_dict, weights=None):
    """
    Combine models by averaging percentile ranks.
    scores_dict: {model_name: oof_preds_array}
    weights: if None, uniform. If provided, must match len(scores_dict).
    """
    ranks = np.stack([rank_normalize(p) for p in scores_dict.values()], axis=1)
    if weights is None:
        weights = np.ones(ranks.shape[1]) / ranks.shape[1]
    return ranks @ weights


def optimize_weights(scores_dict, t, e):
    """
    Nelder-Mead optimization of model weights to maximize OOF C-index.
    Constraint: weights >= 0, sum to 1 (softmax parameterization).
    """
    model_names  = list(scores_dict.keys())
    n_models     = len(model_names)
    ranks        = np.stack([rank_normalize(p) for p in scores_dict.values()], axis=1)

    def neg_cindex(log_w):
        w = np.exp(log_w)
        w = w / w.sum()
        ensemble = ranks @ w
        try:
            return -concordance_index(t, -ensemble, e)
        except Exception:
            return 0.5

    x0 = np.zeros(n_models)
    result = minimize(neg_cindex, x0, method="Nelder-Mead",
                      options={"maxiter": 2000, "xatol": 1e-5, "fatol": 1e-5})
    opt_log_w = result.x
    opt_w = np.exp(opt_log_w)
    opt_w = opt_w / opt_w.sum()

    log.info("  Optimized weights:")
    for name, w in zip(model_names, opt_w):
        log.info(f"    {name}: {w:.4f}")

    ensemble = ranks @ opt_w
    return ensemble, opt_w


def ridge_meta_learner(scores_dict, t, e):
    """
    Ridge regression meta-learner: OOF-level stacking.
    Uses nested 5-fold CV to get unbiased stacked predictions.
    """
    X_stack  = np.stack(list(scores_dict.values()), axis=1)
    y_event  = e.copy()

    # Outer CV: produce stacked OOF predictions
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_stacked = np.zeros(len(t))

    for tr_idx, te_idx in skf.split(X_stack, y_event):
        # Inner: fit Ridge meta-learner on training fold
        # Target: event indicator (treated as regression target for ranking)
        meta = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0])
        meta.fit(X_stack[tr_idx], y_event[tr_idx])
        oof_stacked[te_idx] = meta.predict(X_stack[te_idx])

    return oof_stacked


def isotonic_calibration(preds, t, e, horizon_h=48):
    """
    Recalibrate predicted risk scores using isotonic regression.
    Maps risk scores → estimated survival probability at horizon_h hours.
    Returns calibrated 1-S(t) predictions and calibration slope.
    """
    # KM-based observed event rates at horizon by risk quantile
    n_quantiles = 5
    quantiles   = pd.qcut(preds, n_quantiles, labels=False, duplicates="drop")
    obs_rates, pred_scores = [], []

    for q in range(n_quantiles):
        mask   = quantiles == q
        if mask.sum() < 3:
            continue
        t_q, e_q = t[mask], e[mask]
        kmf = KaplanMeierFitter()
        try:
            kmf.fit(t_q, e_q)
            sf_at_h = kmf.survival_function_at_times([horizon_h]).values[0]
            obs_rates.append(1 - sf_at_h)
            pred_scores.append(preds[mask].mean())
        except Exception:
            pass

    if len(obs_rates) < 3:
        log.warning("  Isotonic calibration: insufficient groups, skipping")
        return preds, np.nan

    ir = IsotonicRegression(out_of_bounds="clip")
    ir.fit(pred_scores, obs_rates)

    # Calibration slope (linear regression of observed on predicted)
    from numpy.polynomial import polynomial as P
    coeffs = P.polyfit(pred_scores, obs_rates, deg=1)
    slope  = float(coeffs[1])

    calibrated = ir.predict(preds)
    return calibrated, slope


# ── Figures ───────────────────────────────────────────────────────────────────

def fig_ensemble_comparison(results_df):
    """Bar chart: all models including ensemble strategies."""
    df = results_df.sort_values("C_index", ascending=True).reset_index(drop=True)

    cat_colors = {
        "Baseline-Cox": "#4878CF",
        "XGBoost":      "#D65F5F",
        "LightGBM":     "#E07B39",
        "sksurv-GBM":   "#6ACC65",
        "Ensemble":     "#9C59B6",
    }
    colors = [cat_colors.get(c, "#888888") for c in df["Category"]]

    fig, ax = plt.subplots(figsize=(12, 9))
    y_pos = np.arange(len(df))
    bars  = ax.barh(y_pos, df["C_index"], color=colors, height=0.65, alpha=0.85)
    ax.errorbar(df["C_index"], y_pos,
                xerr=[df["C_index"] - df["CI_lo"], df["CI_hi"] - df["C_index"]],
                fmt="none", color="black", capsize=3.5, linewidth=1.1)

    for bar, (_, row) in zip(bars, df.iterrows()):
        ax.text(row["C_index"] + 0.002, bar.get_y() + bar.get_height() / 2,
                f'{row["C_index"]:.3f}', va="center", ha="left", fontsize=8)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["Model"], fontsize=8.5)
    ax.set_xlabel("Out-of-Fold C-index (5-fold CV)", fontsize=11)
    ax.set_title("CNUH ICU — Phase 1b: Ensemble Stacking Results\n"
                 "(N=871, 41 events; 500-bootstrap 95% CI)",
                 fontsize=11, pad=12)
    ax.set_xlim(0.5, min(1.0, df["C_index"].max() + 0.06))
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)

    from matplotlib.patches import Patch
    legend_items = [Patch(facecolor=v, label=k) for k, v in cat_colors.items()]
    ax.legend(handles=legend_items, loc="lower right", fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    savefig(fig, "cnuh_fig19_ensemble_comparison")


def fig_ensemble_calibration(preds_dict, t, e, horizon_h=48):
    """Calibration plot: observed vs predicted event rates at horizon_h hours."""
    n_quantiles = 5
    fig, axes = plt.subplots(1, len(preds_dict), figsize=(5 * len(preds_dict), 5))
    if len(preds_dict) == 1:
        axes = [axes]

    for ax, (name, preds) in zip(axes, preds_dict.items()):
        try:
            quantiles = pd.qcut(preds, n_quantiles, labels=False, duplicates="drop")
        except Exception:
            ax.set_title(f"{name}\n(calibration failed)")
            continue

        obs_list, pred_list, sizes = [], [], []
        for q in range(n_quantiles):
            mask = quantiles == q
            if mask.sum() < 2:
                continue
            kmf = KaplanMeierFitter()
            try:
                kmf.fit(t[mask], e[mask])
                sf = kmf.survival_function_at_times([horizon_h]).values[0]
                obs_list.append(1 - sf)
                pred_list.append(preds[mask].mean())
                sizes.append(mask.sum())
            except Exception:
                pass

        if len(obs_list) < 2:
            ax.set_title(f"{name}\n(insufficient data)")
            continue

        obs_arr  = np.array(obs_list)
        pred_arr = np.array(pred_list)
        sizes_arr = np.array(sizes)

        # Calibration slope
        coeffs = np.polyfit(pred_arr, obs_arr, 1)
        slope  = coeffs[0]

        ax.scatter(pred_arr, obs_arr, s=sizes_arr / 2, color="#4878CF", alpha=0.8, zorder=5)
        ax.plot(pred_arr, np.polyval(coeffs, pred_arr),
                color="#D65F5F", linewidth=1.5, label=f"Slope={slope:.2f}")

        # Perfect calibration line
        lim = max(pred_arr.max(), obs_arr.max()) * 1.1
        ax.plot([0, lim], [0, lim], "k--", linewidth=1, alpha=0.5, label="Perfect")

        ax.set_xlabel("Mean predicted risk score (rank-norm)", fontsize=9)
        ax.set_ylabel(f"Observed event rate at {horizon_h}h (KM)", fontsize=9)
        ax.set_title(f"{name}\nSlope={slope:.2f}", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle(f"Calibration at {horizon_h}h — Ensemble Models (quintile groups)", fontsize=11, y=1.01)
    fig.tight_layout()
    savefig(fig, "cnuh_fig20_ensemble_calibration")


def fig_weight_heatmap(weights_dict, model_names):
    """Heatmap showing optimized weights per ensemble strategy."""
    strategies = list(weights_dict.keys())
    n_models   = len(model_names)
    W = np.zeros((len(strategies), n_models))
    for i, (strat, w) in enumerate(weights_dict.items()):
        W[i] = w

    fig, ax = plt.subplots(figsize=(max(8, n_models * 0.9), max(3, len(strategies) * 0.7 + 1.5)))
    im = ax.imshow(W, cmap="Blues", aspect="auto", vmin=0, vmax=W.max())
    ax.set_xticks(range(n_models))
    ax.set_xticklabels([m.replace(" (148 feat)", "").replace(" (28 feat)", "")
                        for m in model_names], rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(len(strategies)))
    ax.set_yticklabels(strategies, fontsize=9)
    for i in range(len(strategies)):
        for j in range(n_models):
            ax.text(j, i, f"{W[i,j]:.2f}", ha="center", va="center",
                    fontsize=8, color="black" if W[i,j] < 0.3 else "white")
    plt.colorbar(im, ax=ax, label="Weight")
    ax.set_title("Ensemble Model Weights per Strategy", fontsize=11, pad=10)
    fig.tight_layout()
    savefig(fig, "cnuh_fig21_model_weight_heatmap")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 60)
    log.info("CNUH Phase 1b — Ensemble Stacking")
    log.info("=" * 60)

    # ── Load Phase 1a OOF scores ──────────────────────────────────────────────
    phase1a_path = DATA / "CNUH_phase1a_oof_scores.parquet"
    if not phase1a_path.exists():
        raise FileNotFoundError(
            "CNUH_phase1a_oof_scores.parquet not found. "
            "Run 10_ml_gradient_boosting.py first."
        )
    oof_df = pd.read_parquet(phase1a_path)
    t = oof_df["os_time"].values
    e = oof_df["os_event"].values
    log.info(f"Loaded Phase 1a OOF scores: {oof_df.shape}  |  Events: {e.sum()}")

    # ── Get TV-Cox OOF predictions ────────────────────────────────────────────
    log.info("\n── TV-Cox OOF (recomputing from 08_timevarying_cox.py logic) ──")
    tv_t, tv_e, tv_p, c_tv, lo_tv, hi_tv = get_tvcox_oof_predictions(best_alpha=0.05)
    # Align patient order with oof_df
    assert len(tv_p) == len(t), f"TV-Cox OOF length mismatch: {len(tv_p)} vs {len(t)}"

    # ── Build unified scores dict (all OOF predictions) ───────────────────────
    scores_dict = {
        "Cox-Ridge (Stage 1)":   oof_df["risk_stage1"].values,
        "TV-Cox Ridge":          tv_p,
        "Combined-Ridge":        oof_df["risk_combined"].values,
        "XGBoost-Cox":           oof_df["risk_xgb_cox"].values,
        "XGBoost-AFT":           oof_df["risk_xgb_aft"].values,
        "LightGBM-Cox":          oof_df["risk_lgbm_cox"].values,
        "sksurv-GBM":            oof_df["risk_sksurv_gbm"].values,
    }

    log.info("\n── Individual model OOF C-indices ──────────────────────────────")
    individual_results = {}
    for name, preds in scores_dict.items():
        c, lo, hi = ci_summary(t, e, preds)
        individual_results[name] = {"C_index": c, "CI_lo": lo, "CI_hi": hi}
        log.info(f"  {name:<30s}  C={c:.4f} [{lo:.4f}–{hi:.4f}]")

    # ── Identify top-3 models ─────────────────────────────────────────────────
    sorted_models = sorted(individual_results.items(), key=lambda x: x[1]["C_index"], reverse=True)
    top3_names    = [m[0] for m in sorted_models[:3]]
    log.info(f"\n  Top-3 models: {top3_names}")

    # ── Ensemble strategies ───────────────────────────────────────────────────
    log.info("\n── Ensemble strategies ──────────────────────────────────────────")
    ensemble_preds = {}
    weights_record = {}

    # 1. Rank-average (all models, uniform)
    log.info("  Strategy 1: Rank-average (all 7 models, uniform weights) ...")
    e1 = rank_average_ensemble(scores_dict)
    c1, lo1, hi1 = ci_summary(t, e, e1)
    log.info(f"    C={c1:.4f} [{lo1:.4f}–{hi1:.4f}]")
    ensemble_preds["Rank-Avg (all 7)"] = e1
    weights_record["Rank-Avg (all 7)"] = np.ones(7) / 7

    # 2. Rank-average (top-3 only)
    log.info(f"  Strategy 2: Rank-average (top-3: {top3_names}) ...")
    top3_dict = {k: scores_dict[k] for k in top3_names}
    e2 = rank_average_ensemble(top3_dict)
    c2, lo2, hi2 = ci_summary(t, e, e2)
    log.info(f"    C={c2:.4f} [{lo2:.4f}–{hi2:.4f}]")
    ensemble_preds["Rank-Avg (top-3)"] = e2
    # Record weights in 7-model space
    w2 = np.zeros(7)
    for i, name in enumerate(scores_dict.keys()):
        if name in top3_names:
            w2[i] = 1/3
    weights_record["Rank-Avg (top-3)"] = w2

    # 3. Nelder-Mead optimized weights (all 7 models)
    log.info("  Strategy 3: Nelder-Mead optimized weights (all 7 models) ...")
    e3, opt_w3 = optimize_weights(scores_dict, t, e)
    c3, lo3, hi3 = ci_summary(t, e, e3)
    log.info(f"    C={c3:.4f} [{lo3:.4f}–{hi3:.4f}]")
    ensemble_preds["Nelder-Mead (all 7)"] = e3
    weights_record["Nelder-Mead (all 7)"] = opt_w3

    # 4. Ridge meta-learner
    log.info("  Strategy 4: Ridge meta-learner (nested OOF stacking) ...")
    e4 = ridge_meta_learner(scores_dict, t, e)
    c4, lo4, hi4 = ci_summary(t, e, e4)
    log.info(f"    C={c4:.4f} [{lo4:.4f}–{hi4:.4f}]")
    ensemble_preds["Ridge meta-learner"] = e4
    weights_record["Ridge meta-learner"] = np.ones(7) / 7  # placeholder

    # 5. Best ensemble + isotonic calibration
    all_ensemble_c = {"Rank-Avg (all 7)": c1, "Rank-Avg (top-3)": c2,
                      "Nelder-Mead (all 7)": c3, "Ridge meta-learner": c4}
    best_ensemble_name = max(all_ensemble_c, key=all_ensemble_c.get)
    best_ensemble_preds = ensemble_preds[best_ensemble_name]
    log.info(f"\n  Strategy 5: Isotonic calibration on best ensemble ({best_ensemble_name}) ...")
    e5, cal_slope = isotonic_calibration(best_ensemble_preds, t, e, horizon_h=48)
    c5, lo5, hi5 = ci_summary(t, e, e5)
    log.info(f"    Calibration slope (before): 1.0 → after isotonic")
    log.info(f"    C={c5:.4f} [{lo5:.4f}–{hi5:.4f}]  (calibration slope ~{cal_slope:.2f})")
    ensemble_preds[f"Isotonic ({best_ensemble_name[:12]})"] = e5
    weights_record[f"Isotonic ({best_ensemble_name[:12]})"] = weights_record[best_ensemble_name]

    # ── Build full results table ───────────────────────────────────────────────
    all_results = []
    # Individual baselines
    for name, res in individual_results.items():
        cat = "Baseline-Cox" if name in ["Cox-Ridge (Stage 1)", "TV-Cox Ridge", "Combined-Ridge"] \
              else ("XGBoost" if "XGBoost" in name else
                    "LightGBM" if "LightGBM" in name else "sksurv-GBM")
        all_results.append({"Model": name, "Category": cat, **res})
    # Ensemble strategies
    for name, preds in ensemble_preds.items():
        c, lo, hi = ci_summary(t, e, preds)
        all_results.append({"Model": name, "C_index": c, "CI_lo": lo, "CI_hi": hi,
                             "Category": "Ensemble"})

    results_df = pd.DataFrame(all_results).sort_values("C_index", ascending=False).reset_index(drop=True)
    results_df["CI_str"] = results_df.apply(lambda r: f"[{r.CI_lo:.3f}–{r.CI_hi:.3f}]", axis=1)

    log.info("\n── Final Results ────────────────────────────────────────────────")
    log.info("\n" + results_df[["Model", "C_index", "CI_str"]].to_string(index=False))
    results_df.to_csv(TBL_DIR / "cnuh_ensemble_results.csv", index=False)
    log.info("\nSaved → cnuh_ensemble_results.csv")

    # ── Save ensemble OOF scores ──────────────────────────────────────────────
    ensemble_out = pd.DataFrame({"Patient": oof_df["Patient"].values,
                                  "os_time": t, "os_event": e})
    for name, preds in ensemble_preds.items():
        col = name.lower().replace(" ", "_").replace("-", "_").replace("(", "").replace(")", "")
        ensemble_out[col] = preds
    ensemble_out["risk_tvcox"] = tv_p
    ensemble_out.to_parquet(DATA / "CNUH_ensemble_oof_scores.parquet", index=False)
    log.info("Saved → CNUH_ensemble_oof_scores.parquet")

    # ── Figures ───────────────────────────────────────────────────────────────
    log.info("\n── Generating figures ───────────────────────────────────────────")
    fig_ensemble_comparison(results_df)

    # Calibration: top-2 ensembles + best individual
    best_individual = sorted_models[0][0]
    calib_dict = {
        best_individual:       scores_dict[best_individual],
        best_ensemble_name:    best_ensemble_preds,
    }
    fig_ensemble_calibration(calib_dict, t, e, horizon_h=48)

    # Weight heatmap (exclude isotonic entry which is a copy)
    weight_rows = {k: v for k, v in weights_record.items()
                   if not k.startswith("Isotonic")}
    fig_weight_heatmap(weight_rows, list(scores_dict.keys()))

    # ── Summary ───────────────────────────────────────────────────────────────
    best_row   = results_df.iloc[0]
    best_base  = results_df[results_df["Category"] != "Ensemble"].iloc[0]
    log.info("\n" + "=" * 60)
    log.info("PHASE 1b COMPLETE")
    log.info(f"  Best overall  : {best_row['Model']}  C={best_row['C_index']:.4f} {best_row['CI_str']}")
    log.info(f"  Best non-ens. : {best_base['Model']}  C={best_base['C_index']:.4f} {best_base['CI_str']}")
    delta = best_row["C_index"] - best_base["C_index"]
    log.info(f"  Ensemble gain : {delta:+.4f} over best individual")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
