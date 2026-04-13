"""CNUH ICU — Static Survival Models  (Stage 1 of OCG-Cox pipeline)

Fits survival models on TS=1 admission features (28 predictors, 41 events).
η_static from the best-tuned model is saved as a fixed offset for Stage 2.

Models:
  1. Cox-Ridge  — CoxPHFitter(l1_ratio=0), alpha tuned via 5-fold CV
  2. Cox-LASSO  — CoxPHFitter(l1_ratio=1.0), alpha constrained to range where
                  full-data model has ≥1 non-zero feature, then tuned via CV

Evaluation (internal only — no external cohort available):
  • Out-of-fold (OOF) C-index via 5-fold stratified CV  (honest estimate)
  • Bootstrap 95% CI on OOF predictions                 (no re-fitting — fast)

Implementation notes:
  • Ridge alpha=0.01 causes overfitting (EPV=1.46); CV-tuned alpha needed
  • LASSO α ≥ 0.1 collapses all features to numerical ~0 on full data (β ≈ 1e-8);
    valid range constrained to α where full-data model has ≥1 true non-zero feature
  • η_static uses the CV-best Ridge model (most stable for Stage 2 offset)

Outputs:
  data/CNUH_static_risk_scores.parquet      ← η_static per patient for Stage 2
  analysis/tables/cnuh_static_results.csv
  analysis/tables/cnuh_lasso_features.csv
  analysis/figures/cnuh_fig01_km_risk_groups.png
  analysis/figures/cnuh_fig02_alpha_selection.png
  analysis/figures/cnuh_fig03_lasso_path.png
  analysis/figures/cnuh_fig04_forest_plot.png

Usage:
  python analysis/05_static_cox.py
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
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("cnuh_static")

ROOT     = Path(__file__).parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR  = ROOT / "analysis" / "figures"
TBL_DIR  = ROOT / "analysis" / "tables"
DPI      = 300
N_SPLITS = 5
N_BOOT   = 300
SEED     = 42

# Candidate alpha grids
RIDGE_ALPHAS = np.array([0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0])
# LASSO: constrained to α where full-data model has ≥1 feature (empirically < 0.10)
LASSO_ALPHAS = np.array([0.010, 0.015, 0.020, 0.030, 0.040,
                          0.050, 0.060, 0.070, 0.080, 0.090])


# ── Utilities ─────────────────────────────────────────────────────────────────

def savefig(fig, name):
    p = FIG_DIR / f"{name}.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info(f"  Saved → {p.name}")


def load():
    static    = pd.read_parquet(DATA_DIR / "CNUH_survival_static.parquet")
    feat_cols = [c for c in static.columns
                 if c not in ("Patient", "os_time", "os_event")]
    log.info(f"Loaded: {static.shape}  |  Events: {static['os_event'].sum()}  "
             f"|  Features: {len(feat_cols)}  "
             f"|  EPV: {static['os_event'].sum()/len(feat_cols):.2f}")
    return static, feat_cols


# ── Evaluation helpers ────────────────────────────────────────────────────────

def oof_cindex(df, feat_cols, penalizer, l1_ratio, zero_thresh=1e-4):
    """5-fold OOF C-index + bootstrap 95% CI.

    zero_thresh: predictions smaller than this are set to 0 to avoid counting
    LASSO's numerical ghost coefficients (β ≈ 1e-8) as real predictions.
    """
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_t, oof_e, oof_p = [], [], []

    for train_idx, test_idx in skf.split(df, df["os_event"]):
        train = df.iloc[train_idx]
        test  = df.iloc[test_idx]
        try:
            cph = CoxPHFitter(penalizer=penalizer, l1_ratio=l1_ratio)
            cph.fit(train[feat_cols + ["os_time", "os_event"]],
                    duration_col="os_time", event_col="os_event")
            preds = cph.predict_log_partial_hazard(test[feat_cols]).values
            # Zero out numerical ghost predictions when no features selected
            if cph.params_.abs().max() < zero_thresh:
                preds = np.zeros_like(preds)
            oof_p.extend(preds)
            oof_t.extend(test["os_time"].values)
            oof_e.extend(test["os_event"].values)
        except Exception as exc:
            log.warning(f"    Fold failed ({penalizer:.4f}): {exc}")

    oof_t = np.array(oof_t)
    oof_e = np.array(oof_e)
    oof_p = np.array(oof_p)

    if np.all(oof_p == 0):
        return 0.5, 0.5, 0.5, oof_p   # null model

    ci_oof = concordance_index(oof_t, -oof_p, oof_e)

    # Bootstrap CI on OOF predictions (fast — no re-fitting)
    rng  = np.random.default_rng(SEED)
    boot = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(oof_t), len(oof_t))
        if oof_e[idx].sum() < 2:
            continue
        try:
            boot.append(concordance_index(oof_t[idx], -oof_p[idx], oof_e[idx]))
        except Exception:
            pass

    ci_lo = np.percentile(boot, 2.5)
    ci_hi = np.percentile(boot, 97.5)
    return ci_oof, ci_lo, ci_hi, oof_p


def tune_alpha(df, feat_cols, alphas, l1_ratio, label="Ridge"):
    """Tune regularisation strength by 5-fold OOF C-index."""
    log.info(f"  Tuning {label} alpha over {len(alphas)} values ...")
    results = []
    for alpha in alphas:
        ci, lo, hi, _ = oof_cindex(df, feat_cols, penalizer=alpha, l1_ratio=l1_ratio)
        results.append((alpha, ci, lo, hi))
        log.info(f"    alpha={alpha:.4f}  OOF C={ci:.4f} [{lo:.4f}–{hi:.4f}]")

    best_idx   = int(np.argmax([r[1] for r in results]))
    best_alpha = results[best_idx][0]
    log.info(f"  Best {label} alpha = {best_alpha:.4f}  "
             f"(OOF C = {results[best_idx][1]:.4f})")
    return np.array([r[0] for r in results]), \
           np.array([r[1] for r in results]), \
           np.array([r[2] for r in results]), \
           np.array([r[3] for r in results]), \
           best_alpha


def lasso_path(df, feat_cols, alphas):
    """Compute LASSO coefficient path."""
    rows = []
    for alpha in alphas:
        try:
            cph = CoxPHFitter(penalizer=alpha, l1_ratio=1.0)
            cph.fit(df[feat_cols + ["os_time", "os_event"]],
                    duration_col="os_time", event_col="os_event")
            rows.append({f: float(cph.params_.get(f, 0.0)) for f in feat_cols})
        except Exception:
            rows.append({f: 0.0 for f in feat_cols})
    return pd.DataFrame(rows, index=alphas)


# ── Figures ───────────────────────────────────────────────────────────────────

def fig_km_risk_groups(df, oof_preds, label):
    df = df.copy()
    df["risk"]  = oof_preds
    thr         = df["risk"].median()
    df["group"] = np.where(df["risk"] >= thr, "High risk", "Low risk")

    fig, ax = plt.subplots(figsize=(8, 6))
    kmfs = []
    for grp, col in [("High risk", "#C0392B"), ("Low risk", "#2166AC")]:
        sub = df[df["group"] == grp]
        kmf = KaplanMeierFitter()
        kmf.fit(sub["os_time"], sub["os_event"],
                label=f"{grp} (n={len(sub)}, ev={sub['os_event'].sum()})")
        kmf.plot_survival_function(ax=ax, color=col, linewidth=2, ci_show=True)
        kmfs.append(kmf)

    add_at_risk_counts(*kmfs, ax=ax, fontsize=9)

    res = logrank_test(
        df[df["group"] == "High risk"]["os_time"],
        df[df["group"] == "Low risk"]["os_time"],
        df[df["group"] == "High risk"]["os_event"],
        df[df["group"] == "Low risk"]["os_event"],
    )
    ax.text(0.98, 0.97, f"Log-rank p = {res.p_value:.2e}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

    ax.set_xlabel("Time (hours from ICU admission)", fontsize=11)
    ax.set_ylabel("Event-free probability", fontsize=11)
    ax.set_title(f"{label} Risk Stratification — CNUH ICU\n"
                 f"(high risk = top 50% predicted hazard, OOF predictions)",
                 fontweight="bold")
    ax.set_xlim(0, 105)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    savefig(fig, "cnuh_fig01_km_risk_groups")


def fig_alpha_selection(ridge_alphas, ridge_cis,
                        lasso_alphas, lasso_cis, best_ridge, best_lasso):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, alphas, cis, best, title, color in [
        (axes[0], ridge_alphas, ridge_cis, best_ridge,
         "Cox-Ridge Alpha Tuning", "#2166AC"),
        (axes[1], lasso_alphas, lasso_cis, best_lasso,
         "Cox-LASSO Alpha Tuning\n(valid range: full-data ≥1 feature)",
         "#C0392B"),
    ]:
        ax.plot(np.log10(alphas), cis, "o-", color=color, linewidth=2, markersize=6)
        ax.axvline(np.log10(best), color="black", linestyle="--", linewidth=1.5,
                   label=f"Best α = {best:.3f}")
        ax.set_xlabel("log₁₀(α)", fontsize=11)
        ax.set_ylabel("OOF C-index (5-fold)", fontsize=11)
        ax.set_title(title, fontweight="bold")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Regularisation Tuning — CNUH ICU Static Models", fontsize=12, fontweight="bold")
    fig.tight_layout()
    savefig(fig, "cnuh_fig02_alpha_selection")


def fig_lasso_coef_path(path_df, best_alpha):
    nonzero_cols = path_df.columns[(path_df.abs() > 1e-6).any(axis=0)]
    if len(nonzero_cols) == 0:
        log.warning("  No non-zero paths — skipping lasso path figure.")
        return
    cmap = plt.cm.tab20
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, feat in enumerate(nonzero_cols):
        ax.plot(np.log10(path_df.index), path_df[feat],
                label=feat, color=cmap(i % 20), linewidth=1.5)
    ax.axvline(np.log10(best_alpha), color="black", linestyle="--", linewidth=1.5,
               label=f"Best α = {best_alpha:.3f}")
    ax.axhline(0, color="gray", linewidth=0.6)
    ax.set_xlabel("log₁₀(α)", fontsize=11)
    ax.set_ylabel("Coefficient", fontsize=11)
    ax.set_title("Cox-LASSO Coefficient Path — CNUH ICU", fontweight="bold")
    ax.legend(fontsize=7, loc="upper right", ncol=2, frameon=True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    savefig(fig, "cnuh_fig03_lasso_path")


def fig_forest_plot(cph, title="Cox-LASSO"):
    summ = cph.summary.copy()
    summ = summ[summ["coef"].abs() > 1e-6].copy()
    if len(summ) == 0:
        log.warning("  No selected features — skipping forest plot.")
        return
    summ["HR"]    = np.exp(summ["coef"])
    summ["HR_lo"] = np.exp(summ["coef lower 95%"])
    summ["HR_hi"] = np.exp(summ["coef upper 95%"])
    summ = summ.sort_values("HR", ascending=True)

    fig, ax = plt.subplots(figsize=(9, len(summ) * 0.45 + 1.5))
    y_pos  = range(len(summ))
    colors = ["#C0392B" if p < 0.05 else "#7F8C8D" for p in summ["p"]]
    ax.barh(y_pos, np.log(summ["HR"]),
            xerr=[np.log(summ["HR"]) - np.log(summ["HR_lo"]),
                  np.log(summ["HR_hi"]) - np.log(summ["HR"])],
            color=colors, alpha=0.8, height=0.6, ecolor="black", capsize=3)

    def _lbl(r):
        pstr = "<0.001" if r["p"] < 0.001 else f"{r['p']:.3f}"
        return f"{r.name}  (HR={r['HR']:.2f}, p={pstr})"

    ax.set_yticks(y_pos)
    ax.set_yticklabels([_lbl(r) for _, r in summ.iterrows()], fontsize=8.5)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("log Hazard Ratio (95% CI)", fontsize=10)
    ax.set_title(f"{title} Selected Features — CNUH ICU\n(red = p < 0.05)",
                 fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    savefig(fig, "cnuh_fig04_forest_plot")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 60)
    log.info("CNUH Static Cox — Stage 1 Baseline")
    log.info("=" * 60)

    df, feat_cols = load()

    # ── Model 1: Cox-Ridge (alpha tuned) ──────────────────────────────────────
    log.info("\n[Model 1] Cox-Ridge  (l1_ratio=0,  CV-tuned alpha)")
    ridge_alphas, ridge_cis, ridge_los, ridge_his, best_ridge = \
        tune_alpha(df, feat_cols, RIDGE_ALPHAS, l1_ratio=0.0, label="Ridge")

    best_ridge_idx = int(np.argmax(ridge_cis))
    ci_ridge = ridge_cis[best_ridge_idx]
    ci_lo_r  = ridge_los[best_ridge_idx]
    ci_hi_r  = ridge_his[best_ridge_idx]

    # Re-run OOF at best alpha to get per-patient predictions
    _, _, _, oof_preds_ridge = oof_cindex(df, feat_cols, best_ridge, l1_ratio=0.0)
    log.info(f"  Best OOF C = {ci_ridge:.4f}  [95% CI: {ci_lo_r:.4f}–{ci_hi_r:.4f}]")

    # Fit final Ridge on all data
    cph_ridge = CoxPHFitter(penalizer=best_ridge, l1_ratio=0.0)
    cph_ridge.fit(df[feat_cols + ["os_time", "os_event"]],
                  duration_col="os_time", event_col="os_event")

    # ── Model 2: Cox-LASSO (alpha in valid range) ──────────────────────────────
    log.info("\n[Model 2] Cox-LASSO  (l1_ratio=1.0, valid-range alpha CV)")
    lasso_alphas, lasso_cis, lasso_los, lasso_his, best_lasso = \
        tune_alpha(df, feat_cols, LASSO_ALPHAS, l1_ratio=1.0, label="LASSO")

    best_lasso_idx = int(np.argmax(lasso_cis))
    ci_lasso = lasso_cis[best_lasso_idx]
    ci_lo_l  = lasso_los[best_lasso_idx]
    ci_hi_l  = lasso_his[best_lasso_idx]

    _, _, _, oof_preds_lasso = oof_cindex(df, feat_cols, best_lasso, l1_ratio=1.0)
    log.info(f"  Best OOF C = {ci_lasso:.4f}  [95% CI: {ci_lo_l:.4f}–{ci_hi_l:.4f}]")

    # Fit final LASSO on all data
    cph_lasso = CoxPHFitter(penalizer=best_lasso, l1_ratio=1.0)
    cph_lasso.fit(df[feat_cols + ["os_time", "os_event"]],
                  duration_col="os_time", event_col="os_event")

    selected = cph_lasso.params_[cph_lasso.params_.abs() > 1e-6]
    log.info(f"  Selected features: {len(selected)} / {len(feat_cols)}")
    for feat, coef in selected.sort_values(key=np.abs, ascending=False).items():
        log.info(f"    {feat:<35s}  coef={coef:+.4f}  HR={np.exp(coef):.3f}")

    # ── Save η_static ──────────────────────────────────────────────────────────
    log.info("\nSaving η_static ...")
    scores_df = pd.DataFrame({
        "Patient":          df["Patient"].values,
        "eta_static_ridge": cph_ridge.predict_log_partial_hazard(df[feat_cols]).values,
        "eta_static_lasso": cph_lasso.predict_log_partial_hazard(df[feat_cols]).values,
        "os_time":          df["os_time"].values,
        "os_event":         df["os_event"].values,
    })
    scores_df.to_parquet(DATA_DIR / "CNUH_static_risk_scores.parquet", index=False)
    log.info(f"  Saved → CNUH_static_risk_scores.parquet")

    # ── Tables ─────────────────────────────────────────────────────────────────
    results = pd.DataFrame([
        {
            "Model":        "Cox-Ridge",
            "N features":   len(feat_cols),
            "Best alpha":   round(best_ridge, 4),
            "OOF C-index":  round(ci_ridge, 4),
            "95% CI low":   round(ci_lo_r, 4),
            "95% CI high":  round(ci_hi_r, 4),
        },
        {
            "Model":        "Cox-LASSO",
            "N features":   len(selected),
            "Best alpha":   round(best_lasso, 4),
            "OOF C-index":  round(ci_lasso, 4),
            "95% CI low":   round(ci_lo_l, 4),
            "95% CI high":  round(ci_hi_l, 4),
        },
    ])
    results.to_csv(TBL_DIR / "cnuh_static_results.csv", index=False)
    log.info(f"\nModel comparison:\n{results.to_string(index=False)}")

    lasso_tbl = cph_lasso.summary[
        ["coef", "exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]
    ].copy()
    lasso_tbl = lasso_tbl[lasso_tbl["coef"].abs() > 1e-6]
    lasso_tbl.columns = ["log_HR", "HR", "HR_lo", "HR_hi", "p"]
    lasso_tbl.to_csv(TBL_DIR / "cnuh_lasso_features.csv")
    log.info(f"  Saved → cnuh_lasso_features.csv  ({len(lasso_tbl)} features)")

    # ── Figures ─────────────────────────────────────────────────────────────────
    log.info("\nGenerating figures ...")

    # Use Ridge OOF preds for KM (more stable than LASSO)
    fig_km_risk_groups(df, oof_preds_ridge, label=f"Cox-Ridge (α={best_ridge:.2f})")
    fig_alpha_selection(ridge_alphas, ridge_cis, lasso_alphas, lasso_cis,
                        best_ridge, best_lasso)
    fig_lasso_coef_path(lasso_path(df, feat_cols, LASSO_ALPHAS), best_lasso)
    fig_forest_plot(cph_lasso, title="Cox-LASSO")

    log.info("\n" + "=" * 60)
    log.info("Stage 1 complete.")
    log.info(f"  Cox-Ridge  OOF C = {ci_ridge:.4f} [{ci_lo_r:.4f}–{ci_hi_r:.4f}]  "
             f"(α={best_ridge:.3f})")
    log.info(f"  Cox-LASSO  OOF C = {ci_lasso:.4f} [{ci_lo_l:.4f}–{ci_hi_l:.4f}]  "
             f"(α={best_lasso:.3f}, {len(selected)} features)")
    log.info("η_static saved → data/CNUH_static_risk_scores.parquet")
    log.info("Next: 06_trajectory_features.py")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
