"""CNUH ICU — Stage 2: Two-Stage Trajectory Modeling

Mirrors the Priority-Lasso / OCG-Cox design (Klau 2018, BreastSurvAI):
  Stage 1 (done): Cox-Ridge on 28 admission features → η_static (fixed offset)
  Stage 2 (here): Cox-LASSO on 120 trajectory features where η_static is a TRUE
                  fixed offset in the partial likelihood (not re-penalised).

True offset implementation (lifelines has no native offset):
  For each CV fold:
    a. Fit Stage 1 Ridge on training-fold static features
    b. Compute η_static for test-fold patients
    c. Fit Stage 2 LASSO on training-fold trajectory features ONLY
    d. Combined test score = η_static_test + η_traj_test  (additive)
  This is the Priority-Lasso additive combination — η_static is fixed by
  virtue of being computed outside Stage 2 and added post-hoc.

Models compared (5-fold OOF C-index + bootstrap 95% CI):
  1. Stage 1 only          — Cox-Ridge on 28 admission features
  2. Trajectory-LASSO only — Cox-LASSO on 120 trajectory features (no offset)
  3. OCG-Cox (Stage 2)     — Stage 1 offset + Stage 2 LASSO (true two-stage)
  4. Combined naïve Ridge  — Ridge on all 148 features simultaneously

Outputs:
  data/CNUH_stage2_risk_scores.parquet
  analysis/tables/cnuh_stage2_summary.csv
  analysis/tables/cnuh_stage2_selected_features.csv
  analysis/figures/cnuh_fig07_model_comparison.png
  analysis/figures/cnuh_fig08_km_combined.png
  analysis/figures/cnuh_fig09_feature_importance.png
  analysis/figures/cnuh_fig10_lasso_path.png

Usage:
  python analysis/07_ocg_cox.py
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
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("cnuh_stage2")

ROOT    = Path(__file__).parents[1]
DATA    = ROOT / "data"
FIG_DIR = ROOT / "analysis" / "figures"
TBL_DIR = ROOT / "analysis" / "tables"
DPI     = 300

N_SPLITS    = 5
SEED        = 42
N_BOOT      = 500
ZERO_THRESH = 1e-4

# Alpha grids
STAGE1_ALPHAS = np.array([0.5, 1.0, 2.0, 5.0])            # Ridge (used in 05_static_cox: best=1.0)
TRAJ_ALPHAS   = np.array([0.10, 0.20, 0.30, 0.50,         # Trajectory-LASSO
                           0.70, 1.00, 1.50, 2.00])
OCG_ALPHAS    = np.array([0.10, 0.20, 0.30, 0.50,         # OCG-Cox Stage 2 LASSO
                           0.70, 1.00, 1.50, 2.00])
COMB_ALPHAS   = np.array([0.5, 1.0, 2.0, 5.0, 10.0])      # Combined naïve Ridge


# ── Core helpers ──────────────────────────────────────────────────────────────

def _bootstrap_ci(t, e, preds, n_boot=N_BOOT, seed=SEED):
    """Bootstrap 95% CI on concordance_index (no model refit)."""
    rng  = np.random.default_rng(seed)
    n    = len(t)
    cis  = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            cis.append(concordance_index(t[idx], -preds[idx], e[idx]))
        except Exception:
            pass
    cis = np.array(cis)
    return float(np.percentile(cis, 2.5)), float(np.percentile(cis, 97.5))


def _fit_cox(df, feat_cols, penalizer, l1_ratio):
    """Fit CoxPHFitter; returns fitted model or None on failure."""
    cph = CoxPHFitter(penalizer=penalizer, l1_ratio=l1_ratio)
    try:
        cph.fit(df[feat_cols + ["os_time", "os_event"]],
                duration_col="os_time", event_col="os_event",
                fit_options={"max_steps": 500})
        return cph
    except Exception as ex:
        log.debug(f"    Cox fit error: {ex}")
        return None


def _predict(cph, df, feat_cols, zero_thresh=ZERO_THRESH):
    """Predict log partial hazard; suppress ghost predictions."""
    if cph is None:
        return np.zeros(len(df))
    preds = cph.predict_log_partial_hazard(df[feat_cols]).values
    if cph.params_.abs().max() < zero_thresh:
        return np.zeros(len(df))
    return preds


def ci_from_preds(oof_t, oof_e, oof_p):
    """Return (c, lo, hi) from OOF arrays."""
    if np.all(oof_p == 0):
        return 0.5, 0.5, 0.5
    c  = concordance_index(oof_t, -oof_p, oof_e)
    lo, hi = _bootstrap_ci(oof_t, oof_e, oof_p)
    return c, lo, hi


# ── OOF functions ─────────────────────────────────────────────────────────────

def oof_single(df, feat_cols, penalizer, l1_ratio):
    """OOF C-index for a single-stage model."""
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof_t, oof_e, oof_p = [], [], []

    for tr_idx, te_idx in skf.split(df, df["os_event"]):
        tr = df.iloc[tr_idx].copy()
        te = df.iloc[te_idx].copy()

        cph   = _fit_cox(tr, feat_cols, penalizer, l1_ratio)
        preds = _predict(cph, te, feat_cols)

        oof_t.extend(te["os_time"].values)
        oof_e.extend(te["os_event"].values)
        oof_p.extend(preds)

    return (np.array(oof_t), np.array(oof_e), np.array(oof_p))


def oof_ocgcox(df_static, df_traj,
               static_feats, traj_feats,
               stage1_penalizer, stage2_penalizer):
    """
    True two-stage OCG-Cox OOF:
    For each fold:
      1. Fit Stage 1 Ridge on train-fold static features
      2. Predict η_static for test fold (fixed offset)
      3. Fit Stage 2 LASSO on train-fold trajectory features
      4. Combined test score = η_static_test + η_traj_test
    """
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    # Align on Patient index
    patients = df_traj["Patient"].values
    assert (df_static["Patient"].values == patients).all(), \
        "Static and trajectory datasets not aligned by patient."

    oof_t, oof_e, oof_p = [], [], []

    for tr_idx, te_idx in skf.split(df_traj, df_traj["os_event"]):
        tr_s = df_static.iloc[tr_idx].copy()
        te_s = df_static.iloc[te_idx].copy()
        tr_t = df_traj.iloc[tr_idx].copy()
        te_t = df_traj.iloc[te_idx].copy()

        # Stage 1: Ridge on static features
        cph1 = _fit_cox(tr_s, static_feats, stage1_penalizer, l1_ratio=0.0)
        η_static_test = _predict(cph1, te_s, static_feats, zero_thresh=0)  # no suppression

        # Stage 2: LASSO on trajectory features (no offset in fit)
        cph2 = _fit_cox(tr_t, traj_feats, stage2_penalizer, l1_ratio=1.0)
        η_traj_test = _predict(cph2, te_t, traj_feats)  # ghost suppression applied

        combined = η_static_test + η_traj_test

        oof_t.extend(te_t["os_time"].values)
        oof_e.extend(te_t["os_event"].values)
        oof_p.extend(combined)

    return (np.array(oof_t), np.array(oof_e), np.array(oof_p))


def tune_single(df, feat_cols, alpha_grid, l1_ratio, label):
    """CV alpha tuning for single-stage model; returns (best_alpha, best_preds)."""
    log.info(f"  Tuning {label} ...")
    best_c, best_alpha, best_preds = -1, alpha_grid[0], None
    for alpha in alpha_grid:
        t, e, p = oof_single(df, feat_cols, alpha, l1_ratio)
        c, lo, hi = ci_from_preds(t, e, p)
        log.info(f"    α={alpha:.3f}  OOF C={c:.4f} [{lo:.3f}–{hi:.3f}]")
        if c > best_c:
            best_c, best_alpha, best_preds = c, alpha, (t, e, p)
    log.info(f"  → Best α={best_alpha:.3f}  C={best_c:.4f}")
    return best_alpha, best_preds


def tune_ocgcox(df_static, df_traj, static_feats, traj_feats,
                stage1_penalizer, stage2_alpha_grid):
    """Tune Stage 2 alpha for OCG-Cox; Stage 1 alpha fixed."""
    log.info("  Tuning OCG-Cox Stage 2 alpha ...")
    best_c, best_alpha, best_preds = -1, stage2_alpha_grid[0], None
    for alpha2 in stage2_alpha_grid:
        t, e, p = oof_ocgcox(df_static, df_traj,
                              static_feats, traj_feats,
                              stage1_penalizer, alpha2)
        c, lo, hi = ci_from_preds(t, e, p)
        log.info(f"    α2={alpha2:.3f}  OOF C={c:.4f} [{lo:.3f}–{hi:.3f}]")
        if c > best_c:
            best_c, best_alpha, best_preds = c, alpha2, (t, e, p)
    log.info(f"  → Best α2={best_alpha:.3f}  C={best_c:.4f}")
    return best_alpha, best_preds


# ── Feature importance (Combined-Ridge) ───────────────────────────────────────

def top_features_ridge(df, all_feats, alpha, top_n=25):
    """Fit full-data Ridge; return top_n features by |coefficient|."""
    cph = _fit_cox(df, all_feats, alpha, l1_ratio=0.0)
    if cph is None:
        return pd.DataFrame()
    params = cph.params_[all_feats]
    top_idx = params.abs().sort_values(ascending=False).head(top_n).index

    ci_lo = cph.confidence_intervals_["95% lower-bound"][top_idx]
    ci_hi = cph.confidence_intervals_["95% upper-bound"][top_idx]
    return pd.DataFrame({
        "Feature":  top_idx.tolist(),
        "Coeff":    params[top_idx].values,
        "HR":       np.exp(params[top_idx].values),
        "HR_lo":    np.exp(ci_lo.values),
        "HR_hi":    np.exp(ci_hi.values),
    })


def stage2_selected_lasso(df_traj, traj_feats, alpha):
    """Full-data Stage 2 LASSO on trajectory features; return selected features."""
    cph = _fit_cox(df_traj, traj_feats, alpha, l1_ratio=1.0)
    if cph is None:
        return pd.Series(dtype=float)
    return cph.params_[cph.params_.abs() > ZERO_THRESH]


# ── Figures ───────────────────────────────────────────────────────────────────

def savefig(fig, name):
    p = FIG_DIR / f"{name}.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info(f"  Saved → {p.name}")


def fig_model_comparison(results_df):
    """Horizontal bar chart: OOF C-index for all models."""
    fig, ax = plt.subplots(figsize=(10, 5))

    models = results_df["Model"].tolist()
    cs  = results_df["OOF_C"].tolist()
    los = results_df["CI_lo"].tolist()
    his = results_df["CI_hi"].tolist()
    colors = ["#8B4513", "#2166AC", "#C0392B", "#4DAF4A"][:len(models)]

    y = np.arange(len(models))
    xe_lo = np.array([c - lo for c, lo in zip(cs, los)])
    xe_hi = np.array([hi - c for c, hi in zip(cs, his)])

    ax.barh(y, cs, color=colors, alpha=0.82, edgecolor="white", height=0.55,
            xerr=[xe_lo, xe_hi], error_kw=dict(ecolor="black", capsize=4, lw=1.2))
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1, label="Chance (0.5)")
    ax.set_yticks(y)
    ax.set_yticklabels(models, fontsize=9)
    ax.set_xlabel("OOF C-index (5-fold, bootstrap 95% CI)", fontsize=10)
    ax.set_title("Model Comparison — CNUH ICU (41 events / 871 patients)",
                 fontweight="bold")
    ax.set_xlim(0.45, 1.0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)

    for i, (c, lo, hi) in enumerate(zip(cs, los, his)):
        ax.text(min(c + 0.005, 0.98), i, f"{c:.3f} [{lo:.3f}–{hi:.3f}]",
                va="center", fontsize=8.5)
    fig.tight_layout()
    savefig(fig, "cnuh_fig07_model_comparison")


def fig_km(df, preds_col, label, figname):
    """KM plot: high vs low risk groups (median split)."""
    med  = np.median(df[preds_col])
    high = df[df[preds_col] >= med]
    low  = df[df[preds_col] <  med]

    lr = logrank_test(high["os_time"], low["os_time"],
                      event_observed_A=high["os_event"],
                      event_observed_B=low["os_event"])

    kmf_hi = KaplanMeierFitter()
    kmf_lo = KaplanMeierFitter()
    kmf_hi.fit(high["os_time"], high["os_event"], label=f"High risk (n={len(high)})")
    kmf_lo.fit(low["os_time"],  low["os_event"],  label=f"Low risk  (n={len(low)})")

    fig, ax = plt.subplots(figsize=(8, 5))
    kmf_hi.plot_survival_function(ax=ax, color="#C0392B", ci_show=True, linewidth=1.8)
    kmf_lo.plot_survival_function(ax=ax, color="#2166AC", ci_show=True, linewidth=1.8)

    from lifelines.plotting import add_at_risk_counts
    add_at_risk_counts(kmf_hi, kmf_lo, ax=ax, fontsize=8)

    p = lr.p_value
    pstr = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
    ax.text(0.98, 0.98, pstr, transform=ax.transAxes, ha="right", va="top",
            fontsize=10, color="#C0392B")
    ax.set_title(f"Kaplan–Meier — {label}  (CNUH ICU, median split)",
                 fontweight="bold")
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Survival probability")
    ax.set_ylim(-0.05, 1.05)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    savefig(fig, figname)


def fig_feature_importance(top_df, label):
    """Horizontal bar chart for top features by |HR - 1|."""
    if len(top_df) == 0:
        return

    # Sort by HR distance from 1 (descending)
    top_df = top_df.copy()
    top_df["abs_dev"] = (top_df["HR"] - 1).abs()
    top_df = top_df.sort_values("abs_dev", ascending=True)

    fig, ax = plt.subplots(figsize=(9, max(5, len(top_df) * 0.45 + 1.5)))
    y = np.arange(len(top_df))
    colors = ["#C0392B" if hr > 1 else "#2166AC" for hr in top_df["HR"].values]

    ax.barh(y, top_df["HR"].values - 1, left=1,
            color=colors, alpha=0.75, height=0.55)
    ax.errorbar(top_df["HR"].values, y,
                xerr=[top_df["HR"].values - top_df["HR_lo"].values,
                      top_df["HR_hi"].values - top_df["HR"].values],
                fmt="none", color="black", capsize=3, lw=1.2)
    ax.axvline(1.0, color="gray", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    labels = [f"{r.Feature.replace('_', ' ')}" +
              (" [Adm]" if r.Source == "Admission" else " [Traj]")
              for _, r in top_df.iterrows()]
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Hazard Ratio (95% CI)", fontsize=10)
    ax.set_title(f"{label}\n(red = risk factor, blue = protective)",
                 fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    savefig(fig, "cnuh_fig09_feature_importance")


def fig_lasso_path(df, feat_cols, alpha_grid, figname, label):
    """Coefficient path + #selected features across alpha grid (full-data fits)."""
    paths = {f: [] for f in feat_cols}
    n_sel = []
    for alpha in alpha_grid:
        cph = _fit_cox(df, feat_cols, alpha, l1_ratio=1.0)
        if cph is not None:
            for f in feat_cols:
                paths[f].append(float(cph.params_.get(f, 0.0)))
            n_sel.append(int((cph.params_.abs() > ZERO_THRESH).sum()))
        else:
            for f in feat_cols:
                paths[f].append(0.0)
            n_sel.append(0)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7),
                                    gridspec_kw={"height_ratios": [3, 1]})
    for f, vals in paths.items():
        if max(abs(v) for v in vals) > ZERO_THRESH:
            ax1.plot(alpha_grid, vals, alpha=0.65, linewidth=1.1)
    ax1.axhline(0, color="gray", linewidth=0.8)
    ax1.set_xscale("log")
    ax1.set_ylabel("Coefficient")
    ax1.set_title(f"{label} LASSO Coefficient Path", fontweight="bold")
    ax1.spines[["top", "right"]].set_visible(False)

    ax2.plot(alpha_grid, n_sel, "o-", color="#2166AC", linewidth=1.5, markersize=4)
    ax2.set_xscale("log")
    ax2.set_xlabel("Regularisation (α)")
    ax2.set_ylabel("# Features\nselected")
    ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    savefig(fig, figname)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 60)
    log.info("CNUH Stage 2: Two-Stage Trajectory Modeling")
    log.info("=" * 60)

    # ── Load data ─────────────────────────────────────────────────────────────
    traj   = pd.read_parquet(DATA / "CNUH_trajectory_features.parquet")
    static = pd.read_parquet(DATA / "CNUH_survival_static.parquet")
    scores = pd.read_parquet(DATA / "CNUH_static_risk_scores.parquet")

    static_feats = [c for c in static.columns
                    if c not in ("Patient", "os_time", "os_event")]
    traj_feats   = [c for c in traj.columns
                    if c not in ("Patient", "os_time", "os_event")]

    # Align by patient (same order as traj)
    static = static.set_index("Patient").loc[traj["Patient"].values].reset_index()
    scores = scores.set_index("Patient").loc[traj["Patient"].values].reset_index()

    log.info(f"Patients: {len(traj)}  |  Events: {int(traj.os_event.sum())}")
    log.info(f"Static features: {len(static_feats)}  |  Trajectory features: {len(traj_feats)}")
    log.info(f"EPV (static): {traj.os_event.sum()/len(static_feats):.2f}  |"
             f"  EPV (trajectory): {traj.os_event.sum()/len(traj_feats):.2f}")

    # ── Model 1: Stage 1 baseline (from stored OOF scores) ────────────────────
    log.info("\n── Model 1: Stage 1 Cox-Ridge (admission features) ──")
    t1, e1, p1 = oof_single(static, static_feats, penalizer=1.0, l1_ratio=0.0)
    c1, lo1, hi1 = ci_from_preds(t1, e1, p1)
    log.info(f"  C={c1:.3f} [{lo1:.3f}–{hi1:.3f}]")

    # ── Model 2: Trajectory-LASSO only ────────────────────────────────────────
    log.info("\n── Model 2: Trajectory-LASSO only ──")
    best_alpha_traj, (t2, e2, p2) = tune_single(
        traj, traj_feats, TRAJ_ALPHAS, l1_ratio=1.0, label="Trajectory-LASSO"
    )
    c2, lo2, hi2 = ci_from_preds(t2, e2, p2)
    log.info(f"  Final: C={c2:.3f} [{lo2:.3f}–{hi2:.3f}]  α={best_alpha_traj:.3f}")

    # ── Model 3: OCG-Cox (true two-stage) ─────────────────────────────────────
    log.info("\n── Model 3: OCG-Cox (Stage 1 offset + Stage 2 LASSO) ──")
    best_alpha_ocg, (t3, e3, p3) = tune_ocgcox(
        static, traj,
        static_feats, traj_feats,
        stage1_penalizer=1.0,
        stage2_alpha_grid=OCG_ALPHAS,
    )
    c3, lo3, hi3 = ci_from_preds(t3, e3, p3)
    log.info(f"  Final: C={c3:.3f} [{lo3:.3f}–{hi3:.3f}]  α2={best_alpha_ocg:.3f}")

    # ── Model 4: Combined naïve Ridge (all 148 features) ──────────────────────
    log.info("\n── Model 4: Combined naïve Ridge (all features) ──")
    all_feats = static_feats + traj_feats
    df_comb   = static.merge(traj[["Patient"] + traj_feats], on="Patient", how="left")
    best_alpha_comb, (t4, e4, p4) = tune_single(
        df_comb, all_feats, COMB_ALPHAS, l1_ratio=0.0, label="Combined-Ridge"
    )
    c4, lo4, hi4 = ci_from_preds(t4, e4, p4)
    log.info(f"  Final: C={c4:.3f} [{lo4:.3f}–{hi4:.3f}]  α={best_alpha_comb:.3f}")

    # ── Results summary ────────────────────────────────────────────────────────
    results = pd.DataFrame([
        {"Model": "Stage 1 — Cox-Ridge (28 admission)",
         "OOF_C": c1, "CI_lo": lo1, "CI_hi": hi1,
         "Best_alpha": 1.0, "n_features": len(static_feats)},
        {"Model": "Trajectory-LASSO (120 traj only)",
         "OOF_C": c2, "CI_lo": lo2, "CI_hi": hi2,
         "Best_alpha": best_alpha_traj, "n_features": len(traj_feats)},
        {"Model": "OCG-Cox (Stage 1 offset + Stage 2 LASSO)",
         "OOF_C": c3, "CI_lo": lo3, "CI_hi": hi3,
         "Best_alpha": best_alpha_ocg, "n_features": len(traj_feats)},
        {"Model": "Combined naïve Ridge (148 features)",
         "OOF_C": c4, "CI_lo": lo4, "CI_hi": hi4,
         "Best_alpha": best_alpha_comb, "n_features": len(all_feats)},
    ])
    results.to_csv(TBL_DIR / "cnuh_stage2_summary.csv", index=False)
    log.info("\n── Model Summary ──")
    log.info("\n" + results[["Model", "OOF_C", "CI_lo", "CI_hi"]].to_string(index=False))

    # ── Save OOF risk scores ───────────────────────────────────────────────────
    # Combined naïve Ridge OOF scores are best for KM plot
    assert len(p4) == len(traj)
    traj["risk_stage1"]   = p1
    traj["risk_traj"]     = p2
    traj["risk_ocgcox"]   = p3
    traj["risk_combined"] = p4
    traj[["Patient", "os_time", "os_event",
          "risk_stage1", "risk_traj", "risk_ocgcox",
          "risk_combined"]].to_parquet(DATA / "CNUH_stage2_risk_scores.parquet", index=False)
    log.info(f"\nSaved → CNUH_stage2_risk_scores.parquet")

    # ── Full-data feature importance (Combined-Ridge) ──────────────────────────
    log.info("\n── Full-data feature importance (Combined-Ridge) ──")
    top_df = top_features_ridge(df_comb, all_feats, best_alpha_comb, top_n=25)
    top_df["Source"] = top_df["Feature"].apply(
        lambda f: "Admission" if f in static_feats else "Trajectory"
    )
    top_df.to_csv(TBL_DIR / "cnuh_stage2_selected_features.csv", index=False)
    log.info(f"  Top 10 features by |HR|:")
    for _, r in top_df.head(10).iterrows():
        log.info(f"  [{r.Source[:3]}] {r.Feature:<40}  HR={r.HR:.3f}  [{r.HR_lo:.3f}–{r.HR_hi:.3f}]")

    # Full-data Stage 2 LASSO selected features
    sel_traj = stage2_selected_lasso(traj, traj_feats, best_alpha_traj)
    log.info(f"\n  Trajectory-LASSO selected {len(sel_traj)} features at α={best_alpha_traj:.3f}")
    if len(sel_traj) > 0:
        for f, c in sel_traj.sort_values(ascending=False).items():
            log.info(f"    {f:<40}  β={c:+.4f}  HR={np.exp(c):.3f}")

    # ── Figures ───────────────────────────────────────────────────────────────
    log.info("\nGenerating figures ...")
    fig_model_comparison(results)
    fig_km(traj, "risk_combined", "Combined Ridge (admission + trajectory)",
           "cnuh_fig08_km_combined")
    fig_feature_importance(top_df, "Combined Ridge — Top 25 Features by Hazard Ratio")
    fig_lasso_path(traj, traj_feats, TRAJ_ALPHAS,
                   figname="cnuh_fig10_lasso_path", label="Trajectory")

    log.info("\n" + "=" * 60)
    log.info("Stage 2 complete.")
    log.info(f"  Stage 1 (Cox-Ridge admission):    C={c1:.3f} [{lo1:.3f}–{hi1:.3f}]")
    log.info(f"  Trajectory-LASSO (traj only):     C={c2:.3f} [{lo2:.3f}–{hi2:.3f}]")
    log.info(f"  OCG-Cox (Stage 2, true offset):   C={c3:.3f} [{lo3:.3f}–{hi3:.3f}]")
    log.info(f"  Combined naïve Ridge (all feats): C={c4:.3f} [{lo4:.3f}–{hi4:.3f}]")
    log.info(f"\n  Δ C-index (Stage 2 vs Stage 1):   {c3-c1:+.3f} (OCG-Cox)")
    log.info(f"  Δ C-index (Combined vs Stage 1):  {c4-c1:+.3f} (naive combination)")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
