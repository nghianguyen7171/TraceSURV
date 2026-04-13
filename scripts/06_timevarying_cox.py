"""CNUH ICU — Time-Varying Cox Model (Stage 3)

Uses the counting-process (start/stop) format in CNUH_survival_dynamic.parquet
to fit a Cox model where covariate values update every hour as new ICU measurements
arrive.  This directly answers: "given the patient's current state at hour t,
what is their residual risk?"

Design:
  • CoxTimeVaryingFitter (lifelines) with L2 (Ridge) penalisation
  • All 28 time-varying features (demographics constant, vitals/labs update hourly)
  • Features standardised on training rows only (per-patient-fold scaler)
  • Patient-level stratified 5-fold CV → Antolini concordance + bootstrap 95% CI
  • Alpha grid tuned over [0.05, 0.1, 0.5, 1.0, 5.0, 10.0]

Models compared:
  Stage 1 Cox-Ridge (admission only)  — C = 0.849  [from 05_static_cox.py]
  Combined Ridge (148 summary feats)  — C = 0.895  [from 07_ocg_cox.py]
  TV-Cox Ridge   (28 time-varying)   — C = ?       [this script]

Outputs:
  analysis/tables/cnuh_tvcox_summary.csv
  analysis/tables/cnuh_tvcox_coefficients.csv
  analysis/figures/cnuh_fig11_model_comparison_final.png
  analysis/figures/cnuh_fig12_tvcox_forest.png
  analysis/figures/cnuh_fig13_dynamic_risk_trajectories.png

Usage:
  python analysis/08_timevarying_cox.py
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
from lifelines import CoxTimeVaryingFitter
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("cnuh_tvcox")

ROOT    = Path(__file__).parents[1]
DATA    = ROOT / "data"
FIG_DIR = ROOT / "analysis" / "figures"
TBL_DIR = ROOT / "analysis" / "tables"
DPI     = 300

N_SPLITS  = 5
SEED      = 42
N_BOOT    = 500
ALPHA_GRID = np.array([0.05, 0.1, 0.5, 1.0, 5.0, 10.0])

FEAT_COLS = [
    "Age", "Gender",
    "SBP", "BT", "RR", "HR", "SaO2", "SaO2_measured",
    "Total bilirubin", "AST", "ALT", "Total calcium", "Lactate",
    "Alkaline phosphatase", "platelet", "Creatinin", "CRP",
    "Albumin", "Hgb", "BUN", "Total protein",
    "Potassium", "Chloride", "Sodium",
    "Potassium_missing", "Chloride_missing", "Sodium_missing", "Glucose_missing",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _bootstrap_ci(t, e, preds, n_boot=N_BOOT, seed=SEED):
    """Bootstrap 95% CI on concordance_index (no model refit)."""
    rng = np.random.default_rng(seed)
    n   = len(t)
    cis = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            cis.append(concordance_index(t[idx], -preds[idx], e[idx]))
        except Exception:
            pass
    cis = np.array(cis)
    return float(np.percentile(cis, 2.5)), float(np.percentile(cis, 97.5))


def patient_index(dyn):
    """Return DataFrame indexed by patient: os_time, os_event."""
    return (dyn.groupby("Patient")
               .agg(os_time=("os_time", "first"),
                    os_event=("os_event", "first"))
               .reset_index())


def scale_features(tr_rows, te_rows, feat_cols):
    """Fit StandardScaler on training rows; return scaled copies."""
    sc = StandardScaler()
    tr = tr_rows.copy()
    te = te_rows.copy()
    tr[feat_cols] = sc.fit_transform(tr[feat_cols].values)
    te[feat_cols] = sc.transform(te[feat_cols].values)
    return tr, te, sc


def fit_tvcox(df_rows, feat_cols, penalizer):
    """Fit CoxTimeVaryingFitter on counting-process rows."""
    ctv = CoxTimeVaryingFitter(penalizer=penalizer)
    ctv.fit(df_rows[feat_cols + ["Patient", "start", "stop", "event_at_ts"]],
            id_col="Patient",
            start_col="start",
            stop_col="stop",
            event_col="event_at_ts",
            show_progress=False)
    return ctv


def predict_patient_risk(ctv, df_rows, feat_cols):
    """
    Predict patient-level risk score as the partial hazard at each patient's
    LAST observation interval (closest to the event/censoring time).
    Returns a Series indexed by Patient.
    """
    last = df_rows.sort_values("stop").groupby("Patient").last().reset_index()
    lph  = ctv.predict_partial_hazard(
        last[feat_cols + ["Patient", "start", "stop"]]
    )
    last["risk"] = lph.values
    return last.set_index("Patient")["risk"]


# ── OOF evaluation ────────────────────────────────────────────────────────────

def oof_tvcox(dyn, pat_df, feat_cols, penalizer):
    """
    Patient-level stratified 5-fold OOF C-index for TV-Cox.

    Split is at the patient level; all rows for each patient go into
    the same fold.  C-index uses the partial hazard at the last interval
    (closest to os_time) as the patient-level risk score.
    """
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    oof_t, oof_e, oof_p = [], [], []

    for tr_pat_idx, te_pat_idx in skf.split(pat_df, pat_df["os_event"]):
        tr_patients = pat_df.iloc[tr_pat_idx]["Patient"].values
        te_patients = pat_df.iloc[te_pat_idx]["Patient"].values

        tr_rows = dyn[dyn["Patient"].isin(tr_patients)].copy()
        te_rows = dyn[dyn["Patient"].isin(te_patients)].copy()

        # Standardise on training rows
        tr_rows, te_rows, _ = scale_features(tr_rows, te_rows, feat_cols)

        try:
            ctv   = fit_tvcox(tr_rows, feat_cols, penalizer)
            risk  = predict_patient_risk(ctv, te_rows, feat_cols)
        except Exception as ex:
            log.debug(f"    Fold fit error: {ex}")
            for p in te_patients:
                oof_t.append(pat_df.loc[pat_df.Patient == p, "os_time"].values[0])
                oof_e.append(pat_df.loc[pat_df.Patient == p, "os_event"].values[0])
                oof_p.append(0.0)
            continue

        te_meta = pat_df[pat_df["Patient"].isin(te_patients)].set_index("Patient")
        for p in te_patients:
            oof_t.append(te_meta.loc[p, "os_time"])
            oof_e.append(te_meta.loc[p, "os_event"])
            oof_p.append(float(risk.get(p, 0.0)))

    oof_t = np.array(oof_t)
    oof_e = np.array(oof_e)
    oof_p = np.array(oof_p)

    if np.all(oof_p == 0):
        return 0.5, 0.5, 0.5, oof_p

    c    = concordance_index(oof_t, -oof_p, oof_e)
    lo, hi = _bootstrap_ci(oof_t, oof_e, oof_p)
    return c, lo, hi, oof_p


def tune_alpha(dyn, pat_df, feat_cols, alpha_grid):
    """CV over alpha_grid; return best_alpha and best OOF arrays."""
    log.info("  Tuning TV-Cox penalizer ...")
    best_c, best_alpha, best_out = -1, alpha_grid[0], None

    for alpha in alpha_grid:
        c, lo, hi, preds = oof_tvcox(dyn, pat_df, feat_cols, alpha)
        log.info(f"    α={alpha:.3f}  OOF C={c:.4f} [{lo:.3f}–{hi:.3f}]")
        if c > best_c:
            best_c     = c
            best_alpha = alpha
            best_out   = (c, lo, hi, preds)

    log.info(f"  → Best α={best_alpha:.3f}  C={best_c:.4f}")
    return best_alpha, best_out


# ── Figures ───────────────────────────────────────────────────────────────────

def savefig(fig, name):
    p = FIG_DIR / f"{name}.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info(f"  Saved → {p.name}")


def fig_model_comparison(results_df):
    """Bar chart: all models across all stages."""
    fig, ax = plt.subplots(figsize=(10, 5))
    models  = results_df["Model"].tolist()
    cs      = results_df["OOF_C"].tolist()
    los     = results_df["CI_lo"].tolist()
    his     = results_df["CI_hi"].tolist()
    colors  = ["#8B4513", "#4DAF4A", "#C0392B"]

    y = np.arange(len(models))
    xe_lo = np.array([c - lo for c, lo in zip(cs, los)])
    xe_hi = np.array([hi - c for c, hi in zip(cs, his)])

    ax.barh(y, cs, color=colors, alpha=0.82, edgecolor="white", height=0.55,
            xerr=[xe_lo, xe_hi],
            error_kw=dict(ecolor="black", capsize=4, lw=1.2))
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1, label="Chance (0.5)")
    ax.set_yticks(y)
    ax.set_yticklabels(models, fontsize=9)
    ax.set_xlabel("OOF C-index (5-fold CV, bootstrap 95% CI)", fontsize=10)
    ax.set_title("Three-Stage Model Comparison — CNUH ICU\n"
                 "(41 events / 871 patients)",
                 fontweight="bold")
    ax.set_xlim(0.45, 1.0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)

    for i, (c, lo, hi) in enumerate(zip(cs, los, his)):
        ax.text(min(c + 0.005, 0.98), i,
                f"{c:.3f} [{lo:.3f}–{hi:.3f}]", va="center", fontsize=8.5)
    fig.tight_layout()
    savefig(fig, "cnuh_fig11_model_comparison_final")


def fig_tvcox_forest(ctv, feat_cols):
    """Forest plot of TV-Cox standardised HRs (fit on full standardised data)."""
    params = ctv.params_.copy()
    ci_lo  = ctv.confidence_intervals_["95% lower-bound"].copy()
    ci_hi  = ctv.confidence_intervals_["95% upper-bound"].copy()

    hr    = np.exp(params)
    hr_lo = np.exp(ci_lo)
    hr_hi = np.exp(ci_hi)

    # Sort by |HR - 1| descending
    order = (hr - 1).abs().sort_values(ascending=True).index
    hr    = hr[order]
    hr_lo = hr_lo[order]
    hr_hi = hr_hi[order]

    fig, ax = plt.subplots(figsize=(9, max(5, len(hr) * 0.45 + 1.5)))
    y = np.arange(len(hr))
    colors = ["#C0392B" if v > 1 else "#2166AC" for v in hr.values]

    ax.barh(y, hr.values - 1, left=1, color=colors, alpha=0.75, height=0.55)
    ax.errorbar(hr.values, y,
                xerr=[hr.values - hr_lo.values, hr_hi.values - hr.values],
                fmt="none", color="black", capsize=3, lw=1.2)
    ax.axvline(1.0, color="gray", linestyle="--", linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f.replace("_", " ") for f in hr.index], fontsize=8.5)
    ax.set_xlabel("Hazard Ratio (95% CI) — standardised per 1 SD", fontsize=10)
    ax.set_title("Time-Varying Cox — Feature Hazard Ratios\n"
                 "(red = higher risk, blue = lower risk; all features standardised)",
                 fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    savefig(fig, "cnuh_fig12_tvcox_forest")


def fig_dynamic_risk_trajectories(ctv_full, dyn, pat_df, feat_cols, sc):
    """
    Dynamic risk trajectories for selected patients:
    3 event patients (worst/median/best) + 3 censored (long-stay).
    X-axis = hour,  Y-axis = partial hazard (log scale).
    """
    # Select example patients
    ev_patients  = pat_df[pat_df["os_event"] == 1]["Patient"].values
    cen_patients = (pat_df[pat_df["os_event"] == 0]
                    .sort_values("os_time", ascending=False)
                    .head(50)["Patient"].values)

    # Pick 3 event patients: shortest, median, longest survival
    ev_times = pat_df[pat_df["Patient"].isin(ev_patients)].set_index("Patient")["os_time"]
    ev_sel = [
        ev_times.idxmin(),
        ev_times.index[len(ev_times) // 2],
        ev_times.idxmax(),
    ]
    cen_sel = list(cen_patients[:3])

    all_sel  = ev_sel + cen_sel
    ev_set   = set(ev_sel)

    fig, ax  = plt.subplots(figsize=(10, 5.5))
    colors_ev  = ["#C0392B", "#E67E22", "#8B0000"]
    colors_cen = ["#2166AC", "#5DADE2", "#1A5276"]

    for i, pat in enumerate(all_sel):
        rows = dyn[dyn["Patient"] == pat].copy()
        rows[feat_cols] = sc.transform(rows[feat_cols].values)
        rows = rows.sort_values("stop")

        lph = ctv_full.predict_partial_hazard(
            rows[feat_cols + ["Patient", "start", "stop"]]
        ).values
        hours = rows["stop"].values
        is_ev = pat in ev_set
        color = colors_ev[ev_sel.index(pat)] if is_ev else \
                colors_cen[cen_sel.index(pat)]
        label = (f"Event (os_time={int(ev_times[pat])}h)" if is_ev
                 else f"Censored (os_time={int(pat_df[pat_df.Patient==pat].os_time.values[0])}h)")
        ax.plot(hours, lph, color=color, linewidth=1.5,
                linestyle="-" if is_ev else "--",
                label=label, alpha=0.85)

        # Mark event time
        if is_ev:
            ax.axvline(ev_times[pat], color=color, linewidth=0.8,
                       linestyle=":", alpha=0.6)

    ax.set_xlabel("ICU Hour", fontsize=10)
    ax.set_ylabel("Partial Hazard (risk score)", fontsize=10)
    ax.set_title("Dynamic Risk Trajectories — Time-Varying Cox\n"
                 "(solid = event patients, dashed = long-stay censored)",
                 fontweight="bold")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    savefig(fig, "cnuh_fig13_dynamic_risk_trajectories")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 60)
    log.info("CNUH Stage 3: Time-Varying Cox Model")
    log.info("=" * 60)

    # ── Load data ─────────────────────────────────────────────────────────────
    dyn    = pd.read_parquet(DATA / "CNUH_survival_dynamic.parquet")
    pat_df = patient_index(dyn)
    log.info(f"Dynamic rows: {len(dyn):,}  |  Patients: {len(pat_df)}"
             f"  |  Events: {int(pat_df.os_event.sum())}")
    log.info(f"Features: {len(FEAT_COLS)}  |  EPV: {pat_df.os_event.sum()/len(FEAT_COLS):.2f}")

    # Verify columns
    missing = [f for f in FEAT_COLS if f not in dyn.columns]
    if missing:
        log.error(f"Missing feature columns: {missing}")
        return

    # ── Alpha tuning ──────────────────────────────────────────────────────────
    log.info("\n── Tuning TV-Cox penalizer (patient-level 5-fold CV) ──")
    best_alpha, (c_tv, lo_tv, hi_tv, preds_tv) = tune_alpha(
        dyn, pat_df, FEAT_COLS, ALPHA_GRID
    )
    log.info(f"\n  TV-Cox Ridge: C={c_tv:.3f} [{lo_tv:.3f}–{hi_tv:.3f}]  α={best_alpha:.3f}")

    # ── Results table ─────────────────────────────────────────────────────────
    results = pd.DataFrame([
        {"Model": "Stage 1 — Cox-Ridge (admission only, 28 features)",
         "OOF_C": 0.849, "CI_lo": 0.777, "CI_hi": 0.912,
         "n_features": 28, "Best_alpha": 1.0},
        {"Model": "Combined Ridge (admission + trajectory, 148 features)",
         "OOF_C": 0.895, "CI_lo": 0.838, "CI_hi": 0.946,
         "n_features": 148, "Best_alpha": 0.5},
        {"Model": f"TV-Cox Ridge (time-varying, 28 features, α={best_alpha:.2f})",
         "OOF_C": c_tv, "CI_lo": lo_tv, "CI_hi": hi_tv,
         "n_features": 28, "Best_alpha": best_alpha},
    ])
    results.to_csv(TBL_DIR / "cnuh_tvcox_summary.csv", index=False)
    log.info("\n── Model Summary ──")
    log.info("\n" + results[["Model", "OOF_C", "CI_lo", "CI_hi"]].to_string(index=False))

    # ── Full-data fit (on standardised data) ──────────────────────────────────
    log.info("\n── Full-data TV-Cox fit (for coefficients & trajectories) ──")
    dyn_std = dyn.copy()
    sc_full = StandardScaler()
    dyn_std[FEAT_COLS] = sc_full.fit_transform(dyn[FEAT_COLS].values)

    ctv_full = fit_tvcox(dyn_std, FEAT_COLS, best_alpha)
    log.info("\n  TV-Cox Coefficients (HR per 1 SD, standardised):")
    hr_ser  = np.exp(ctv_full.params_).sort_values(ascending=False)
    for feat, hr in hr_ser.items():
        direction = "↑ risk" if hr > 1 else "↓ risk"
        log.info(f"    {feat:<35}  HR={hr:.3f}  {direction}")

    # Save coefficients
    ci_lo = ctv_full.confidence_intervals_["95% lower-bound"]
    ci_hi = ctv_full.confidence_intervals_["95% upper-bound"]
    coef_df = pd.DataFrame({
        "Feature": ctv_full.params_.index,
        "Coeff":   ctv_full.params_.values,
        "HR":      np.exp(ctv_full.params_.values),
        "HR_lo":   np.exp(ci_lo.values),
        "HR_hi":   np.exp(ci_hi.values),
        "p":       ctv_full.summary["p"].values,
    }).sort_values("HR", ascending=False)
    coef_df.to_csv(TBL_DIR / "cnuh_tvcox_coefficients.csv", index=False)
    log.info(f"\n  Saved → cnuh_tvcox_coefficients.csv")

    # ── Figures ───────────────────────────────────────────────────────────────
    log.info("\nGenerating figures ...")
    fig_model_comparison(results)
    fig_tvcox_forest(ctv_full, FEAT_COLS)
    fig_dynamic_risk_trajectories(ctv_full, dyn, pat_df, FEAT_COLS, sc_full)

    log.info("\n" + "=" * 60)
    log.info("Time-varying Cox complete.")
    log.info(f"  Stage 1 (admission):              C=0.849 [0.777–0.912]")
    log.info(f"  Combined Ridge (traj summaries):  C=0.895 [0.838–0.946]")
    log.info(f"  TV-Cox (time-varying, α={best_alpha:.2f}):   C={c_tv:.3f} [{lo_tv:.3f}–{hi_tv:.3f}]")
    if c_tv > 0.895:
        log.info("  ► TV-Cox BEATS trajectory summaries — real-time monitoring adds value")
    elif c_tv > 0.849:
        log.info("  ► TV-Cox improves on admission-only but not on trajectory summaries")
    else:
        log.info("  ► TV-Cox does not improve on admission-only — trajectory summaries sufficient")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
