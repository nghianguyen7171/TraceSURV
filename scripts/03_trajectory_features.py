"""CNUH ICU — Trajectory Feature Extraction  (Stage 2 prep)

Computes per-patient physiological trajectory summaries from the hourly
time series (CNUH_clean.parquet), filtered to TS ≤ os_time per patient.

Feature groups  (120 features total):
  Continuous vitals (SBP, HR, RR, BT, SaO2) — 10 features each = 50
    mean, std, min, max, last, delta, slope,
    mean_first24, mean_last24, late_minus_early
  Continuous labs (13 labs) — 5 features each = 65
    mean, std, last, delta, slope
  Binary labs (Potassium, Chloride, Sodium, WBC Count) — 1 each = 4
    prop_abnormal  (proportion of hours with abnormal flag = 1)
  SaO2 monitoring — 1 feature
    SaO2_prop_measured

Notes:
  • Slope computed via linear regression on TS; requires ≥ 3 obs, else 0.0
  • Window features (first/last 24h) fall back to full-window stats when
    observation window < 24h (9 early-event patients)
  • Binary labs use LOCF-filled values from cleaning step

Outputs:
  data/CNUH_trajectory_features.parquet   — 871 × 122 (Patient + 120 feats + os_time + os_event)
  analysis/tables/cnuh_trajectory_summary.csv

Usage:
  python analysis/06_trajectory_features.py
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
from scipy.stats import linregress

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("cnuh_traj")

ROOT     = Path(__file__).parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR  = ROOT / "analysis" / "figures"
TBL_DIR  = ROOT / "analysis" / "tables"
DPI      = 300

CONTINUOUS_VITALS = ["SBP", "HR", "RR", "BT", "SaO2"]
CONTINUOUS_LABS   = [
    "Total bilirubin", "AST", "ALT", "Total calcium", "Lactate",
    "Alkaline phosphatase", "platelet", "Creatinin", "CRP",
    "Albumin", "Hgb", "BUN", "Total protein",
]
BINARY_LABS = ["Potassium", "Chloride", "Sodium", "WBC Count"]


# ── Feature extraction ────────────────────────────────────────────────────────

def _slope(ts, vals):
    """Linear regression slope; returns 0.0 if < 3 observations."""
    if len(ts) < 3:
        return 0.0
    try:
        slope, *_ = linregress(ts, vals)
        return float(slope) if np.isfinite(slope) else 0.0
    except Exception:
        return 0.0


def _window_mean(ts_arr, vals_arr, t_lo, t_hi):
    """Mean over TS ∈ [t_lo, t_hi]; falls back to full-window mean if empty."""
    mask = (ts_arr >= t_lo) & (ts_arr <= t_hi)
    return np.nanmean(vals_arr[mask]) if mask.any() else np.nanmean(vals_arr)


def extract_patient_features(grp):
    """Compute trajectory features for one patient group (already TS ≤ os_time)."""
    feats = {}
    ts    = grp["TS"].values
    n_obs = len(ts)
    t_max = ts.max()

    # ── Continuous vitals (10 features each) ─────────────────────────────────
    for col in CONTINUOUS_VITALS:
        v = grp[col].values
        feats[f"{col}_mean"]  = np.nanmean(v)
        feats[f"{col}_std"]   = np.nanstd(v)
        feats[f"{col}_min"]   = np.nanmin(v)
        feats[f"{col}_max"]   = np.nanmax(v)
        feats[f"{col}_last"]  = v[-1]
        feats[f"{col}_delta"] = float(v[-1]) - float(v[0])
        feats[f"{col}_slope"] = _slope(ts, v)
        # Window features: first 24h and last 24h
        feats[f"{col}_mean_first24"]      = _window_mean(ts, v, 1, min(24, t_max))
        feats[f"{col}_mean_last24"]       = _window_mean(ts, v, max(1, t_max - 23), t_max)
        feats[f"{col}_late_minus_early"]  = (
            feats[f"{col}_mean_last24"] - feats[f"{col}_mean_first24"]
        )

    # ── Continuous labs (5 features each) ────────────────────────────────────
    for col in CONTINUOUS_LABS:
        v = grp[col].values
        feats[f"{col}_mean"]  = np.nanmean(v)
        feats[f"{col}_std"]   = np.nanstd(v)
        feats[f"{col}_last"]  = v[-1]
        feats[f"{col}_delta"] = float(v[-1]) - float(v[0])
        feats[f"{col}_slope"] = _slope(ts, v)

    # ── Binary labs (1 feature each) ─────────────────────────────────────────
    for col in BINARY_LABS:
        feats[f"{col}_prop_abnormal"] = np.nanmean(grp[col].values)

    # ── SaO2 monitoring rate ──────────────────────────────────────────────────
    feats["SaO2_prop_measured"] = np.nanmean(grp["SaO2_measured"].values)

    return pd.Series(feats)


def extract_all(clean, static):
    log.info("Filtering clean data to TS ≤ os_time per patient ...")
    os_map   = static.set_index("Patient")[["os_time", "os_event"]]
    clean    = clean.merge(os_map.reset_index(), on="Patient", how="left")
    clean_tr = clean[clean["TS"] <= clean["os_time"]].copy()
    log.info(f"  Rows after filter: {len(clean_tr):,}  (was {len(clean):,})")

    log.info("Extracting trajectory features (grouped by Patient) ...")
    traj = (
        clean_tr.sort_values(["Patient", "TS"])
        .groupby("Patient")
        .apply(extract_patient_features, include_groups=False)
        .reset_index()
    )
    # Merge os_time / os_event
    traj = traj.merge(os_map.reset_index(), on="Patient", how="left")

    n_feats = len(traj.columns) - 3   # subtract Patient, os_time, os_event
    log.info(f"  Trajectory features extracted: {n_feats}  |  Patients: {len(traj)}")
    return traj


# ── Summary & figures ─────────────────────────────────────────────────────────

def savefig(fig, name):
    p = FIG_DIR / f"{name}.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info(f"  Saved → {p.name}")


def summarise_features(traj, static):
    """Table: for each trajectory feature, event vs censored median + MW p-value."""
    from scipy.stats import mannwhitneyu
    ev  = traj[traj["os_event"] == 1]
    ce  = traj[traj["os_event"] == 0]
    feat_cols = [c for c in traj.columns if c not in ("Patient", "os_time", "os_event")]

    rows = []
    for col in feat_cols:
        try:
            _, p = mannwhitneyu(ev[col].dropna(), ce[col].dropna(), alternative="two-sided")
        except Exception:
            p = np.nan
        rows.append({
            "Feature":         col,
            "All (median)":    round(traj[col].median(), 4),
            "Event (median)":  round(ev[col].median(), 4),
            "Censored (median)": round(ce[col].median(), 4),
            "p (MW)":          round(p, 4) if np.isfinite(p) else np.nan,
            "Significant":     "Yes" if (np.isfinite(p) and p < 0.05) else "No",
        })

    df = pd.DataFrame(rows).sort_values("p (MW)")
    df.to_csv(TBL_DIR / "cnuh_trajectory_summary.csv", index=False)
    log.info(f"  Significant features (p<0.05): {(df['Significant']=='Yes').sum()} / {len(df)}")
    return df


def fig_top_trajectory_features(summ, traj):
    """Boxplots for top 12 significant trajectory features."""
    sig = summ[summ["Significant"] == "Yes"].head(12)
    if len(sig) == 0:
        log.warning("  No significant features — skipping figure.")
        return

    import matplotlib.patches as mpatches
    ev = traj[traj["os_event"] == 1]
    ce = traj[traj["os_event"] == 0]

    n_cols = 4
    n_rows = int(np.ceil(len(sig) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, n_rows * 3))
    axes = axes.flatten()

    for i, (_, row) in enumerate(sig.iterrows()):
        feat = row["Feature"]
        ax   = axes[i]
        bp   = ax.boxplot([ce[feat].dropna().values, ev[feat].dropna().values],
                          patch_artist=True, widths=0.5,
                          medianprops=dict(color="black", linewidth=1.5))
        bp["boxes"][0].set_facecolor("#2166AC"); bp["boxes"][0].set_alpha(0.7)
        bp["boxes"][1].set_facecolor("#C0392B"); bp["boxes"][1].set_alpha(0.7)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Censored", "Event"], fontsize=8)
        ax.set_title(feat.replace("_", " "), fontweight="bold", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        p = row["p (MW)"]
        ax.text(0.98, 0.98, "p<0.001" if p < 0.001 else f"p={p:.3f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
                color="#C0392B")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Top Trajectory Features — Event vs Censored (CNUH ICU)",
                 fontsize=12, fontweight="bold")
    blue = mpatches.Patch(color="#2166AC", alpha=0.7, label="Censored")
    red  = mpatches.Patch(color="#C0392B", alpha=0.7, label="Event")
    fig.legend(handles=[blue, red], loc="lower right", fontsize=10, frameon=False)
    fig.tight_layout()
    savefig(fig, "cnuh_fig05_top_trajectory_features")


def fig_correlation_with_outcome(summ):
    """Horizontal bar chart: -log10(p) for all significant trajectory features."""
    sig = summ[summ["Significant"] == "Yes"].copy()
    if len(sig) == 0:
        return
    sig = sig.sort_values("p (MW)", ascending=True).head(30)
    sig["neg_log10_p"] = -np.log10(sig["p (MW)"].clip(1e-10))

    fig, ax = plt.subplots(figsize=(8, len(sig) * 0.4 + 1.5))
    colors = ["#C0392B" if p < 0.001 else "#2166AC" for p in sig["p (MW)"]]
    ax.barh(range(len(sig)), sig["neg_log10_p"], color=colors, alpha=0.8, edgecolor="white")
    ax.set_yticks(range(len(sig)))
    ax.set_yticklabels(sig["Feature"].str.replace("_", " "), fontsize=8)
    ax.axvline(-np.log10(0.05), color="gray", linestyle="--", linewidth=1,
               label="p = 0.05")
    ax.set_xlabel("−log₁₀(p)  [Mann-Whitney]", fontsize=10)
    ax.set_title("Trajectory Feature Association with Outcome\n"
                 "(red = p < 0.001,  blue = 0.001 ≤ p < 0.05)",
                 fontweight="bold")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    savefig(fig, "cnuh_fig06_trajectory_pvalues")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 60)
    log.info("CNUH Trajectory Feature Extraction")
    log.info("=" * 60)

    clean  = pd.read_parquet(DATA_DIR / "CNUH_clean.parquet")
    static = pd.read_parquet(DATA_DIR / "CNUH_survival_static.parquet")
    log.info(f"clean: {clean.shape}  |  static: {static.shape}")

    traj = extract_all(clean, static)

    # Save
    out = DATA_DIR / "CNUH_trajectory_features.parquet"
    traj.to_parquet(out, index=False)
    feat_cols = [c for c in traj.columns if c not in ("Patient", "os_time", "os_event")]
    log.info(f"\nSaved → {out.name}  ({traj.shape[0]} patients × {len(feat_cols)} features)")

    # Validate — no NaN allowed
    n_nan = traj[feat_cols].isnull().sum().sum()
    if n_nan > 0:
        log.warning(f"  NaN in trajectory features: {n_nan}")
        log.warning(traj[feat_cols].isnull().sum()[traj[feat_cols].isnull().sum() > 0])
    else:
        log.info("  NaN check: ✓ no missing values")

    # Summary table
    log.info("\nBuilding feature summary table ...")
    summ = summarise_features(traj, static)
    log.info(f"\nTop 15 trajectory features by p-value:")
    log.info("\n" + summ[["Feature","Event (median)","Censored (median)","p (MW)"]].head(15).to_string(index=False))

    # Figures
    log.info("\nGenerating figures ...")
    fig_top_trajectory_features(summ, traj)
    fig_correlation_with_outcome(summ)

    log.info("\n" + "=" * 60)
    log.info("Trajectory extraction complete.")
    log.info(f"  Features: {len(feat_cols)}")
    log.info(f"  Significant (p<0.05): {(summ['Significant']=='Yes').sum()}")
    log.info("Next: 07_ocg_cox.py  (Stage 2 — Cox-LASSO with η_static offset)")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
