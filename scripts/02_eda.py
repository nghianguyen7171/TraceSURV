"""CNUH ICU Dataset — Exploratory Data Analysis

Generates publication-ready figures and summary tables.

Outputs (analysis/figures/, analysis/tables/):
  fig01_km_overall.png
  fig02_km_by_age_group.png
  fig03_km_by_gender.png
  fig04_admission_features_boxplot.png
  fig05_temporal_vitals.png
  fig06_temporal_labs.png
  fig07_correlation_heatmap.png
  fig08_forest_plot_univariable.png
  fig09_sao2_measurement_pattern.png
  fig10_event_timeline.png
  table01_cohort_summary.csv
  table02_admission_features.csv
  table03_univariable_cox.csv

Usage:
  python analysis/04_eda.py
"""

import logging
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "text.color": "black",
    "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
    "font.size": 10,
})

import numpy as np
import pandas as pd
from scipy import stats
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.plotting import add_at_risk_counts
from lifelines.statistics import logrank_test, multivariate_logrank_test

warnings.filterwarnings("ignore")

ROOT      = Path(__file__).parents[1]
DATA_DIR  = ROOT / "data"
FIG_DIR   = ROOT / "analysis" / "figures"
TBL_DIR   = ROOT / "analysis" / "tables"
DPI = 300

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("cnuh_eda")


def savefig(fig, name):
    p = FIG_DIR / f"{name}.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info(f"  Saved → {p.name}")


PALETTE = {"Event": "#C0392B", "Censored": "#2166AC"}
AGE_BINS   = [0, 50, 65, 75, 120]
AGE_LABELS = ["≤50", "51–65", "66–75", ">75"]

CONTINUOUS_FEATS = [
    "SBP", "HR", "RR", "BT", "SaO2",
    "Lactate", "Creatinin", "BUN", "Albumin", "CRP",
    "Hgb", "platelet", "AST", "ALT", "Total bilirubin",
    "Total protein", "Total calcium", "Alkaline phosphatase",
    "Age",
]
BINARY_FEATS = ["Gender", "Potassium", "Chloride", "Sodium", "WBC Count"]


# ── Load ──────────────────────────────────────────────────────────────────────

def load():
    static  = pd.read_parquet(DATA_DIR / "CNUH_survival_static.parquet")
    dynamic = pd.read_parquet(DATA_DIR / "CNUH_survival_dynamic.parquet")
    clean   = pd.read_parquet(DATA_DIR / "CNUH_clean.parquet")
    log.info(f"Loaded: static {static.shape}, dynamic {dynamic.shape}, clean {clean.shape}")
    return static, dynamic, clean


# ── Table 1 — Cohort Summary ──────────────────────────────────────────────────

def table_cohort_summary(static):
    log.info("Building Table 1 — cohort summary ...")
    rows = []

    def fmt_cont(s, e_s, c_s):
        _, p = stats.mannwhitneyu(e_s.dropna(), c_s.dropna(), alternative="two-sided")
        pstr = f"{p:.3f}" if p >= 0.001 else "<0.001"
        return {
            "Variable": s,
            "All (n=871)": f"{static[s].median():.1f} [{static[s].quantile(.25):.1f}–{static[s].quantile(.75):.1f}]",
            "Event (n=41)": f"{e_s.median():.1f} [{e_s.quantile(.25):.1f}–{e_s.quantile(.75):.1f}]",
            "Censored (n=830)": f"{c_s.median():.1f} [{c_s.quantile(.25):.1f}–{c_s.quantile(.75):.1f}]",
            "p-value": pstr,
        }

    ev = static[static["os_event"] == 1]
    ce = static[static["os_event"] == 0]

    for col in ["Age", "os_time", "SBP", "HR", "RR", "BT", "SaO2",
                "Lactate", "Creatinin", "Albumin", "CRP", "BUN"]:
        if col in static.columns:
            rows.append(fmt_cont(col, ev[col], ce[col]))

    # Gender
    for g, lbl in [(0, "Female"), (1, "Male")]:
        n_all = (static["Gender"] == g).sum()
        n_ev  = (ev["Gender"] == g).sum()
        n_ce  = (ce["Gender"] == g).sum()
        rows.append({
            "Variable": f"Gender — {lbl}",
            "All (n=871)": f"{n_all} ({n_all/len(static)*100:.1f}%)",
            "Event (n=41)": f"{n_ev} ({n_ev/len(ev)*100:.1f}%)",
            "Censored (n=830)": f"{n_ce} ({n_ce/len(ce)*100:.1f}%)",
            "p-value": "",
        })

    df = pd.DataFrame(rows)
    df.to_csv(TBL_DIR / "table01_cohort_summary.csv", index=False)
    log.info(f"  Saved → table01_cohort_summary.csv")
    return df


# ── Fig 1 — KM Overall ───────────────────────────────────────────────────────

def fig_km_overall(static):
    log.info("Fig 1 — KM overall ...")
    fig, ax = plt.subplots(figsize=(8, 6))

    kmf = KaplanMeierFitter()
    kmf.fit(static["os_time"], static["os_event"], label=f"All patients (n=871)")
    kmf.plot_survival_function(ax=ax, color="#2166AC", linewidth=2, ci_show=True)
    add_at_risk_counts(kmf, ax=ax, fontsize=9)

    ax.set_xlabel("Time (hours from ICU admission)", fontsize=11)
    ax.set_ylabel("Event-free probability", fontsize=11)
    ax.set_title("Overall Survival — CNUH ICU (CPR/Intubation Endpoint)", fontweight="bold")
    ax.set_xlim(0, 105)
    ax.spines[["top", "right"]].set_visible(False)

    # Annotate median
    med = kmf.median_survival_time_
    if not np.isinf(med):
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.text(0.02, 0.52, f"Median = {med:.0f}h", transform=ax.transAxes, fontsize=9, color="gray")

    fig.tight_layout(rect=[0, 0.08, 1, 1])
    savefig(fig, "fig01_km_overall")


# ── Fig 2 — KM by Age Group ──────────────────────────────────────────────────

def fig_km_age_group(static):
    log.info("Fig 2 — KM by age group ...")
    s = static.copy()
    s["age_group"] = pd.cut(s["Age"], bins=AGE_BINS, labels=AGE_LABELS)

    colors = ["#2166AC", "#4DAF4A", "#FF7F00", "#C0392B"]
    fig, ax = plt.subplots(figsize=(9, 6))
    kmfs = []
    for lbl, col in zip(AGE_LABELS, colors):
        sub = s[s["age_group"] == lbl]
        kmf = KaplanMeierFitter()
        kmf.fit(sub["os_time"], sub["os_event"],
                label=f"{lbl} (n={len(sub)}, ev={sub['os_event'].sum()})")
        kmf.plot_survival_function(ax=ax, color=col, linewidth=1.8, ci_show=False)
        kmfs.append(kmf)

    add_at_risk_counts(*kmfs, ax=ax, fontsize=8)

    # Log-rank
    res = multivariate_logrank_test(s["os_time"], s["age_group"], s["os_event"])
    ax.text(0.98, 0.97, f"Log-rank p = {res.p_value:.3e}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

    ax.set_xlabel("Time (hours)", fontsize=11)
    ax.set_ylabel("Event-free probability", fontsize=11)
    ax.set_title("Survival by Age Group — CNUH ICU", fontweight="bold")
    ax.set_xlim(0, 105)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    savefig(fig, "fig02_km_by_age_group")


# ── Fig 3 — KM by Gender ─────────────────────────────────────────────────────

def fig_km_gender(static):
    log.info("Fig 3 — KM by gender ...")
    fig, ax = plt.subplots(figsize=(8, 6))
    kmfs = []
    for gval, glbl, gcol in [(0, "Female", "#C0392B"), (1, "Male", "#2166AC")]:
        sub = static[static["Gender"] == gval]
        kmf = KaplanMeierFitter()
        kmf.fit(sub["os_time"], sub["os_event"],
                label=f"{glbl} (n={len(sub)}, ev={sub['os_event'].sum()})")
        kmf.plot_survival_function(ax=ax, color=gcol, linewidth=2, ci_show=True)
        kmfs.append(kmf)

    add_at_risk_counts(*kmfs, ax=ax, fontsize=9)

    res = logrank_test(
        static[static["Gender"]==0]["os_time"], static[static["Gender"]==1]["os_time"],
        static[static["Gender"]==0]["os_event"], static[static["Gender"]==1]["os_event"]
    )
    ax.text(0.98, 0.97, f"Log-rank p = {res.p_value:.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))

    ax.set_xlabel("Time (hours)", fontsize=11)
    ax.set_ylabel("Event-free probability", fontsize=11)
    ax.set_title("Survival by Gender — CNUH ICU", fontweight="bold")
    ax.set_xlim(0, 105)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    savefig(fig, "fig03_km_by_gender")


# ── Fig 4 — Admission Features: Event vs Censored ────────────────────────────

def fig_admission_boxplots(static):
    log.info("Fig 4 — Admission feature distributions ...")
    feats = ["Age", "SBP", "HR", "RR", "BT", "SaO2",
             "Lactate", "Creatinin", "Albumin", "CRP", "BUN", "Hgb"]
    feats = [f for f in feats if f in static.columns]

    ev  = static[static["os_event"] == 1]
    ce  = static[static["os_event"] == 0]

    n_cols = 4
    n_rows = int(np.ceil(len(feats) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, n_rows * 3))
    axes = axes.flatten()

    for i, feat in enumerate(feats):
        ax = axes[i]
        data = [ce[feat].dropna().values, ev[feat].dropna().values]
        bp = ax.boxplot(data, patch_artist=True, widths=0.5, notch=False,
                        medianprops=dict(color="black", linewidth=1.5))
        bp["boxes"][0].set_facecolor("#2166AC"); bp["boxes"][0].set_alpha(0.7)
        bp["boxes"][1].set_facecolor("#C0392B"); bp["boxes"][1].set_alpha(0.7)

        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Censored\n(n=830)", "Event\n(n=41)"], fontsize=8)
        ax.set_title(feat, fontweight="bold", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

        # Mann-Whitney p
        _, p = stats.mannwhitneyu(ce[feat].dropna(), ev[feat].dropna(), alternative="two-sided")
        ax.text(0.98, 0.98, f"p={p:.3f}" if p >= 0.001 else "p<0.001",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
                color="#C0392B" if p < 0.05 else "gray")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Admission Feature Distributions — Event vs Censored (CNUH ICU)",
                 fontsize=12, fontweight="bold")
    blue_patch  = mpatches.Patch(color="#2166AC", alpha=0.7, label="Censored")
    red_patch   = mpatches.Patch(color="#C0392B", alpha=0.7, label="Event")
    fig.legend(handles=[blue_patch, red_patch], loc="lower right", fontsize=10, frameon=False)
    fig.tight_layout()
    savefig(fig, "fig04_admission_features_boxplot")


# ── Fig 5 — Temporal Vital Signs ─────────────────────────────────────────────

def fig_temporal_vitals(clean, static):
    log.info("Fig 5 — Temporal vital signs ...")
    event_pats    = static[static["os_event"] == 1]["Patient"].tolist()
    censored_pats = static[static["os_event"] == 0]["Patient"].tolist()

    vitals = ["SBP", "HR", "RR", "SaO2"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    axes = axes.flatten()

    for ax, col in zip(axes, vitals):
        for pids, label, color in [
            (censored_pats, "Censored", "#2166AC"),
            (event_pats,    "Event",    "#C0392B"),
        ]:
            sub = clean[clean["Patient"].isin(pids)].groupby("TS")[col].agg(["mean", "sem"])
            ax.fill_between(sub.index, sub["mean"] - sub["sem"],
                            sub["mean"] + sub["sem"], alpha=0.15, color=color)
            ax.plot(sub.index, sub["mean"], color=color, linewidth=1.8,
                    label=f"{label} (n={len(pids)})")

        ax.set_xlabel("Time (hours)", fontsize=10)
        ax.set_ylabel(col, fontsize=10)
        ax.set_title(col, fontweight="bold")
        ax.legend(frameon=False, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Vital Signs Over Time — Event vs Censored (CNUH ICU)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    savefig(fig, "fig05_temporal_vitals")


# ── Fig 6 — Temporal Labs (Lactate, Creatinine, Albumin, CRP) ────────────────

def fig_temporal_labs(clean, static):
    log.info("Fig 6 — Temporal labs ...")
    event_pats    = static[static["os_event"] == 1]["Patient"].tolist()
    censored_pats = static[static["os_event"] == 0]["Patient"].tolist()

    labs = ["Lactate", "Creatinin", "Albumin", "CRP"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    axes = axes.flatten()

    for ax, col in zip(axes, labs):
        for pids, label, color in [
            (censored_pats, "Censored", "#2166AC"),
            (event_pats,    "Event",    "#C0392B"),
        ]:
            sub = clean[clean["Patient"].isin(pids)].groupby("TS")[col].agg(["mean", "sem"])
            ax.fill_between(sub.index, sub["mean"] - sub["sem"],
                            sub["mean"] + sub["sem"], alpha=0.15, color=color)
            ax.plot(sub.index, sub["mean"], color=color, linewidth=1.8, label=label)

        ax.set_xlabel("Time (hours)", fontsize=10)
        ax.set_ylabel(col, fontsize=10)
        ax.set_title(col, fontweight="bold")
        ax.legend(frameon=False, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Key Lab Markers Over Time — Event vs Censored (CNUH ICU)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    savefig(fig, "fig06_temporal_labs")


# ── Fig 7 — Correlation Heatmap (admission features) ─────────────────────────

def fig_correlation(static):
    log.info("Fig 7 — Correlation heatmap ...")
    import seaborn as sns

    feats = [c for c in CONTINUOUS_FEATS if c in static.columns]
    corr = static[feats].corr(method="spearman")

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, square=True, linewidths=0.3,
                annot_kws={"size": 7}, ax=ax, cbar_kws={"shrink": 0.6})
    ax.set_title("Spearman Correlation — Admission Features (CNUH ICU)",
                 fontweight="bold", fontsize=12, pad=15)
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    savefig(fig, "fig07_correlation_heatmap")


# ── Fig 8 — Univariable Cox Forest Plot ──────────────────────────────────────

def fig_univariable_cox(static):
    log.info("Fig 8 — Univariable Cox forest plot ...")
    feats = [
        "Age", "Gender", "SBP", "HR", "RR", "BT", "SaO2",
        "Lactate", "Creatinin", "Albumin", "CRP", "BUN", "Hgb",
        "platelet", "AST", "Potassium", "Sodium", "WBC Count",
    ]
    feats = [f for f in feats if f in static.columns]

    results = []
    for feat in feats:
        try:
            sub = static[[feat, "os_time", "os_event"]].dropna()
            cph = CoxPHFitter(penalizer=0.01)
            cph.fit(sub, duration_col="os_time", event_col="os_event")
            s = cph.summary
            hr  = float(s["exp(coef)"].iloc[0])
            lo  = float(s["exp(coef) lower 95%"].iloc[0])
            hi  = float(s["exp(coef) upper 95%"].iloc[0])
            p   = float(s["p"].iloc[0])
            results.append({"feature": feat, "HR": hr, "CI_low": lo, "CI_high": hi, "p": p})
        except Exception as e:
            log.warning(f"  Cox failed for {feat}: {e}")

    df_res = pd.DataFrame(results).sort_values("HR", ascending=True)
    df_res.to_csv(TBL_DIR / "table03_univariable_cox.csv", index=False)

    # Plot
    fig, ax = plt.subplots(figsize=(8, len(df_res) * 0.45 + 1.5))
    y_pos = range(len(df_res))

    colors = ["#C0392B" if p < 0.05 else "#7F8C8D" for p in df_res["p"]]
    ax.barh(y_pos, np.log(df_res["HR"]), xerr=[
        np.log(df_res["HR"]) - np.log(df_res["CI_low"]),
        np.log(df_res["CI_high"]) - np.log(df_res["HR"]),
    ], color=colors, alpha=0.8, height=0.6, ecolor="black", capsize=3)

    ax.set_yticks(y_pos)
    def _label(r):
        pstr = "<0.001" if r["p"] < 0.001 else f"{r['p']:.3f}"
        return f"{r['feature']}  (HR={r['HR']:.2f}, p={pstr})"
    ax.set_yticklabels([_label(r) for _, r in df_res.iterrows()], fontsize=8.5)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("log Hazard Ratio (95% CI)", fontsize=10)
    ax.set_title("Univariable Cox — CNUH ICU\n(red = p < 0.05)", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    savefig(fig, "fig08_forest_plot_univariable")
    return df_res


# ── Fig 9 — SaO2 Measurement Pattern ────────────────────────────────────────

def fig_sao2_pattern(clean, static):
    log.info("Fig 9 — SaO2 measurement pattern over time ...")
    event_pats    = static[static["os_event"] == 1]["Patient"].tolist()
    censored_pats = static[static["os_event"] == 0]["Patient"].tolist()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: % patients with real SaO2 reading at each TS
    ax = axes[0]
    for pids, label, color in [
        (censored_pats, "Censored", "#2166AC"),
        (event_pats,    "Event",    "#C0392B"),
    ]:
        sub = clean[clean["Patient"].isin(pids)].groupby("TS")["SaO2_measured"].mean() * 100
        ax.plot(sub.index, sub.values, color=color, linewidth=1.8, label=label)
    ax.set_xlabel("Hour", fontsize=10)
    ax.set_ylabel("% patients with real SaO2 reading", fontsize=10)
    ax.set_title("SaO2 Measurement Rate Over Time", fontweight="bold")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    # Right: SaO2 value for patients who WERE measured
    ax = axes[1]
    for pids, label, color in [
        (censored_pats, "Censored", "#2166AC"),
        (event_pats,    "Event",    "#C0392B"),
    ]:
        sub = clean[(clean["Patient"].isin(pids)) & (clean["SaO2_measured"] == 1)]
        grp = sub.groupby("TS")["SaO2"].agg(["mean", "sem"])
        ax.fill_between(grp.index, grp["mean"] - grp["sem"],
                        grp["mean"] + grp["sem"], alpha=0.15, color=color)
        ax.plot(grp.index, grp["mean"], color=color, linewidth=1.8, label=label)
    ax.set_xlabel("Hour", fontsize=10)
    ax.set_ylabel("SaO2 (%) when measured", fontsize=10)
    ax.set_title("SaO2 Values (measured rows only)", fontweight="bold")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("SaO2 Monitoring Patterns — CNUH ICU", fontsize=12, fontweight="bold")
    fig.tight_layout()
    savefig(fig, "fig09_sao2_measurement_pattern")


# ── Fig 10 — Event Timeline ──────────────────────────────────────────────────

def fig_event_timeline(static):
    log.info("Fig 10 — Event timeline (when events occur) ...")
    ev = static[static["os_event"] == 1].copy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: histogram of event timing
    ax = axes[0]
    ax.hist(ev["os_time"], bins=20, color="#C0392B", alpha=0.8, edgecolor="white")
    ax.axvline(ev["os_time"].median(), color="black", linestyle="--", linewidth=1.5,
               label=f"Median = {ev['os_time'].median():.0f}h")
    ax.set_xlabel("Hour of event (CPR/Intubation)", fontsize=10)
    ax.set_ylabel("Number of patients", fontsize=10)
    ax.set_title(f"Event Timing Distribution (n={len(ev)})", fontweight="bold")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    # Right: scatter — event time vs Age, colored by gender
    ax = axes[1]
    for g, lbl, col in [(0, "Female", "#C0392B"), (1, "Male", "#2166AC")]:
        sub = ev[ev["Gender"] == g]
        ax.scatter(sub["os_time"], sub["Age"], color=col, alpha=0.8,
                   label=f"{lbl} (n={len(sub)})", s=60, edgecolors="white", linewidth=0.5)
    ax.set_xlabel("Hour of event", fontsize=10)
    ax.set_ylabel("Age (years)", fontsize=10)
    ax.set_title("Event Timing vs Age", fontweight="bold")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Clinical Deterioration Event Timeline — CNUH ICU",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    savefig(fig, "fig10_event_timeline")


# ── Table 2 — Admission Feature Stats ─────────────────────────────────────────

def table_admission_features(static):
    log.info("Building Table 2 — admission feature stats ...")
    ev = static[static["os_event"] == 1]
    ce = static[static["os_event"] == 0]
    rows = []
    for col in CONTINUOUS_FEATS:
        if col not in static.columns:
            continue
        _, p = stats.mannwhitneyu(ev[col].dropna(), ce[col].dropna(), alternative="two-sided")
        rows.append({
            "Feature": col,
            "All — median [IQR]": f"{static[col].median():.1f} [{static[col].quantile(.25):.1f}–{static[col].quantile(.75):.1f}]",
            "Event — median [IQR]": f"{ev[col].median():.1f} [{ev[col].quantile(.25):.1f}–{ev[col].quantile(.75):.1f}]",
            "Censored — median [IQR]": f"{ce[col].median():.1f} [{ce[col].quantile(.25):.1f}–{ce[col].quantile(.75):.1f}]",
            "p (Mann-Whitney)": f"{p:.3f}" if p >= 0.001 else "<0.001",
            "Significant": "Yes" if p < 0.05 else "No",
        })
    df = pd.DataFrame(rows)
    df.to_csv(TBL_DIR / "table02_admission_features.csv", index=False)
    log.info("  Saved → table02_admission_features.csv")
    return df


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 55)
    log.info("CNUH ICU — Exploratory Data Analysis")
    log.info("=" * 55)

    static, dynamic, clean = load()

    table_cohort_summary(static)
    table_admission_features(static)

    fig_km_overall(static)
    fig_km_age_group(static)
    fig_km_gender(static)
    fig_admission_boxplots(static)
    fig_temporal_vitals(clean, static)
    fig_temporal_labs(clean, static)
    fig_correlation(static)
    fig_univariable_cox(static)
    fig_sao2_pattern(clean, static)
    fig_event_timeline(static)

    log.info("=" * 55)
    log.info("EDA complete. Outputs:")
    for f in sorted(FIG_DIR.glob("*.png")):
        log.info(f"  {f.name}")
    for f in sorted(TBL_DIR.glob("table0*.csv")):
        log.info(f"  {f.name}")


if __name__ == "__main__":
    main()
