"""CNUH ICU — Calibration & Decision Curve Analysis

Evaluates clinical utility at two horizons: 48h (primary) and 72h (secondary).

Models:
  Stage 1: Cox-Ridge on 28 admission features  (C=0.849)
  TV-Cox:  CoxTimeVaryingFitter, 28 features   (C=0.900)
           → Calibration uses admission-row features with TV-Cox β
             (principled fixed-horizon prediction from the TV-Cox coefficients)

Calibration method:
  • Use all 871 patients; KM handles censoring within each quantile group
  • Tertile groups at 48h (20 events → ~7/group), quintiles at 72h (33 events → ~7/group)
  • Calibration slope (OLS) and E-avg reported per model × horizon
  • Stage 1 fit on raw features (better spread); TV-Cox on standardised features

DCA (48h primary horizon):
  • IPCW-corrected net benefit (Robins & Rotnitzky 1992)
  • Threshold 0.5%–12% (matched to base event rate ~2.3% at 48h)
  • Curves: Stage 1, TV-Cox, treat-all, treat-none

Outputs:
  analysis/tables/cnuh_calibration_summary.csv
  analysis/figures/cnuh_fig14_calibration.png
  analysis/figures/cnuh_fig15_dca.png

Usage:
  python analysis/09_calibration_dca.py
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
from lifelines import CoxPHFitter, CoxTimeVaryingFitter, KaplanMeierFitter
from scipy.stats import linregress
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("cnuh_caldca")

ROOT    = Path(__file__).parents[1]
DATA    = ROOT / "data"
FIG_DIR = ROOT / "analysis" / "figures"
TBL_DIR = ROOT / "analysis" / "tables"
DPI     = 300

SEED = 42

FEAT_COLS = [
    "Age", "Gender", "SBP", "BT", "RR", "HR", "SaO2", "SaO2_measured",
    "Total bilirubin", "AST", "ALT", "Total calcium", "Lactate",
    "Alkaline phosphatase", "platelet", "Creatinin", "CRP",
    "Albumin", "Hgb", "BUN", "Total protein",
    "Potassium", "Chloride", "Sodium",
    "Potassium_missing", "Chloride_missing", "Sodium_missing", "Glucose_missing",
]

# horizon → number of calibration groups
CAL_HORIZONS = {48: 3, 72: 5}   # 48h: tertiles (20 events), 72h: quintiles (33 events)


# ── Survival probability helpers ──────────────────────────────────────────────

def stage1_risk(cph, static, t_star):
    """Predicted risk 1 - S_hat(t_star) from Stage 1 Cox (raw features, no standardisation)."""
    sf      = cph.predict_survival_function(static[FEAT_COLS])
    # sf: rows=event times, columns=row index of static (0..870)
    sf_at_t = sf.loc[sf.index <= t_star].iloc[-1]    # last KM step ≤ t_star
    risk    = 1.0 - sf_at_t.values                   # aligned with static row order
    return pd.Series(risk, index=static["Patient"].values, name="risk")


def tvcox_admission_risk(ctv, dyn_std, t_star):
    """
    Fixed-horizon risk from TV-Cox using ADMISSION features only.

    For principled fixed-horizon calibration, we apply TV-Cox coefficients β to the
    admission row (start=0, stop=1) of each patient, combined with the Breslow
    baseline cumulative hazard H0(t*):

        risk_hat(t*) = 1 - exp(-H0(t*) × lph_admission)

    This gives the TV-Cox model's 48h / 72h prediction conditional on admission features.
    """
    bch    = ctv.baseline_cumulative_hazard_["baseline hazard"]
    H0_times  = bch.index.values.astype(float)
    H0_values = bch.values.ravel()
    H0_at_t   = float(np.interp(t_star, H0_times, H0_values,
                                left=0.0, right=H0_values[-1]))

    adm = dyn_std[dyn_std["start"] == 0].copy()
    lph = ctv.predict_partial_hazard(
        adm[FEAT_COLS + ["Patient", "start", "stop"]]
    ).values

    risk = 1.0 - np.exp(-H0_at_t * lph)
    return pd.Series(risk, index=adm["Patient"].values, name="risk")


# ── Calibration ───────────────────────────────────────────────────────────────

def _km_event_prob(os_time, os_event, t_star):
    """KM P(T ≤ t_star) with 95% CI (Greenwood) in one group."""
    kmf = KaplanMeierFitter()
    kmf.fit(os_time, os_event)
    sf = float(kmf.survival_function_at_times([t_star]).iloc[0])
    # CI
    ci = kmf.confidence_interval_survival_function_
    idx = min(
        np.searchsorted(ci.index, t_star, side="right") - 1,
        len(ci) - 1,
    )
    idx = max(idx, 0)
    lo_sf = float(ci.iloc[idx, 0])
    hi_sf = float(ci.iloc[idx, 1])
    return 1 - sf, 1 - hi_sf, 1 - lo_sf


def calibrate(pat_df, t_star, n_groups, model_label):
    """
    Quantile calibration at t_star using all patients (KM handles censoring).

    pat_df : Patient, os_time, os_event, risk  (risk aligned by Patient)
    Returns (cal_df, slope, e_avg).
    """
    n_events = int(((pat_df.os_time <= t_star) & (pat_df.os_event == 1)).sum())
    log.info(f"  [{model_label} @ {t_star}h]  n={len(pat_df)},  events≤t*={n_events}")

    cal = pat_df.copy()
    cal["group"] = pd.qcut(cal["risk"], n_groups, labels=False, duplicates="drop")
    n_actual = cal["group"].nunique()

    rows = []
    for g, grp in cal.groupby("group"):
        obs, lo, hi = _km_event_prob(grp["os_time"], grp["os_event"], t_star)
        n_ev = int(((grp.os_time <= t_star) & (grp.os_event == 1)).sum())
        rows.append({
            "group":     int(g),
            "n":         len(grp),
            "n_events":  n_ev,
            "mean_pred": grp["risk"].mean(),
            "obs_risk":  obs,
            "obs_lo":    lo,
            "obs_hi":    hi,
        })
        log.info(f"    group {g}: n={len(grp)}, n_ev={n_ev},"
                 f" pred={grp['risk'].mean():.4f}, obs={obs:.4f}")

    df = pd.DataFrame(rows)

    # Calibration slope and E-avg (only if ≥2 groups have non-zero obs_risk)
    nonzero = df[df["obs_risk"] > 0]
    if len(nonzero) >= 2:
        slope, intercept, *_ = linregress(df["mean_pred"], df["obs_risk"])
    else:
        slope, intercept = np.nan, np.nan
        log.warning("    Too few non-zero observed risks for slope estimate")

    e_avg = (df["mean_pred"] - df["obs_risk"]).abs().mean()
    log.info(f"    slope={slope:.3f},  E-avg={e_avg:.4f}")
    return df, slope, e_avg


# ── DCA ───────────────────────────────────────────────────────────────────────

def _ipcw_weights(os_time, os_event, t_star):
    """IPCW: Y (event by t*) and weight per patient."""
    kmf_c = KaplanMeierFitter()
    kmf_c.fit(os_time, 1 - os_event)                 # censoring KM
    G_t   = kmf_c.survival_function_
    G_idx = G_t.index.values.astype(float)
    G_val = G_t.values.ravel()

    def G(t):
        return float(np.interp(t, G_idx, G_val, left=1.0, right=G_val[-1]))

    n = len(os_time)
    Y = np.full(n, np.nan)
    W = np.full(n, np.nan)
    for i in range(n):
        ti, ei = float(os_time.iloc[i]), int(os_event.iloc[i])
        if ti > t_star:
            Y[i], W[i] = 0.0, 1.0
        elif ti <= t_star and ei == 1:
            g = max(G(ti), 1e-6)
            Y[i], W[i] = 1.0, 1.0 / g
    return Y, W


def _net_benefit(risk, Y, W, threshold, n_total):
    mask = ~np.isnan(Y)
    r, y, w = risk[mask], Y[mask], W[mask]
    treat = (r > threshold).astype(float)
    nb    = float(np.sum(treat * (y - threshold / (1 - threshold) * (1 - y)) * w) / n_total)
    return nb


def dca(pat_df, t_star, model_risks, n_thresh=60, thresh_max=0.12):
    """IPCW-corrected DCA. model_risks: {label: np.array aligned with pat_df}."""
    thresholds = np.linspace(0.005, thresh_max, n_thresh)
    Y, W = _ipcw_weights(pat_df["os_time"], pat_df["os_event"], t_star)
    n    = len(pat_df)

    rows = []
    for pt in thresholds:
        row = {"threshold": pt}
        row["Treat all"]  = _net_benefit(np.ones(n), Y, W, pt, n)
        row["Treat none"] = 0.0
        for label, risk in model_risks.items():
            row[label] = _net_benefit(risk, Y, W, pt, n)
        rows.append(row)
    return pd.DataFrame(rows)


def dca_bootstrap(pat_df, t_star, model_risks, n_boot=500, n_thresh=60,
                  thresh_max=0.12, seed=42):
    """
    Bootstrap 95% CI for IPCW-corrected DCA curves.

    Returns
    -------
    thresholds : np.ndarray  shape (n_thresh,)
    ci         : dict  {model_name: (lo, hi)} each shape (n_thresh,)
                 Also includes key "Treat all".
    """
    thresholds  = np.linspace(0.005, thresh_max, n_thresh)
    model_names = list(model_risks.keys())
    all_keys    = model_names + ["Treat all"]
    rng         = np.random.default_rng(seed)
    n           = len(pat_df)

    boot_nb = {k: np.full((n_boot, len(thresholds)), np.nan) for k in all_keys}

    for b in range(n_boot):
        idx      = rng.integers(0, n, size=n)
        boot_pat = pat_df.iloc[idx].reset_index(drop=True)
        boot_risks = {m: r[idx] for m, r in model_risks.items()}

        try:
            Y, W = _ipcw_weights(boot_pat["os_time"], boot_pat["os_event"], t_star)
        except Exception:
            continue   # degenerate resample (e.g. 0 events); skip

        for ti, pt in enumerate(thresholds):
            boot_nb["Treat all"][b, ti] = _net_benefit(np.ones(n), Y, W, pt, n)
            for m, r in boot_risks.items():
                boot_nb[m][b, ti] = _net_benefit(r, Y, W, pt, n)

    ci = {}
    for k in all_keys:
        lo = np.nanpercentile(boot_nb[k], 2.5,  axis=0)
        hi = np.nanpercentile(boot_nb[k], 97.5, axis=0)
        ci[k] = (lo, hi)

    n_valid = int(np.sum(~np.isnan(boot_nb["Treat all"][:, 0])))
    log.info(f"  Bootstrap CI done  (n_boot={n_boot}, valid={n_valid}/{n_boot})")
    return thresholds, ci, boot_nb


# ── Figures ───────────────────────────────────────────────────────────────────

def savefig(fig, name):
    p = FIG_DIR / f"{name}.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info(f"  Saved → {p.name}")


def fig_calibration(cal_results):
    """
    2×2 calibration grid: rows = t_star (48, 72), cols = model (Stage1, TV-Cox).
    cal_results: {(t_star, label): (df, slope, e_avg)}
    """
    t_stars = sorted(set(k[0] for k in cal_results))
    labels  = ["Stage 1 Cox-Ridge", "TV-Cox Ridge"]
    colors  = {"Stage 1 Cox-Ridge": "#8B4513", "TV-Cox Ridge": "#C0392B"}

    fig, axes = plt.subplots(len(t_stars), len(labels),
                              figsize=(5.5 * len(labels), 4.5 * len(t_stars)))
    if len(t_stars) == 1:
        axes = axes[np.newaxis, :]

    for ri, t_star in enumerate(t_stars):
        for ci, label in enumerate(labels):
            ax = axes[ri, ci]
            cal, slope, e_avg = cal_results[(t_star, label)]
            color = colors[label]

            ax.errorbar(cal["mean_pred"], cal["obs_risk"],
                        yerr=[cal["obs_risk"] - cal["obs_lo"],
                              cal["obs_hi"] - cal["obs_risk"]],
                        fmt="o", color=color, markersize=8,
                        capsize=4, linewidth=1.5, label=label, zorder=3)

            xmax = max(cal["mean_pred"].max(), cal["obs_hi"].max()) * 1.2
            ax.plot([0, xmax], [0, xmax], "k--", linewidth=1, alpha=0.45,
                    label="Ideal calibration")

            for _, row in cal.iterrows():
                ax.annotate(f"n={row['n']}\n({row['n_events']} ev)",
                            (row["mean_pred"], row["obs_risk"]),
                            textcoords="offset points", xytext=(5, 4), fontsize=7)

            slope_str = f"{slope:.2f}" if np.isfinite(slope) else "n/a"
            ax.set_title(f"{label}  |  t = {t_star}h\n"
                         f"slope={slope_str},  E-avg={e_avg:.3f}",
                         fontweight="bold", fontsize=9)
            ax.set_xlabel(f"Mean predicted risk (t={t_star}h)", fontsize=9)
            ax.set_ylabel(f"KM-observed event rate (t={t_star}h)", fontsize=9)
            ax.set_xlim(left=0.0)
            ax.set_ylim(bottom=0.0)
            ax.legend(fontsize=8, frameon=False)
            ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Calibration: Predicted vs KM-Observed Event Probability\n"
                 "CNUH ICU — Stage 1 Cox vs TV-Cox",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    savefig(fig, "cnuh_fig14_calibration")


def fig_dca(dca_df, t_star, base_rate=None, ci=None):
    """
    DCA curves at t_star with optional bootstrap 95% CI ribbons.

    Parameters
    ----------
    dca_df    : DataFrame from dca()
    t_star    : int
    base_rate : float or None  — base-event-rate for vertical annotation
    ci        : dict or None   — output of dca_bootstrap(): {model: (lo, hi)}
    """
    model_cols = [c for c in dca_df.columns
                  if c not in ("threshold", "Treat all", "Treat none")]

    thresh_pct = dca_df["threshold"] * 100

    MODEL_STYLE = {
        "TraceSURV":       ("#D62728", "-",  2.5),
        "XGBoost-AFT":     ("#1F77B4", "-",  2.0),
        "Dynamic-DeepHit": ("#FF7F0E", "--", 2.0),
        "Cox-Ridge":       ("#17BECF", ":",  1.8),
    }
    # ribbon alpha per model (TraceSURV slightly more opaque)
    RIBBON_ALPHA = {
        "TraceSURV":       0.18,
        "XGBoost-AFT":     0.14,
        "Dynamic-DeepHit": 0.14,
        "Cox-Ridge":       0.14,
    }

    # Y bounds: use model curves only (Treat all CI can be very wide with few events)
    model_vals = dca_df[model_cols].values.ravel()
    treat_all_vals = dca_df["Treat all"].values.ravel()
    if ci is not None:
        # include model CI hi/lo (exclude Treat all CI which inflates bounds)
        model_ci_hi = np.concatenate([hi for m, (lo, hi) in ci.items() if m != "Treat all"])
        model_ci_lo = np.concatenate([lo for m, (lo, hi) in ci.items() if m != "Treat all"])
        y_max = float(np.nanmax(np.concatenate([model_vals, treat_all_vals,
                                                model_ci_hi]))) * 1.10
        y_min = min(float(np.nanmin(np.concatenate([model_vals, model_ci_lo]))),
                    -0.002) * 1.5
    else:
        y_max = float(np.nanmax(np.concatenate([model_vals, treat_all_vals]))) * 1.08
        y_min = min(float(np.nanmin(model_vals)), -0.002) * 1.5

    fig, ax = plt.subplots(figsize=(9, 5.5))

    # ── Background regions ────────────────────────────────────────────
    ax.axvspan(2, 11, color="#EBF5FB", alpha=0.7, zorder=0)
    ax.axhspan(y_min, 0, color="#FDECEA", alpha=0.5, zorder=0)

    # ── Reference lines ───────────────────────────────────────────────
    ax.plot(thresh_pct, dca_df["Treat all"],
            color="#888888", linewidth=1.3, linestyle="--",
            label="Treat all", zorder=2)
    ax.axhline(0, color="black", linewidth=1.0, linestyle="-",
               label="Treat none", zorder=2)

    # ── CI ribbons (drawn before lines so lines sit on top) ───────────
    if ci is not None:
        for col in model_cols:
            if col not in ci:
                continue
            color, _, _ = MODEL_STYLE.get(col, ("#7F7F7F", "-", 1.5))
            alpha       = RIBBON_ALPHA.get(col, 0.14)
            lo, hi      = ci[col]
            ax.fill_between(thresh_pct, lo, hi,
                            color=color, alpha=alpha, zorder=3)

    # ── Model curves ──────────────────────────────────────────────────
    for col in model_cols:
        color, ls, lw = MODEL_STYLE.get(col, ("#7F7F7F", "-", 1.5))
        ax.plot(thresh_pct, dca_df[col],
                color=color, linewidth=lw, linestyle=ls,
                label=col, zorder=4)

    # ── Base-rate annotation ──────────────────────────────────────────
    if base_rate is not None:
        br_pct = base_rate * 100
        ax.axvline(br_pct, color="#444444", linewidth=1.1,
                   linestyle="--", alpha=0.8, zorder=5)
        ax.text(br_pct + 0.18, y_max * 0.97,
                f"Base rate\n{br_pct:.1f}\u2009%",
                fontsize=8.5, color="#444444", va="top",
                ha="left", linespacing=1.4)

    # ── Region labels ─────────────────────────────────────────────────
    ax.text(6.3, y_min * 0.55,
            "Clinical decision\nrange (2–11\u2009%)",
            fontsize=7.5, color="#2471A3", ha="center",
            style="italic", va="bottom")
    ax.text(thresh_pct.max() * 0.97, y_min * 0.55,
            "Net harm\nzone",
            fontsize=7.5, color="#C0392B", ha="right",
            style="italic", va="bottom")

    # ── Axes & decoration ─────────────────────────────────────────────
    ax.set_xlabel("Threshold probability (%)", fontsize=11)
    ax.set_ylabel("Net benefit", fontsize=11)
    ci_label = "  |  95% CI bootstrap" if ci is not None else ""
    ax.set_title(f"Decision Curve Analysis — CNUH ICU  ({t_star}\u2009h horizon)\n"
                 f"IPCW-corrected net benefit  |  OOF 5-fold CV{ci_label}",
                 fontsize=11, pad=8)
    ax.set_xlim(float(thresh_pct.min()), float(thresh_pct.max()))
    ax.set_ylim(y_min, y_max)
    ax.set_xticks(range(0, 15, 2))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.93,
              edgecolor="#CCCCCC")
    fig.tight_layout()
    savefig(fig, "cnuh_fig15_dca")


def fig_dca_violin(thresholds, boot_nb, dca_df, base_rate=None,
                   thr_targets=None):
    """
    Bootstrap violin plot of net benefit at key decision thresholds.

    Layout: threshold groups on x-axis; within each group, one violin per model.
    The distribution across 500 bootstrap resamples is shown as a violin with
    an embedded IQR box and median dot.  Treat-all point estimate is annotated
    as a horizontal tick; Treat-none is the y=0 line.

    Parameters
    ----------
    thresholds  : np.ndarray — from dca_bootstrap()
    boot_nb     : dict       — {model: (n_boot × n_thresh) array}
    dca_df      : DataFrame  — from dca() for point-estimate treat-all
    base_rate   : float or None
    thr_targets : list of float — thresholds to show (default 2%, 4%, 6%, 8%)
    """
    if thr_targets is None:
        thr_targets = [0.02, 0.04, 0.06, 0.08]

    MODEL_ORDER = ["Cox-Ridge", "XGBoost-AFT", "Dynamic-DeepHit", "TraceSURV"]
    MODEL_COLOR = {
        "TraceSURV":       "#D62728",
        "XGBoost-AFT":     "#1F77B4",
        "Dynamic-DeepHit": "#FF7F0E",
        "Cox-Ridge":       "#17BECF",
    }

    n_thr = len(thr_targets)
    n_mod = len(MODEL_ORDER)
    thr_labels = [f"{int(t * 100)}\u2009%" for t in thr_targets]

    # Find closest threshold index for each target
    thr_idx = [int(np.argmin(np.abs(thresholds - t))) for t in thr_targets]

    # Treat-all point estimates at each target threshold
    ta_vals = [float(dca_df["Treat all"].iloc[i]) for i in thr_idx]

    # ── Y limits: from violin data only (ignore treat-all extremes) ───
    all_boot = np.concatenate([
        boot_nb[m][:, ti]
        for m in MODEL_ORDER for ti in thr_idx
    ])
    valid = all_boot[~np.isnan(all_boot)]
    v_lo  = float(np.nanpercentile(valid, 1))
    v_hi  = float(np.nanpercentile(valid, 99))
    pad   = (v_hi - v_lo) * 0.20
    y_min = v_lo - pad
    y_max = max(v_hi + pad, max(ta_vals) * 1.15)

    # X positions: groups spaced 2 units apart
    GROUP_SEP  = 2.2
    offsets    = np.linspace(-(n_mod - 1) * 0.22, (n_mod - 1) * 0.22, n_mod)
    group_x    = np.arange(n_thr) * GROUP_SEP

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_ylim(y_min, y_max)

    # ── y = 0 reference ──────────────────────────────────────────────
    ax.axhline(0, color="black", linewidth=1.1, linestyle="-", zorder=2,
               label="Treat none (NB = 0)")

    # ── Violins ──────────────────────────────────────────────────────
    for gi, (ti, ta) in enumerate(zip(thr_idx, ta_vals)):
        gx = group_x[gi]

        # Treat-all tick: clip to y range so it doesn't stretch the axis
        ta_clipped = float(np.clip(ta, y_min, y_max))
        ax.hlines(ta_clipped, gx - 0.55, gx + 0.55,
                  colors="#777777", linewidths=1.2,
                  linestyles="--", zorder=3, alpha=0.8)

        for mi, mname in enumerate(MODEL_ORDER):
            x    = gx + offsets[mi]
            col  = MODEL_COLOR[mname]
            data = boot_nb[mname][:, ti]
            data = data[~np.isnan(data)]

            # Violin body
            vp = ax.violinplot([data], positions=[x], widths=0.38,
                               showmedians=False, showextrema=False)
            for body in vp["bodies"]:
                body.set_facecolor(col)
                body.set_edgecolor(col)
                body.set_alpha(0.55)
                body.set_linewidth(0.8)

            # IQR box
            q25, q50, q75 = np.nanpercentile(data, [25, 50, 75])
            ax.vlines(x, q25, q75, colors=col, linewidths=3.5, zorder=4)
            # Median dot (white fill, coloured border)
            ax.scatter([x], [q50], s=45, color="white",
                       edgecolors=col, linewidths=1.8, zorder=5)

    # ── Base-rate annotation ──────────────────────────────────────────
    if base_rate is not None:
        br_pct = int(round(base_rate * 100))
        closest_gi = int(np.argmin(np.abs(np.array(thr_targets) - base_rate)))
        gx = group_x[closest_gi]
        ax.axvspan(gx - 0.65, gx + 0.65, color="#FDEBD0", alpha=0.35, zorder=0)
        ax.text(gx, y_max * 0.97,
                f"≈ base rate ({br_pct}\u2009%)", ha="center", va="top",
                fontsize=8, color="#A04000", style="italic")

    # ── Legend ────────────────────────────────────────────────────────
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [Patch(facecolor=MODEL_COLOR[m], edgecolor=MODEL_COLOR[m],
                     alpha=0.7, label=m)
               for m in MODEL_ORDER]
    handles += [
        Line2D([0], [0], color="black",   linewidth=1.1, label="Treat none"),
        Line2D([0], [0], color="#777777", linewidth=1.2,
               linestyle="--", label="Treat all (point est.)"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=9,
              framealpha=0.93, edgecolor="#CCCCCC")

    # ── Axes ──────────────────────────────────────────────────────────
    ax.set_xticks(group_x)
    ax.set_xticklabels(thr_labels, fontsize=10.5)
    ax.set_xlabel("Decision threshold probability", fontsize=11)
    ax.set_ylabel("Net benefit", fontsize=11)
    ax.set_title("Decision Curve Analysis — Bootstrap Net Benefit Distribution\n"
                 "CNUH ICU  (48\u2009h horizon)  |  n = 500 bootstrap resamples  |  "
                 "IPCW-corrected",
                 fontsize=11, pad=8)
    ax.set_xlim(group_x[0] - 0.85, group_x[-1] + 0.85)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    savefig(fig, "cnuh_fig15_dca")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 60)
    log.info("CNUH Calibration & Decision Curve Analysis")
    log.info("=" * 60)

    # ── Load data ─────────────────────────────────────────────────────────────
    static = pd.read_parquet(DATA / "CNUH_survival_static.parquet")
    dyn    = pd.read_parquet(DATA / "CNUH_survival_dynamic.parquet")

    pat_df = (dyn.groupby("Patient")
                 .agg(os_time=("os_time", "first"),
                      os_event=("os_event", "first"))
                 .reset_index())

    log.info(f"Patients: {len(pat_df)}  |  Events: {int(pat_df.os_event.sum())}")

    # ── Fit models ────────────────────────────────────────────────────────────
    log.info("\nFitting Stage 1 Cox-Ridge (raw features, α=1.0) ...")
    cph = CoxPHFitter(penalizer=1.0, l1_ratio=0.0)
    cph.fit(static[FEAT_COLS + ["os_time", "os_event"]],
            duration_col="os_time", event_col="os_event",
            fit_options={"max_steps": 500})

    log.info("Fitting TV-Cox Ridge (standardised, α=0.05) ...")
    sc_tv   = StandardScaler()
    dyn_std = dyn.copy()
    dyn_std[FEAT_COLS] = sc_tv.fit_transform(dyn[FEAT_COLS].values)

    ctv = CoxTimeVaryingFitter(penalizer=0.05)
    ctv.fit(dyn_std[FEAT_COLS + ["Patient", "start", "stop", "event_at_ts"]],
            id_col="Patient", start_col="start", stop_col="stop",
            event_col="event_at_ts", show_progress=False)

    # ── Calibration & DCA at each horizon ────────────────────────────────────
    cal_results  = {}
    summary_rows = []
    dca_48       = None
    dca_48_ci    = None
    dca_48_boot  = None

    for t_star, n_groups in CAL_HORIZONS.items():
        log.info(f"\n── t = {t_star}h ({n_groups} groups) ──")

        # Predicted risks (patient-level Series indexed by Patient)
        risk_st = stage1_risk(cph, static, t_star)
        risk_tv = tvcox_admission_risk(ctv, dyn_std, t_star)

        # Align to pat_df order
        pat_st = pat_df.copy()
        pat_st["risk"] = risk_st.reindex(pat_st["Patient"]).values

        pat_tv = pat_df.copy()
        pat_tv["risk"] = risk_tv.reindex(pat_tv["Patient"]).values

        log.info(f"  Stage 1 risk range: [{pat_st.risk.min():.4f}, {pat_st.risk.max():.4f}]")
        log.info(f"  TV-Cox  risk range: [{pat_tv.risk.min():.4f}, {pat_tv.risk.max():.4f}]")

        for label, pat in [("Stage 1 Cox-Ridge", pat_st),
                            ("TV-Cox Ridge",      pat_tv)]:
            cal, slope, e_avg = calibrate(pat, t_star, n_groups, label)
            cal_results[(t_star, label)] = (cal, slope, e_avg)
            summary_rows.append({
                "Model":         label,
                "t_star":        t_star,
                "n_groups":      n_groups,
                "n_events_by_t": int(((pat.os_time <= t_star) & (pat.os_event == 1)).sum()),
                "Cal_slope":     round(slope, 3) if np.isfinite(slope) else np.nan,
                "E_avg":         round(e_avg, 4),
                "risk_min":      round(pat.risk.min(), 4),
                "risk_max":      round(pat.risk.max(), 4),
            })

        # DCA at 48h only — load OOF scores from all 4 representative models
        if t_star == 48:
            log.info("  Loading OOF risk scores for DCA ...")
            p1a = pd.read_parquet(DATA / "CNUH_phase1a_oof_scores.parquet")
            p2b = pd.read_parquet(DATA / "CNUH_phase2b_oof_scores.parquet")
            p3b = pd.read_parquet(DATA / "CNUH_phase3b_oof_scores.parquet")

            oof = (pat_df[["Patient"]]
                   .merge(p1a[["Patient", "risk_stage1", "risk_xgb_aft"]], on="Patient", how="left")
                   .merge(p2b[["Patient", "risk_deephit"]],                on="Patient", how="left")
                   .merge(p3b[["Patient", "risk_ftca"]],                   on="Patient", how="left"))

            base_rate = float(
                ((pat_df["os_time"] <= 48) & (pat_df["os_event"] == 1)).sum()
            ) / len(pat_df)
            log.info(f"  Base rate at 48h: {base_rate:.4f} ({base_rate*100:.2f}%)")

            model_risks_48 = {
                "Cox-Ridge":       oof["risk_stage1"].values,
                "XGBoost-AFT":     oof["risk_xgb_aft"].values,
                "Dynamic-DeepHit": oof["risk_deephit"].values,
                "TraceSURV":       oof["risk_ftca"].values,
            }

            log.info("  Computing DCA ...")
            dca_48 = dca(pat_df, t_star=48, model_risks=model_risks_48)

            log.info("  Computing bootstrap distributions (n_boot=500) ...")
            _, dca_48_ci, dca_48_boot = dca_bootstrap(
                pat_df, t_star=48, model_risks=model_risks_48,
                n_boot=500, seed=SEED
            )

    # ── Save & report ─────────────────────────────────────────────────────────
    summ = pd.DataFrame(summary_rows)
    summ.to_csv(TBL_DIR / "cnuh_calibration_summary.csv", index=False)
    log.info("\n── Calibration Summary ──")
    log.info("\n" + summ[["Model", "t_star", "n_events_by_t", "Cal_slope", "E_avg"]].to_string(index=False))

    # ── Figures ───────────────────────────────────────────────────────────────
    log.info("\nGenerating figures ...")
    fig_calibration(cal_results)
    if dca_48 is not None and dca_48_boot is not None:
        thresholds_arr = np.linspace(0.005, 0.12, 60)
        fig_dca_violin(thresholds_arr, dca_48_boot, dca_48,
                       base_rate=base_rate)

    log.info("\n" + "=" * 60)
    log.info("Calibration & DCA complete.")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
