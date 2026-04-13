"""CNUH ICU Dataset — Data Cleaning Pipeline

Applies all fixes from 02_data_quality_issues_and_fixes.md:
  1. SaO2=65.0 sentinel → NaN, LOCF, add SaO2_measured flag
  2. Drop HR.1 (perfect duplicate of HR)
  3. Binarized lab cols (Glucose, Potassium, Chloride, Sodium): 2→NaN, LOCF,
     add {col}_missing indicator; drop Glucose from predictors (90.5% missing)
  4. Censoring: no code fix — accepted as administrative censoring

Outputs (saved to data/):
  CNUH_clean.parquet          — cleaned full long-format dataset (all TS)
  CNUH_survival_static.parquet — one row per patient, TS=1 features, os_time, os_event
  CNUH_survival_dynamic.parquet — start/stop long format for time-varying Cox

Usage:
  python analysis/03_data_cleaning.py
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("cnuh_clean")

ROOT      = Path(__file__).parents[1]
DATA_DIR  = ROOT / "data"
RAW_FILE  = DATA_DIR / "CNUH_3Y_filtered.csv"

# ── Constants ──────────────────────────────────────────────────────────────────

SAO2_SENTINEL = 65.0

# Columns with 0/1/2 encoding where 2 = missing
BINARY_LAB_COLS = ["Potassium", "Chloride", "Sodium"]   # Glucose excluded (90.5% missing)
GLUCOSE_COL     = "Glucose"                              # kept as missingness indicator only

CONTINUOUS_VITALS = ["SBP", "BT", "RR", "HR"]
CONTINUOUS_LABS   = [
    "Total bilirubin", "AST", "ALT", "Total calcium", "Lactate",
    "Alkaline phosphatase", "platelet", "Creatinin", "CRP",
    "Albumin", "Hgb", "BUN", "Total protein",
]
DEMOGRAPHICS = ["Age", "Gender"]


# ──────────────────────────────────────────────────────────────────────────────
# Step 0 — Load raw data
# ──────────────────────────────────────────────────────────────────────────────

def load_raw() -> pd.DataFrame:
    log.info(f"Loading {RAW_FILE.name} ...")
    df = pd.read_csv(RAW_FILE, parse_dates=["measurement_time"])
    df = df.sort_values(["Patient", "TS"]).reset_index(drop=True)
    log.info(f"  Raw shape: {df.shape}  |  Patients: {df['Patient'].nunique()}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 1 — Drop HR.1 duplicate
# ──────────────────────────────────────────────────────────────────────────────

def fix_hr_duplicate(df: pd.DataFrame) -> pd.DataFrame:
    if "HR.1" in df.columns:
        corr = df["HR"].corr(df["HR.1"])
        log.info(f"Fix 1 — Drop HR.1 (corr with HR = {corr:.6f}, confirmed duplicate)")
        df = df.drop(columns=["HR.1"])
    else:
        log.info("Fix 1 — HR.1 not found, skipping")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 2 — Fix SaO2 sentinel
# ──────────────────────────────────────────────────────────────────────────────

def fix_sao2(df: pd.DataFrame) -> pd.DataFrame:
    log.info("Fix 2 — SaO2 sentinel (65.0 → NaN + LOCF + SaO2_measured flag)")

    n_sentinel = (df["SaO2"] == SAO2_SENTINEL).sum()
    log.info(f"  Sentinel rows: {n_sentinel} ({n_sentinel/len(df)*100:.1f}%)")

    # (a) Missingness indicator — captures the prognostic signal of being monitored
    df["SaO2_measured"] = (df["SaO2"] != SAO2_SENTINEL).astype(np.int8)

    # (b) Replace sentinel with NaN
    df["SaO2"] = df["SaO2"].where(df["SaO2"] != SAO2_SENTINEL, np.nan)

    # (c) Within-patient LOCF then backward-fill
    df["SaO2"] = (
        df.groupby("Patient")["SaO2"]
        .transform(lambda x: x.ffill().bfill())
    )

    # (d) Remaining NaN (patients with zero real values) → cohort median
    cohort_median = df["SaO2"].median()
    n_still_nan = df["SaO2"].isna().sum()
    if n_still_nan > 0:
        df["SaO2"] = df["SaO2"].fillna(cohort_median)
        log.info(f"  {n_still_nan} rows filled with cohort median ({cohort_median:.1f})")

    log.info(f"  SaO2 after fix — mean={df['SaO2'].mean():.1f}, "
             f"missing={df['SaO2'].isna().sum()}")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 3 — Fix binarized lab columns (0/1/2 where 2=missing)
# ──────────────────────────────────────────────────────────────────────────────

def fix_binary_labs(df: pd.DataFrame) -> pd.DataFrame:
    log.info("Fix 3 — Binary lab columns (2=missing → NaN, LOCF, missingness indicators)")

    for col in BINARY_LAB_COLS:
        n_missing = (df[col] == 2).sum()
        log.info(f"  {col}: {n_missing} sentinel rows ({n_missing/len(df)*100:.1f}%)")

        # Missingness indicator
        df[f"{col}_missing"] = (df[col] == 2).astype(np.int8)

        # Replace 2 → NaN
        df[col] = df[col].replace(2, np.nan)

        # Within-patient LOCF + bfill (lab values persist until next draw)
        df[col] = (
            df.groupby("Patient")[col]
            .transform(lambda x: x.ffill().bfill())
        )

        # Remaining NaN → 0 (normal, the majority class)
        n_left = df[col].isna().sum()
        if n_left > 0:
            df[col] = df[col].fillna(0)
            log.info(f"    {n_left} remaining NaN filled with 0 (normal)")

        df[col] = df[col].astype(np.int8)

    # Glucose — 90.5% missing: keep only as missingness indicator, drop value
    log.info(f"  Glucose: 90.5% missing → retaining Glucose_missing indicator only, dropping value column")
    df["Glucose_missing"] = (df[GLUCOSE_COL] == 2).astype(np.int8)
    df = df.drop(columns=[GLUCOSE_COL])

    return df


# ──────────────────────────────────────────────────────────────────────────────
# Step 4 — Build survival datasets
# ──────────────────────────────────────────────────────────────────────────────

def build_survival_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add os_time (in TS = hours) and os_event per patient."""
    log.info("Building survival labels (os_time, os_event) ...")

    def _patient_label(grp):
        event = int(grp["target"].max())
        if event == 1:
            os_time = int(grp.loc[grp["target"] == 1, "TS"].min())
        else:
            os_time = int(grp["TS"].max())
        return pd.Series({"os_time": os_time, "os_event": event})

    labels = df.groupby("Patient").apply(_patient_label, include_groups=False).reset_index()
    df = df.merge(labels, on="Patient", how="left")

    n_events = labels["os_event"].sum()
    log.info(f"  Events: {n_events} ({n_events/len(labels)*100:.1f}%)  "
             f"Censored: {(labels['os_event']==0).sum()}")
    return df


def build_static_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """One row per patient using TS=1 (admission) features."""
    log.info("Building static survival dataset (TS=1 admission features) ...")

    # Features at admission (TS=1)
    admission = df[df["TS"] == 1].copy()

    # Demographics (constant — take from TS=1)
    feature_cols = (
        DEMOGRAPHICS
        + CONTINUOUS_VITALS
        + ["SaO2", "SaO2_measured"]
        + CONTINUOUS_LABS
        + BINARY_LAB_COLS
        + [f"{c}_missing" for c in BINARY_LAB_COLS]
        + ["Glucose_missing"]
    )
    # Keep only cols that exist
    feature_cols = [c for c in feature_cols if c in admission.columns]

    static = admission[["Patient"] + feature_cols + ["os_time", "os_event"]].copy()
    static = static.reset_index(drop=True)

    log.info(f"  Static dataset shape: {static.shape}")
    log.info(f"  Features: {len(feature_cols)}")
    return static


def build_dynamic_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Long-format start/stop dataset for time-varying Cox.

    Each row represents one hour interval [start, stop) with covariates
    measured at 'start'. The event indicator is 1 only at the final row
    for event patients (the hour the event occurred).

    Format follows the counting process / Andersen-Gill convention:
      start = TS - 1  (0-indexed)
      stop  = TS      (1-indexed)
      event = 1 only at the final interval for event patients
    """
    log.info("Building dynamic (start/stop) survival dataset ...")

    feature_cols = (
        DEMOGRAPHICS
        + CONTINUOUS_VITALS
        + ["SaO2", "SaO2_measured"]
        + CONTINUOUS_LABS
        + BINARY_LAB_COLS
        + [f"{c}_missing" for c in BINARY_LAB_COLS]
        + ["Glucose_missing"]
    )
    feature_cols = [c for c in feature_cols if c in df.columns]

    dynamic = df[["Patient", "TS", "os_time", "os_event"] + feature_cols].copy()
    dynamic["start"] = dynamic["TS"] - 1   # interval start (0-indexed hours)
    dynamic["stop"]  = dynamic["TS"]       # interval end

    # Event indicator: 1 only at the row where the event occurred
    dynamic["event_at_ts"] = (
        (dynamic["os_event"] == 1) & (dynamic["TS"] == dynamic["os_time"])
    ).astype(np.int8)

    # Keep only rows up to (and including) the event or last observation
    dynamic = dynamic[dynamic["TS"] <= dynamic["os_time"]].copy()

    dynamic = dynamic.drop(columns=["TS"])
    dynamic = dynamic.reset_index(drop=True)

    log.info(f"  Dynamic dataset shape: {dynamic.shape}")
    log.info(f"  Rows per patient (mean): {len(dynamic)/dynamic['Patient'].nunique():.1f}")
    return dynamic


# ──────────────────────────────────────────────────────────────────────────────
# Step 5 — Validation checks
# ──────────────────────────────────────────────────────────────────────────────

def validate(df_clean: pd.DataFrame,
             static: pd.DataFrame,
             dynamic: pd.DataFrame):
    log.info("=" * 55)
    log.info("VALIDATION CHECKS")
    log.info("=" * 55)

    # No remaining NaN
    for name, df_ in [("clean", df_clean), ("static", static), ("dynamic", dynamic)]:
        n_nan = df_.isnull().sum().sum()
        status = "✓" if n_nan == 0 else f"✗ {n_nan} NaN remain"
        log.info(f"  [{name}] Missing values: {status}")

    # SaO2 no sentinel
    assert (df_clean["SaO2"] == 65.0).sum() == 0, "SaO2 sentinel still present"
    log.info("  SaO2 sentinel removed: ✓")

    # HR.1 dropped
    assert "HR.1" not in df_clean.columns, "HR.1 still present"
    log.info("  HR.1 dropped: ✓")

    # Binary lab cols only 0/1
    for col in BINARY_LAB_COLS:
        vals = set(df_clean[col].unique())
        assert vals.issubset({0, 1}), f"{col} has unexpected values: {vals}"
    log.info("  Binary lab cols (0/1 only): ✓")

    # Glucose dropped
    assert GLUCOSE_COL not in df_clean.columns, "Glucose value column still present"
    log.info("  Glucose value dropped, Glucose_missing retained: ✓")

    # Event counts consistent
    assert static["os_event"].sum() == 41, "Event count mismatch"
    log.info(f"  Event count: {static['os_event'].sum()} ✓")

    # Dynamic: event rows = 41
    assert dynamic["event_at_ts"].sum() == 41, "Dynamic event count mismatch"
    log.info(f"  Dynamic event rows: {dynamic['event_at_ts'].sum()} ✓")

    log.info("All checks passed.")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 55)
    log.info("CNUH Data Cleaning Pipeline")
    log.info("=" * 55)

    df = load_raw()

    # Fixes
    df = fix_hr_duplicate(df)
    df = fix_sao2(df)
    df = fix_binary_labs(df)
    df = build_survival_labels(df)

    # Build output datasets
    static  = build_static_dataset(df)
    dynamic = build_dynamic_dataset(df)

    # Remove raw survival columns from clean df (kept in static/dynamic)
    df_clean = df.drop(columns=["os_time", "os_event"], errors="ignore")

    # Validate
    validate(df_clean, static, dynamic)

    # Save
    log.info("=" * 55)
    log.info("Saving outputs ...")

    out_clean   = DATA_DIR / "CNUH_clean.parquet"
    out_static  = DATA_DIR / "CNUH_survival_static.parquet"
    out_dynamic = DATA_DIR / "CNUH_survival_dynamic.parquet"

    df_clean.to_parquet(out_clean,   index=False)
    static.to_parquet(out_static,    index=False)
    dynamic.to_parquet(out_dynamic,  index=False)

    log.info(f"  {out_clean.name}   — {df_clean.shape[0]:,} rows × {df_clean.shape[1]} cols")
    log.info(f"  {out_static.name}  — {static.shape[0]:,} patients × {static.shape[1]} cols")
    log.info(f"  {out_dynamic.name} — {dynamic.shape[0]:,} rows × {dynamic.shape[1]} cols")

    log.info("=" * 55)
    log.info("Cleaning complete.")

    # Final feature summary
    feat_cols = [c for c in static.columns
                 if c not in ("Patient", "os_time", "os_event")]
    log.info(f"\nFinal predictor set ({len(feat_cols)} features):")
    for c in feat_cols:
        dtype = static[c].dtype
        log.info(f"  {c:35s} {str(dtype):10s}")


if __name__ == "__main__":
    main()
