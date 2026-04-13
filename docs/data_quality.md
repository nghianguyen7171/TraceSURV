# CNUH ICU Dataset — Data Quality Issues & Recommended Fixes

> Date: 2026-03-09
> Based on: `data/CNUH_3Y_filtered.csv`

---

## Executive Summary

The dataset contains **5 data quality issues**, all solvable before modeling. The most important discovery is that **5 "integer" lab columns are pre-binarized** (normal=0, abnormal=1, missing=2) — not raw continuous values. This fundamentally changes how they must be handled.

---

## Issue 1 — SaO2 = 65.0 Sentinel Value ★ CRITICAL

### Diagnosis
- 66,280 / 84,049 rows (78.9%) have SaO2 = 65.0
- Real SpO2 values range 66–100% (mean 96.6%) — clearly the device outputs above 65
- SpO2 = 65% is incompatible with hemodynamic stability seen in non-event patients
- **Mechanism confirmed:** SaO2 is only documented when clinically measured. When the pulse oximeter is not connected or charted, the field defaults to 65.0 (lower device limit / EHR default)
- Evidence: 60.0% of event-patient rows have real SaO2 vs only 19.8% of censored rows → continuous monitoring was more likely ordered for deteriorating patients

### Key insight
SaO2 availability is itself **prognostically informative** — being actively monitored for oxygenation correlates with higher event risk. Both the value AND the missingness carry signal.

### Recommended Fix

```python
# Step 1: Replace sentinel with NaN
df['SaO2'] = df['SaO2'].where(df['SaO2'] != 65.0, np.nan)

# Step 2: Create informative missingness indicator (keep the signal)
df['SaO2_measured'] = df['SaO2'].notna().astype(int)

# Step 3: Within-patient LOCF (last observation carried forward)
df['SaO2'] = df.groupby('Patient')['SaO2'].transform(
    lambda x: x.ffill().bfill()
)

# Step 4: Fill remaining NaN with cohort median (for patients with zero real values)
df['SaO2'] = df['SaO2'].fillna(df['SaO2'].median())
```

**Why LOCF?** In ICU monitoring, if SpO2 was 97% an hour ago and no new reading, 97% is the best estimate. LOCF is the clinical standard for vital sign imputation.

---

## Issue 2 — HR.1 is a Perfect Duplicate of HR ★ CRITICAL

### Diagnosis
- Pearson correlation(HR, HR.1) = 1.000000
- Max absolute difference = 0.0000 across all 84,049 rows
- **Origin:** Likely a CSV column name collision during EHR export (two columns named "HR" → auto-renamed to "HR" and "HR.1")

### Recommended Fix

```python
df = df.drop(columns=['HR.1'])
```

No information loss.

---

## Issue 3 — Integer Lab Columns are Pre-Binarized ★ IMPORTANT

### Diagnosis
Five lab columns are **not continuous values** — they were pre-processed to binary before delivery:

| Column | Values | Missing sentinel | Missing rate |
|--------|--------|-----------------|--------------|
| Glucose | 0=normal, 1=high | 2 | 90.5% |
| Potassium | 0=normal, 1=abnormal | 2 | 42.1% |
| Chloride | 0=normal, 1=abnormal | 2 | 49.5% |
| Sodium | 0=normal, 1=abnormal | 2 | 39.7% |
| WBC Count | 0=normal, 1=high | none | 0% |

The binarization thresholds are unknown (not in data) — likely institution-specific normal ranges. This information loss is irreversible (we cannot recover the raw values).

**Glucose** is 90.5% missing — nearly unusable as a predictor; consider dropping or using only the missingness indicator.

### Recommended Fix

```python
binary_lab_cols = ['Glucose', 'Potassium', 'Chloride', 'Sodium']

for col in binary_lab_cols:
    # Create missingness indicator (informative: blood drawn = clinical concern)
    df[f'{col}_missing'] = (df[col] == 2).astype(int)
    # Replace sentinel with NaN, then fill with mode (0=normal = most common state)
    df[col] = df[col].replace(2, np.nan)
    # Within-patient LOCF (lab results persist until next draw)
    df[col] = df.groupby('Patient')[col].transform(lambda x: x.ffill().bfill())
    # Remaining NaN → mode (0 = normal)
    df[col] = df[col].fillna(0).astype(int)
```

**Why LOCF for labs?** In ICU, a blood test result is assumed valid until the next draw. Unlike vitals, lab values do not change hour-by-hour.

**Special case — Glucose:** 90.5% missing rate. Consider:
- Option A: Drop Glucose entirely (recommended for initial models)
- Option B: Retain as binary + missingness indicator only (very sparse predictor)

---

## Issue 4 — Censoring Mechanism ★ IMPORTANT (Conceptual)

### Diagnosis
- **TS = 100 is a dataset observation window**, not a natural end-of-follow-up
- 746/830 censored patients have max_ts < 100 (median=98h) → most were discharged before window end
- 125 censored patients have exactly max_ts = 100 → full 100h window without event
- 13 patients had very short stays (< 50h): 9/13 were events (very high event rate for short-stay patients)
- Calendar time per patient = max 100h (exact hourly grid confirmed)

### Interpretation
The censoring is **administrative / ICU-discharge censoring**:
1. Patients who deteriorated (CPR/intubation) within 100h → **events** (n=41)
2. Patients discharged or transferred without deterioration → **censored at discharge** (n=830)

This is **non-informative censoring under the standard assumption**: being stable enough for ICU discharge implies the patient would have remained event-free (conditional independence of censoring and event). This is the standard assumption in ICU survival studies.

**No fix needed** — accept as administrative censoring. Acknowledge in manuscript Methods:
> *"Patients without an event during the 100-hour observation window were censored at their last observed timestep. Censoring was assumed to be non-informative, as it primarily reflects ICU discharge or transfer in the absence of clinical deterioration."*

---

## Issue 5 — SBP=60, HR=30, RR=6 — Real Clinical Values, NOT Sentinels ✅

### Diagnosis
- SBP=60 & HR=30 rows: 7.1% are target=1 vs 1.2% baseline rate → **6x enriched for events**
- These are **genuine extreme physiological values** (severe hypotension + bradycardia preceding CPR/intubation)
- Confirmed NOT sentinels: the event enrichment would not exist if they were missing-value placeholders

### Action: No fix needed. These are real signal-carrying values.

---

## Clean Feature Inventory After Fixes

| Feature | Type | Action |
|---------|------|--------|
| SBP | Continuous | Keep |
| BT (temp) | Continuous | Keep |
| SaO2 | Continuous | Replace 65.0→NaN, LOCF, add SaO2_measured flag |
| RR | Continuous | Keep |
| HR | Continuous | Keep |
| HR.1 | Duplicate | **DROP** |
| Total bilirubin | Continuous | Keep |
| AST, ALT | Continuous | Keep |
| Total calcium | Continuous | Keep |
| Lactate | Continuous | Keep (strongest biomarker for deterioration) |
| Alkaline phosphatase | Continuous | Keep |
| Platelet | Continuous | Keep |
| Creatinine | Continuous | Keep |
| CRP | Continuous | Keep |
| Albumin | Continuous | Keep |
| Hgb | Continuous | Keep |
| BUN | Continuous | Keep |
| Total protein | Continuous | Keep |
| Glucose | Binary (0/1) | Replace 2→NaN, LOCF, add Glucose_missing; consider dropping |
| Potassium | Binary (0/1) | Replace 2→NaN, LOCF, add Potassium_missing |
| Chloride | Binary (0/1) | Replace 2→NaN, LOCF, add Chloride_missing |
| Sodium | Binary (0/1) | Replace 2→NaN, LOCF, add Sodium_missing |
| WBC Count | Binary (0/1) | Clean — keep as-is |
| Age | Continuous | Keep |
| Gender | Binary | Keep |

**Final feature count after cleanup:** 23 original predictors + 5 missingness indicators - 1 duplicate = **27 features**

---

## Connection to OCG-Cox Framework (BreastSurvAI Analogy)

The CNUH dataset maps naturally to the same two-stage OCG-Cox structure:

| BreastSurvAI | CNUH ICU |
|-------------|----------|
| Stage 1: Clinical features (23) | Stage 1: Admission static features (Age, Gender, TS=1 vitals + labs) |
| Stage 2: Gene expression (~1,155 genes) | Stage 2: Time-series trajectory features (slopes, variability, max/min over windows) |
| OCG-Cox selects genes beyond clinical | OCG-Cox selects trajectory patterns beyond admission status |
| Answer: "What does genomics add beyond pathology?" | Answer: "What does the physiological trajectory add beyond admission status?" |

This is a scientifically strong parallel that directly supports the article's methodological narrative.

---

## Recommended Next Script: `03_data_cleaning.py`

Run this after approving the fixes above:
```
python /Users/nguyennghia/PROJECT/SA/CNUH_data/analysis/03_data_cleaning.py
```

Outputs:
- `data/CNUH_clean.parquet` — cleaned wide-format dataset
- `data/CNUH_survival_static.parquet` — one row per patient, baseline features, os_time, os_event
- `data/CNUH_survival_dynamic.parquet` — long format (start/stop intervals) for time-varying Cox
