# CNUH ICU Dataset — Survival Modeling Feasibility Analysis

> Author: BreastSurvAI project pipeline
> Date: 2026-03-09
> Data: `data/CNUH_3Y_filtered.csv`

---

## 1. Dataset at a Glance

| Property | Value |
|----------|-------|
| Rows | 84,049 |
| Patients | 871 |
| Columns | 30 |
| Time unit | 1 TS = 1 hour |
| Max observation window | 100 TS (≈ 100 hours ≈ 4.2 days) |
| Event definition | CPR or intubation (clinical deterioration) |
| Event patients | 41 (4.7%) |
| Censored patients | 830 (95.3%) |
| Missing values reported | None (but see §4.1) |

**Feature groups:**
- Demographics: Age, Gender
- Vital signs (hourly): SBP, BT, SaO2, RR, HR
- Blood tests (less frequent): Total bilirubin, Glucose, AST, ALT, Potassium, Total calcium, Lactate, Chloride, Alkaline phosphatase, Platelet, Creatinine, WBC, Na, Total protein, CRP, Albumin, Hgb, BUN

---

## 2. Survival Analysis Conversion — Core Assessment

### 2.1 Is the Target Compatible with Survival Analysis?

**YES — the structure is ideal.**

The key requirement for survival analysis is that the event is:
1. Clearly defined — ✅ (CPR or intubation)
2. Irreversible / absorbing state — ✅ (verified: zero 1→0 transitions across all 871 patients)
3. Time-stamped — ✅ (TS column, 1-hour resolution)

Survival conversion is direct:

```
os_time   = TS of first target=1      (event patients)
os_time   = max TS observed           (censored patients)
os_event  = 1 if any target=1, else 0
```

**Time-to-event distribution:**

| Group | N | Mean TS | Median TS | Min | Max |
|-------|---|---------|-----------|-----|-----|
| Event | 41 | 43.3 h | 51 h | 1 h | 87 h |
| Censored | 830 | 97.9 h | 99 h | 34 h | 100 h |

The bimodal structure — events clustered in mid-stay (median 51h), censored near 100h — is consistent with a real ICU deterioration process.

---

## 3. Two Modeling Paradigms

The longitudinal nature of this data enables two distinct survival modeling approaches:

### Paradigm A — Static Baseline Survival (Classical)

Use features at TS=1 (admission) or aggregated over the first N hours as fixed covariates. Model time-to-event from ICU admission.

**Suitable models:** Cox-PH, RSF, DeepSurv, XGBoost-AFT
**Question answered:** *"Given a patient's profile at ICU admission, how long until clinical deterioration?"*
**Strengths:** Simple, interpretable, well-validated in literature
**Weakness:** Ignores physiological trajectory; early stability does not preclude late deterioration

### Paradigm B — Dynamic/Longitudinal Survival (Advanced)

Use time-varying covariates: at each hour, update the risk estimate based on the evolving vital signs and labs.

**Suitable models:**
- Extended Cox (time-varying covariates) — `start/stop` format
- Landmark survival analysis — predict from landmark time t* onwards
- Recurrent neural networks + survival head (e.g., DRSA, Dynamic-DeepHit)
- Transformer-based survival (SurvTRACE, etc.)

**Question answered:** *"Given everything observed up to hour T, what is the probability of deterioration in the next K hours?"*
**Strengths:** Uses all available longitudinal information; enables real-time risk monitoring
**Weakness:** More complex; requires careful handling of time-varying confounding

### Recommendation

**Paradigm B is the scientifically correct and clinically valuable approach** for ICU data. The whole point of multivariate time series monitoring is to detect deterioration early, not just at admission. A static model wastes 99% of the data.

However, **Paradigm A should be built first** as the baseline (simpler, interpretable, fast to validate), then Paradigm B as the primary model.

---

## 4. Critical Data Quality Issues

### 4.1 SaO2 = 65.0 — Sentinel / Missing Value (CRITICAL)

```
SaO2 = 65.0 occurs in 66,280 / 84,049 rows = 78.9% of all measurements
```

**This is not real physiological data.** SpO2 of 65% is severely hypoxic and incompatible with the hemodynamic stability seen in these patients. This value is almost certainly:
- A **missing value encoded as 65.0** (common in EHR exports when pulse oximetry was not connected), or
- A **carry-forward fill** from an initial defaulted value, or
- A **lower measurement limit** of the monitoring device

**Clinical implication:** SaO2 cannot be used as a continuous predictor in its raw form. Options:
1. Treat 65.0 as missing → impute (MICE, forward-fill, or model-based)
2. Create binary indicator: `SaO2_valid = (SaO2 > 65.0)` + use actual value when valid
3. Exclude SaO2 from models (crude but safe for initial analysis)

Similar floor-value issues may affect other variables (SBP min=60, HR min=30, RR min=6) — investigate whether these are also sentinels.

### 4.2 HR.1 Column — Duplicate of HR?

The dataset contains both `HR` and `HR.1`. These appear to be the same variable (heart rate) — possibly an artefact from a CSV column name collision. **Verify and drop one before modeling.**

```python
df[['HR','HR.1']].corr()  # Should be ~1.0 if duplicate
```

### 4.3 Low Event Rate (4.7%)

41 events out of 871 patients. This is very low but not unusual for ICU deterioration (CPR/intubation is a relatively rare endpoint even in ICU patients).

Implications:
- Bootstrap confidence intervals are essential for all metrics
- SMOTE or class-weighting may be needed for discriminative models
- EPV (events per variable) will be limiting for high-dimensional models
- Standard Cox-PH with ~10 features is safe (EPV=4.1); LASSO needed for more features

### 4.4 Censoring Mechanism

All 830 censored patients are censored at TS ≤ 100. The maximum window of 100 hours appears to be an **artificial truncation**, not a natural end-of-observation. In ICU survival modeling this is common, but it raises a question:

> Is TS=100 the end of the dataset window, ICU discharge, or transfer out?

This matters because:
- **Discharge** = informative censoring (patient improved → artificially deflates event rate if window too short)
- **Transfer** = may or may not be informative
- **Arbitrary cutoff** = administrative censoring (non-informative — best case)

**Recommendation:** Clarify the censoring mechanism with the clinical team. If most censored patients were discharged alive (a good outcome), the censoring is likely non-informative for the deterioration endpoint.

---

## 5. Feasibility Verdict

| Criterion | Assessment |
|-----------|------------|
| Event clearly defined | ✅ Yes (CPR / intubation) |
| Irreversible state (no 1→0 transitions) | ✅ Confirmed (0 violations) |
| Time stamps available | ✅ Hourly (TS) |
| Sufficient events for static Cox (~10 vars) | ✅ EPV=4.1 |
| Sufficient events for LASSO Cox | ⚠️ Marginal (need bootstrapping) |
| Sufficient events for deep learning survival | ❌ 41 events too few for standalone DL |
| SaO2 data quality | ❌ 78.9% sentinel values — must fix |
| Censoring interpretable | ⚠️ Need to confirm mechanism |
| Time-varying modeling feasible | ✅ Yes — start/stop format or landmark |

**Overall verdict: Feasible with caveats.**
Conversion to survival analysis is straightforward and scientifically well-justified. The main prerequisites before modeling are: (1) resolve the SaO2 sentinel issue, (2) confirm censoring mechanism, (3) decide on static vs. dynamic paradigm.

---

## 6. Proposed Next Steps

### Step 1 — Data Cleaning (Priority)
- [ ] Investigate SaO2=65.0, SBP=60, HR=30, RR=6 as potential sentinels
- [ ] Verify HR vs HR.1 — drop duplicate
- [ ] Decide imputation strategy for sentinel values

### Step 2 — Survival Dataset Construction
- [ ] Build `cnuh_survival_static.parquet` — one row per patient, baseline features (TS=1), os_time, os_event
- [ ] Build `cnuh_survival_dynamic.parquet` — long format with start/stop intervals for time-varying Cox

### Step 3 — Exploratory Survival Analysis
- [ ] KM curve overall (entire cohort)
- [ ] KM by Age group (≤60, 61–75, >75)
- [ ] KM by Gender
- [ ] Univariable Cox on baseline features → forest plot
- [ ] Time-dependent AUC at 12h, 24h, 48h, 72h horizons

### Step 4 — Model Benchmark
Proposed models ranked by complexity:
1. **Cox-PH (baseline)** — static, 5–10 features
2. **LASSO-Cox** — static, all features, penalized
3. **RSF (Random Survival Forest)** — static, non-linear
4. **Extended Cox (time-varying)** — dynamic, start/stop format
5. **Landmark analysis** — dynamic, predict from t*=6,12,24h
6. **RNN/LSTM + survival head** — dynamic, if events sufficient

### Step 5 — Clinical Utility
- [ ] Decision curve analysis at t=24h, 48h
- [ ] Calibration plots (observed vs predicted survival)
- [ ] Identify optimal alert threshold (specificity/sensitivity tradeoff)

---

## 7. Key Clinical Questions This Study Can Answer

1. **"Which admission features best predict time to clinical deterioration in ICU patients?"** → Static Cox/RSF
2. **"Can we build a real-time early warning system that updates risk hour-by-hour?"** → Dynamic/landmark survival
3. **"At what hour before the event can we reliably predict deterioration?"** → Backward time analysis
4. **"Does adding blood labs improve prediction beyond vital signs alone?"** → Model comparison
5. **"What is the clinical net benefit of using this model for triage decisions?"** → DCA

---

*All subsequent analysis scripts will be saved in `/CNUH_data/analysis/` or `/CNUH_data/src/`.*
