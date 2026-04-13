# TraceSURV

**TraceSURV** (Temporal Representation Attentive Cross-Encoders for Survival Prediction) is an end-to-end deep survival network for early warning of acute clinical deterioration from raw multivariate vital-sign trajectories. It requires no external feature-engineering pipeline and delivers native clinical interpretability through cross-attention weights.

> **Paper:** *TraceSURV: A Cross-Attention Survival Network for Early Warning of Acute Clinical Deterioration from Vital-Sign Trajectories* (under review, *Computers in Biology and Medicine*)

---

## Key Results

| Model | C-index | tdAUC | IBS |
|---|---|---|---|
| **TraceSURV** | **0.969** [0.935–0.991] | **0.994** [0.982–0.999] | **0.008** [0.005–0.012] |
| XGBoost-AFT | 0.985 [0.957–1.000] | 0.990 [0.981–0.998] | 0.019 [0.014–0.025] |
| Dynamic-DeepHit | 0.935 [0.882–0.969] | 0.971 [0.954–0.985] | 0.017 [0.011–0.023] |
| MEWS (clinical) | 0.744 | — | — |
| NEWS (clinical) | 0.741 | — | — |

<p align="center">
  <img src="figures/results_model_comparison.png" width="90%" alt="Comprehensive model comparison — C-index, tdAUC, IBS across all 19 models"/>
  <br/><em>Figure 1. All 19 benchmarked models across discrimination (C-index, tdAUC@24/48/72h), calibration (IBS), and clinical utility metrics. TraceSURV achieves best tdAUC and IBS; Tier-1 C-index differences are within overlapping 95% CIs.</em>
</p>

**External validation (PhysioNet 2019 Set A, N = 20,029, retrained):**

| Model | C-index | ΔC vs. primary |
|---|---|---|
| **TraceSURV** | **0.916** [0.907–0.923] | −0.053 |
| XGBoost-AFT | 0.895 [0.887–0.904] | −0.090 |
| Cox-Ridge | 0.648 [0.632–0.662] | −0.201 |
| Dynamic-DeepHit | 0.479 [0.457–0.498] | −0.456 |

---

## Architecture

TraceSURV is a three-stream transformer network trained with the Cox partial log-likelihood loss on padded input tensors **X** ∈ ℝ^(B×T×D):

<p align="center">
  <img src="figures/architecture_overview.jpg" width="95%" alt="TraceSURV overall architecture"/>
  <br/><em>Figure 2. TraceSURV overall architecture. Three streams process the input tensor in parallel; their context vectors are concatenated and passed to the survival prediction head.</em>
</p>

### Stream 1 — Temporal Encoder

Time steps are treated as tokens. The sequence is projected to *d*-dimensional space, augmented with sinusoidal positional embeddings, and encoded by *L* pre-norm Transformer layers. Masked mean-pooling over valid time steps produces **h**<sup>time</sup> ∈ ℝ^d.

<p align="center">
  <img src="figures/architecture_temporal_encoder.jpg" width="72%" alt="Temporal Encoder Module"/>
  <br/><em>Figure 3. Temporal Encoder: time steps as tokens with positional embeddings → Transformer → masked mean-pool.</em>
</p>

### Stream 2 — Feature Encoder

Each of the *D* clinical features is represented as a token formed from three statistics: admission value, temporal mean, and last observed value. These are projected and encoded by *L* Transformer layers, yielding per-feature contextual embeddings **H**<sub>feat</sub> ∈ ℝ^(D×d) and their pool **h**<sup>feat</sup>.

<p align="center">
  <img src="figures/architecture_feature_encoder.jpg" width="72%" alt="Feature Encoder Module"/>
  <br/><em>Figure 4. Feature Encoder: (admission, mean, last) statistics per feature → feature tokens → Transformer.</em>
</p>

### Stream 3 — Cross-Attention Module & Survival Head

**h**<sup>time</sup> serves as the single query token attending over the *D* feature embeddings (keys/values). This produces the cross-context vector **h**<sup>cross</sup> and the interpretable feature-importance map **α** ∈ ℝ^D. The three vectors are concatenated, normalised, and decoded to the log-risk score η ∈ ℝ via a two-layer MLP, optimised with the Cox partial log-likelihood.

<p align="center">
  <img src="figures/architecture_cross_attn_head.jpg" width="80%" alt="Cross-Attention Module and Survival Head"/>
  <br/><em>Figure 5. Cross-Attention Module (top): temporal context queries feature embeddings → feature importance α. Survival Prediction Head (bottom): concatenated vectors → MLP → log-risk η.</em>
</p>

**Default hyperparameters:** `d_model=32`, `n_heads=4`, `n_layers=2`, `dropout=0.2`, `T=100`, `D=28`.

---

## Interpretability

Cross-attention weights **α** are collected during inference to produce patient-level and cohort-level feature-importance maps without any post-hoc attribution method.

<table>
<tr>
<td align="center" width="50%">
  <img src="figures/results_feature_importance.png" width="100%" alt="Cross-attention feature importance"/>
  <br/><em>Figure 6. Mean cross-attention weights across all patients (bar chart). Sodium, Platelet, Lactate, and Potassium are the dominant prognostic features, consistent with multi-organ failure pathophysiology.</em>
</td>
<td align="center" width="50%">
  <img src="figures/results_attention_heatmap.png" width="100%" alt="Feature co-occurrence heatmap"/>
  <br/><em>Figure 7. Feature co-occurrence matrix — mean outer product of attention weights across 871 patients. A prominent Lactate–Albumin–Platelet co-activation cluster is visible.</em>
</td>
</tr>
</table>

---

## Calibration

TraceSURV achieved the lowest Integrated Brier Score (IBS = 0.008) among all 19 models — more than 2× better than the next-best calibrated model (IBS = 0.017).

<p align="center">
  <img src="figures/results_calibration.png" width="80%" alt="Calibration plots at 48h and 72h"/>
  <br/><em>Figure 8. Calibration curves at 48 h and 72 h prediction horizons. TraceSURV tracks the diagonal (perfect calibration) more closely than feature-engineered comparators.</em>
</p>

---

## Ablation Study

Six variants isolate the contribution of each architectural component.

<p align="center">
  <img src="figures/results_ablation.png" width="78%" alt="Ablation study"/>
  <br/><em>Figure 9. Ablation results (primary CNUH cohort). Removing the cross-attention module causes the largest performance drop, confirming its role as the key discriminative component.</em>
</p>

| Variant | C-index | tdAUC | IBS |
|---|---|---|---|
| Full model | **0.969** | **0.994** | **0.008** |
| w/o Cross-Attention | — | — | — |
| Temporal stream only | — | — | — |
| Feature stream only | — | — | — |
| Uniform attention | — | — | — |
| w/o Positional encoding | — | — | — |

> Exact ablation numbers are written to `results/tables/cnuh_ablation_results.csv` after running `scripts/16_ablation.py`.

---

## Repository Structure

```
TraceSURV/
├── tracesurv/                    # Installable model package
│   ├── __init__.py
│   └── model.py                  # TraceSURV class + cox_ph_loss
│
├── scripts/                      # CNUH experiment pipeline (run in order)
│   ├── 01_preprocess.py          # Data cleaning & tensor construction
│   ├── 02_eda.py                 # EDA & figures
│   ├── 03_trajectory_features.py # 120 temporal summary statistics
│   ├── 04_cox_ridge.py           # Cox-Ridge (Stage 1)
│   ├── 05_ocg_cox.py             # Two-stage OCG-Cox
│   ├── 06_timevarying_cox.py     # Time-varying Cox
│   ├── 07_ml_models.py           # XGBoost-AFT, LightGBM-Cox, sksurv-GBM
│   ├── 08_ensemble.py            # Ensemble strategies
│   ├── 09_dl_rnn_baselines.py    # LSTM-Cox, GRU-Cox
│   ├── 10_dynamic_deephit.py     # Dynamic-DeepHit
│   ├── 11_deepsurv.py            # DeepSurv
│   ├── 12_tracesurv_train.py     # TraceSURV training & OOF evaluation
│   ├── 13_evaluation.py          # Comprehensive multi-metric evaluation
│   ├── 14_calibration_dca.py     # Calibration & Decision Curve Analysis
│   ├── 15_clinical_scores.py     # MEWS & NEWS baselines
│   └── 16_ablation.py            # Ablation study (6 variants)
│
├── external/                     # PhysioNet 2019 external validation
│   ├── 01_preprocess.py
│   ├── 02_run_experiments.py
│   ├── 03_km_plots.py
│   └── 04_ablation.py
│
├── figures/                      # Architecture & result figures for README
├── data/                         # CNUH data (not distributed — see below)
├── results/                      # Generated outputs (gitignored)
├── docs/                         # Background analysis notes
├── requirements.txt
└── .gitignore
```

---

## Installation

```bash
git clone https://github.com/[repository-placeholder]/TraceSURV.git
cd TraceSURV
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

> **GPU / MPS:** Replace the `torch` line in `requirements.txt` with the build from [pytorch.org](https://pytorch.org/get-started/locally/). Scripts auto-detect `cuda` > `mps` > `cpu`.

---

## CNUH Data

The CNUH dataset is subject to IRB restrictions and cannot be shared publicly. Place the raw file at:

```
data/CNUH_3Y_filtered.csv    # 84,049 rows × 30 columns, 871 patients
```

Access requests may be directed to the corresponding author.

### Running the CNUH pipeline

```bash
python scripts/01_preprocess.py          # → data/CNUH_clean.parquet
python scripts/02_eda.py
python scripts/03_trajectory_features.py
python scripts/04_cox_ridge.py
python scripts/05_ocg_cox.py
python scripts/06_timevarying_cox.py
python scripts/07_ml_models.py
python scripts/08_ensemble.py
python scripts/09_dl_rnn_baselines.py
python scripts/10_dynamic_deephit.py
python scripts/11_deepsurv.py
python scripts/12_tracesurv_train.py     # ~15 min on CPU
python scripts/13_evaluation.py          # → results/tables/cnuh_comprehensive_results.csv
python scripts/14_calibration_dca.py
python scripts/15_clinical_scores.py
python scripts/16_ablation.py
```

---

## External Validation on PhysioNet 2019 Set A

### Step 0 — Prerequisites

1. **Create a PhysioNet account** at [physionet.org/register](https://physionet.org/register/).
2. **Complete CITI training** (required for credentialed data access):
   - Go to [physionet.org/settings/training/](https://physionet.org/settings/training/)
   - Complete the *CITI Data or Specimens Only Research* course.
3. **Request dataset access:**
   - Visit [physionet.org/content/challenge-2019/1.0.0/](https://physionet.org/content/challenge-2019/1.0.0/)
   - Click **"Request access"** and agree to the Data Use Agreement.

### Step 1 — Download Set A

```bash
# Option A: wget (recommended)
wget -r -N -c -np \
  --user YOUR_PHYSIONET_USERNAME \
  --ask-password \
  https://physionet.org/files/challenge-2019/1.0.0/training/training_setA/ \
  -P external/data/

# Option B: wfdb Python client
pip install wfdb
python -c "import wfdb; wfdb.dl_database('challenge-2019', dl_dir='external/data/', records=['training/training_setA'])"
```

Expected structure (~159 MB, 20,029 `.psv` files):

```
external/data/training_setA/
├── p000001.psv
├── p000002.psv
└── ...   (one pipe-separated file per patient, 41 columns)
```

### Step 2 — Preprocess

```bash
python external/01_preprocess.py
```

Aligns 20 overlapping features between CNUH and PhysioNet and creates three output files:

| Output | Description |
|---|---|
| `external/data/processed/p2019_survival.parquet` | Patient-level `os_time`, `os_event`, 20 admission features |
| `external/data/processed/p2019_tensor.npz` | 3-D tensor (N=20,029, T=48, D=20) for TraceSURV |
| `external/data/processed/p2019_trajectory.parquet` | N × 160 trajectory statistics for XGBoost-AFT |

**CNUH ↔ PhysioNet feature mapping (20 overlapping features):**

| CNUH | PhysioNet | CNUH | PhysioNet |
|---|---|---|---|
| HR | HR | Sodium | Sodium |
| SaO2 | O2Sat | Potassium | Potassium |
| RR | Resp | Chloride | Chloride |
| SBP | SBP | Glucose (binary) | Glucose |
| DBP | DBP | BUN | BUN |
| Temp | Temp | WBC | WBC |
| Lactate | Lactate | Hgb | Hgb |
| Platelets | Platelets | Hct | Hct |
| Creatinine | Creatinine | pH | pH |
| PaCO2 | PaCO2 | BaseExcess | BaseExcess |

> 8 CNUH-only features (CRP, PT, CK, LDH, and 4 binary lab flags) are absent from PhysioNet and are dropped for this evaluation.

### Step 3 — Run experiments

```bash
python external/02_run_experiments.py
```

Retrains Cox-Ridge, XGBoost-AFT, Dynamic-DeepHit, and TraceSURV on PhysioNet Set A under 5-fold stratified CV. Computes C-index, tdAUC, and IBS with 300-bootstrap 95% CIs.

**Expected runtime:** ~30 min on CPU; ~8 min with GPU.

**Outputs:**

```
results/external/
├── p2019_results.csv           # Model × metric table
├── p2019_results_summary.txt   # Human-readable summary
└── oof_scores/
    ├── tracesurv_oof.npy
    ├── xgboost_aft_oof.npy
    └── cox_ridge_oof.npy
```

### Step 4 — KM curves & ablation (optional)

```bash
python external/03_km_plots.py   # KM curves by risk tertile
python external/04_ablation.py   # TraceSURV 6-variant ablation on PhysioNet
```

---

## Quick-Start: TraceSURV as a Python Package

```python
import torch
from tracesurv import TraceSURV
from tracesurv.model import cox_ph_loss

# Instantiate
model = TraceSURV(input_dim=28, d_model=32, n_heads=4, n_layers=2)

# Forward pass
X       = torch.randn(16, 100, 28)          # (batch, time_steps, features)
lengths = torch.randint(10, 100, (16,))     # valid lengths per patient

risk = model(X, lengths)                    # (16,) log-risk scores

# With attention weights (for interpretability)
risk, attn = model(X, lengths, return_attention=True)
# attn: (16, 28) — per-patient feature importance vector

# Cox partial log-likelihood loss
t    = torch.rand(16) * 99 + 1
e    = torch.randint(0, 2, (16,)).float()
loss = cox_ph_loss(risk, t, e)
loss.backward()
```

---

## Citation

```bibtex
@article{tracesurv2025,
  title   = {TraceSURV: A Cross-Attention Survival Network for Early Warning
             of Acute Clinical Deterioration from Vital-Sign Trajectories},
  author  = {Author et al.},
  journal = {Computers in Biology and Medicine},
  year    = {2025},
  note    = {Under review}
}
```

---

## License

Code: MIT License.
CNUH data: subject to IRB restrictions — not publicly distributed.
PhysioNet 2019 data: [PhysioNet Credentialed Health Data License](https://physionet.org/content/challenge-2019/1.0.0/).
