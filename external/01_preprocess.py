"""
Step 1: Download PhysioNet Challenge 2019 (Set A) and preprocess into
survival-analysis format aligned with CNUH experiment conventions.

Outputs (saved to External_exp/processed/):
  p2019_survival.parquet       -- patient-level: os_time, os_event + admission features
  p2019_tensor.npz             -- 3-D tensor X (N, T=48, D=20) + y for TraceSURV/DeepHit
  p2019_trajectory.parquet     -- N x (20*8) trajectory stats for XGBoost-AFT
"""

import warnings
warnings.filterwarnings("ignore")

import os, zipfile, urllib.request
import numpy as np
import pandas as pd
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT     = Path("/Users/nguyennghia/PROJECT/SA/CNUH_data/External_exp")
DATA_DIR = ROOT / "data"
PROC_DIR = ROOT / "processed"
PROC_DIR.mkdir(exist_ok=True)

HORIZON  = 48    # hours — match PhysioNet 2019 convention
D        = 20    # overlapping features with CNUH + demographics

# ── 18 overlapping clinical features (CNUH ↔ P2019 column names) ──────────────
# Format: (p2019_col, cnuh_name)
FEATURE_MAP = [
    ("HR",              "HR"),
    ("Resp",            "RR"),
    ("SBP",             "SBP"),
    ("O2Sat",           "SaO2"),
    ("Temp",            "BT"),
    ("Lactate",         "Lactate"),
    ("BUN",             "BUN"),
    ("Creatinine",      "Creatinine"),
    ("AST",             "AST"),
    ("Alkalinephos",    "ALP"),
    ("Bilirubin_total", "Total_bilirubin"),
    ("Calcium",         "Total_calcium"),
    ("Hgb",             "Hgb"),
    ("Potassium",       "Potassium"),
    ("Chloride",        "Chloride"),
    ("Glucose",         "Glucose"),
    ("Platelets",       "Platelet"),
    ("WBC",             "WBC"),
    ("Age",             "Age"),
    ("Gender",          "Gender"),
]
P2019_COLS  = [c for c, _ in FEATURE_MAP]
FEAT_NAMES  = [n for _, n in FEATURE_MAP]
assert len(FEAT_NAMES) == D


# ── 1. Download ───────────────────────────────────────────────────────────────
zip_path = DATA_DIR / "training_setA.zip"
psv_dir  = DATA_DIR / "training_setA"

BASE_URL  = ("https://physionet.org/files/challenge-2019/1.0.0/"
             "training/training_setA/")
N_PATIENTS = 20336

psv_dir.mkdir(exist_ok=True)
existing = set(f.name for f in psv_dir.glob("*.psv"))
to_download = [f"p{i:06d}.psv" for i in range(1, N_PATIENTS + 1)
               if f"p{i:06d}.psv" not in existing]

if to_download:
    import concurrent.futures, time
    print(f"Downloading {len(to_download):,} PSV files (parallel, 30 workers) ...")

    def fetch(fname):
        url  = BASE_URL + fname
        dest = psv_dir / fname
        try:
            urllib.request.urlretrieve(url, dest)
            return True
        except Exception:
            return False

    ok = err = 0
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=30) as pool:
        for i, result in enumerate(pool.map(fetch, to_download), 1):
            if result: ok += 1
            else:       err += 1
            if i % 2000 == 0:
                elapsed = time.time() - t0
                print(f"  {i:>6}/{len(to_download):,}  ✓{ok}  ✗{err}  "
                      f"({elapsed:.0f}s elapsed)")
    print(f"  Done: {ok} OK, {err} errors in {time.time()-t0:.0f}s")
else:
    print(f"PSV files already present at {psv_dir}")

psv_files = sorted(psv_dir.glob("*.psv"))
print(f"Found {len(psv_files):,} patient files")


# ── 2. Parse PSV files → patient-level records ───────────────────────────────
print("Parsing patient files ...")

records    = []          # patient-level survival info
tensor_X   = []          # (T, D) per patient — raw hourly series
traj_rows  = []          # trajectory features for XGBoost-AFT

def compute_traj_stats(series):
    """8 summary statistics per feature column."""
    out = {}
    for col in FEAT_NAMES:
        vals = series[col].dropna().values
        if len(vals) == 0:
            for suffix in ("mean","std","min","max","first","last","delta","slope"):
                out[f"{col}_{suffix}"] = np.nan
        else:
            out[f"{col}_mean"]  = np.nanmean(vals)
            out[f"{col}_std"]   = np.nanstd(vals) if len(vals) > 1 else 0.0
            out[f"{col}_min"]   = np.nanmin(vals)
            out[f"{col}_max"]   = np.nanmax(vals)
            out[f"{col}_first"] = vals[0]
            out[f"{col}_last"]  = vals[-1]
            out[f"{col}_delta"] = vals[-1] - vals[0]
            if len(vals) >= 2:
                idx = np.arange(len(vals))
                out[f"{col}_slope"] = float(np.polyfit(idx, vals, 1)[0])
            else:
                out[f"{col}_slope"] = 0.0
    return out

for i, fp in enumerate(psv_files):
    if i % 2000 == 0:
        print(f"  {i:>6}/{len(psv_files):,}")

    df = pd.read_csv(fp, sep="|")

    # ── survival label ──────────────────────────────────────────────────────
    sepsis_rows = df.index[df["SepsisLabel"] == 1].tolist()
    if sepsis_rows:
        os_time  = float(sepsis_rows[0]) + 1   # hours to sepsis onset
        os_event = 1
    else:
        os_time  = float(len(df))              # full ICU stay (uncapped)
        os_event = 0

    # INPUT: first HORIZON hours for ALL patients (no truncation at event time)
    # This prevents sequence length from encoding the survival label.
    df = df.head(HORIZON)
    n_hours = len(df)

    if n_hours < 2:               # skip trivially short stays
        continue

    # NOTE: os_time is NOT capped at HORIZON so censored patients with long
    # stays (os_time > HORIZON) serve as proper controls in tdAUC computation.

    # ── select columns ──────────────────────────────────────────────────────
    for col in P2019_COLS:
        if col not in df.columns:
            df[col] = np.nan
    df = df[P2019_COLS].copy()
    df.columns = FEAT_NAMES

    # ── admission features (first non-NaN per feature) ──────────────────────
    adm = {}
    for col in FEAT_NAMES:
        vals = df[col].dropna().values
        adm[col] = float(vals[0]) if len(vals) > 0 else np.nan

    patient_id = fp.stem   # e.g. p000001
    records.append({"Patient": patient_id, "os_time": os_time,
                    "os_event": os_event, **adm})

    # ── 3-D tensor (pad with NaN to HORIZON) ───────────────────────────────
    mat = np.full((HORIZON, D), np.nan)
    mat[:n_hours, :] = df.values.astype(float)
    tensor_X.append(mat)

    # ── trajectory stats ────────────────────────────────────────────────────
    traj = {"Patient": patient_id, "os_time": os_time, "os_event": os_event}
    traj.update(compute_traj_stats(df))
    traj_rows.append(traj)

print(f"\nParsed {len(records):,} patients")

# ── 3. Save outputs ──────────────────────────────────────────────────────────
survival_df = pd.DataFrame(records).reset_index(drop=True)
print(f"Event rate: {survival_df['os_event'].mean():.1%}  "
      f"({survival_df['os_event'].sum()} events / {len(survival_df)} patients)")
survival_df.to_parquet(PROC_DIR / "p2019_survival.parquet", index=False)
print(f"Saved → {PROC_DIR}/p2019_survival.parquet")

traj_df = pd.DataFrame(traj_rows).reset_index(drop=True)
traj_df.to_parquet(PROC_DIR / "p2019_trajectory.parquet", index=False)
print(f"Saved → {PROC_DIR}/p2019_trajectory.parquet")

# Align tensor with survival_df order
np.savez_compressed(
    PROC_DIR / "p2019_tensor.npz",
    X = np.stack(tensor_X).astype(np.float32),  # (N, T, D)
    t = survival_df["os_time"].values.astype(np.float32),
    e = survival_df["os_event"].values.astype(np.int8),
    feat_names = np.array(FEAT_NAMES),
)
print(f"Saved tensor shape: {np.stack(tensor_X).shape}")
print("\n=== Preprocessing complete ===")
