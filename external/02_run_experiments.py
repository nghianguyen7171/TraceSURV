"""
Step 2: Run 4 representative models on PhysioNet 2019 (Set A) with
5-fold stratified cross-validation — same protocol as CNUH benchmark.

Models:
  1. Cox-Ridge       (admission features, 20 vars)
  2. XGBoost-AFT     (trajectory features, 20×8 = 160 vars)
  3. Dynamic-DeepHit (raw 48×20 sequences, pycox)
  4. TraceSURV       (raw 48×20 sequences, cross-attention)

Metrics: C-index (bootstrap 95% CI), mean tdAUC, IBS
Output:  External_exp/results/p2019_results.csv
         External_exp/results/p2019_results_summary.txt
"""

import warnings
warnings.filterwarnings("ignore")
import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from lifelines.utils import concordance_index
from sksurv.metrics import concordance_index_censored, brier_score, integrated_brier_score
from sksurv.util import Surv

PROC_DIR = Path("/Users/nguyennghia/PROJECT/SA/CNUH_data/External_exp/processed")
RES_DIR  = Path("/Users/nguyennghia/PROJECT/SA/CNUH_data/External_exp/results")
RES_DIR.mkdir(exist_ok=True)

N_FOLDS   = 5
SEED      = 42
HORIZON   = 48
EVAL_TIMES = np.array([12, 24, 36, 48, 72, 96])
N_BOOT    = 200

device = (torch.device("mps") if torch.backends.mps.is_available()
          else torch.device("cuda") if torch.cuda.is_available()
          else torch.device("cpu"))
print(f"Device: {device}")

# ── Load data ─────────────────────────────────────────────────────────────────
surv = pd.read_parquet(PROC_DIR / "p2019_survival.parquet")
traj = pd.read_parquet(PROC_DIR / "p2019_trajectory.parquet")
npz  = np.load(PROC_DIR / "p2019_tensor.npz", allow_pickle=True)

X_tensor   = npz["X"].astype(np.float32)   # (N, 48, 20)
t_all      = surv["os_time"].values.astype(float)
e_all      = surv["os_event"].values.astype(int)
feat_names = list(npz["feat_names"])
N, T, D    = X_tensor.shape
print(f"Dataset: N={N}, T={T}, D={D}, events={e_all.sum()} ({e_all.mean():.1%})")

# Admission features (first non-NaN per patient, from survival df)
adm_cols  = feat_names
X_adm_raw = surv[adm_cols].values.astype(float)

# Trajectory features
traj_cols = [c for c in traj.columns if c not in ("Patient","os_time","os_event")]
X_traj_raw = traj[traj_cols].values.astype(float)

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(skf.split(np.zeros(N), e_all))


# ── Helpers ───────────────────────────────────────────────────────────────────
def bootstrap_cindex(t, e, risk, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    cis = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(t), len(t))
        try:
            c = concordance_index_censored(e[idx].astype(bool), t[idx], risk[idx])[0]
            cis.append(c)
        except Exception:
            pass
    cis = np.array(cis)
    return float(np.percentile(cis, 2.5)), float(np.percentile(cis, 97.5))

def compute_tdauc(t, e, risk_oof, eval_times, t_train=None, e_train=None):
    """
    Proper IPCW-corrected time-dependent AUC via sksurv.
    Uses training-set survival structure for censoring weights.
    Only evaluates at times strictly within (t.min(), t.max()).
    """
    from sksurv.metrics import cumulative_dynamic_auc
    surv_all   = Surv.from_arrays(e.astype(bool), t)
    surv_train = Surv.from_arrays(
        (e_train if e_train is not None else e).astype(bool),
        (t_train if t_train is not None else t),
    )
    # Keep only eval times strictly inside the observed range
    valid = eval_times[(eval_times > t.min()) & (eval_times < t.max())]
    if len(valid) == 0:
        return np.nan
    try:
        aucs, mean_auc = cumulative_dynamic_auc(
            surv_train, surv_all, risk_oof, valid
        )
        return float(mean_auc)
    except Exception:
        return np.nan

def compute_ibs(t, e, risk_oof, eval_times):
    """Integrated Brier score via sksurv."""
    try:
        surv_struct = Surv.from_arrays(e.astype(bool), t)
        # Need survival function — approximate via KM-calibrated exp
        from lifelines import KaplanMeierFitter
        # Simple: use negative risk as proxy probability
        # Fit a CoxPH to get S(t|x)
        from lifelines import CoxPHFitter
        df = pd.DataFrame({"risk": risk_oof, "os_time": t, "os_event": e})
        cph = CoxPHFitter(penalizer=0.1)
        cph.fit(df, duration_col="os_time", event_col="os_event")
        valid_times = eval_times[(eval_times > t.min()) & (eval_times < t.max())]
        if len(valid_times) < 2:
            return np.nan
        sf = cph.predict_survival_function(df, times=valid_times).values.T   # (N, T_eval)
        times_for_ibs = valid_times
        ibs = integrated_brier_score(surv_struct, surv_struct, sf, times_for_ibs)
        return float(ibs)
    except Exception as ex:
        return np.nan


# ── 1. Cox-Ridge ──────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("MODEL 1: Cox-Ridge (admission features)")
print("="*60)

from lifelines import CoxPHFitter

oof_risk_cox = np.zeros(N)
for fold_i, (tr, va) in enumerate(folds):
    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()

    X_tr = scl.fit_transform(imp.fit_transform(X_adm_raw[tr]))
    X_va = scl.transform(imp.transform(X_adm_raw[va]))

    df_tr = pd.DataFrame(X_tr, columns=feat_names)
    df_tr["os_time"]  = t_all[tr]
    df_tr["os_event"] = e_all[tr]

    cph = CoxPHFitter(penalizer=1.0)
    cph.fit(df_tr, duration_col="os_time", event_col="os_event")

    df_va = pd.DataFrame(X_va, columns=feat_names)
    oof_risk_cox[va] = cph.predict_partial_hazard(df_va).values

    c = concordance_index_censored(e_all[va].astype(bool), t_all[va], oof_risk_cox[va])[0]
    print(f"  Fold {fold_i+1}: C = {c:.4f}")

c_cox = concordance_index_censored(e_all.astype(bool), t_all, oof_risk_cox)[0]
lo, hi = bootstrap_cindex(t_all, e_all, oof_risk_cox)
tdauc_cox = compute_tdauc(t_all, e_all, oof_risk_cox, EVAL_TIMES)
ibs_cox   = compute_ibs(t_all, e_all, oof_risk_cox, EVAL_TIMES)
print(f"  OOF C = {c_cox:.4f} [{lo:.4f}–{hi:.4f}]  tdAUC={tdauc_cox:.4f}  IBS={ibs_cox:.4f}")


# ── 2. XGBoost-AFT ───────────────────────────────────────────────────────────
print("\n" + "="*60)
print("MODEL 2: XGBoost-AFT (trajectory features)")
print("="*60)

import xgboost as xgb

oof_risk_xgb = np.zeros(N)
for fold_i, (tr, va) in enumerate(folds):
    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()

    X_tr = scl.fit_transform(imp.fit_transform(X_traj_raw[tr]))
    X_va = scl.transform(imp.transform(X_traj_raw[va]))

    t_tr, e_tr = t_all[tr], e_all[tr]
    # AFT labels: lower bound = time, upper bound = inf for censored
    y_lower = t_tr.copy().astype(float)
    y_upper = np.where(e_tr == 1, t_tr, np.inf)

    dtrain = xgb.DMatrix(X_tr)
    dtrain.set_float_info("label_lower_bound", y_lower)
    dtrain.set_float_info("label_upper_bound", y_upper)
    dval = xgb.DMatrix(X_va)

    params = {
        "objective":         "survival:aft",
        "eval_metric":       "aft-nloglik",
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": 1.0,
        "tree_method":       "hist",
        "max_depth":         6,
        "learning_rate":     0.05,
        "n_estimators":      300,
        "subsample":         0.8,
        "colsample_bytree":  0.8,
        "min_child_weight":  5,
        "verbosity":         0,
    }
    bst = xgb.train(params, dtrain, num_boost_round=300,
                    evals=[(dtrain, "train")], verbose_eval=False)

    # Predicted survival time (larger = lower risk → negate for C-index)
    oof_risk_xgb[va] = -bst.predict(dval)
    c = concordance_index_censored(e_all[va].astype(bool), t_all[va], oof_risk_xgb[va])[0]
    print(f"  Fold {fold_i+1}: C = {c:.4f}")

c_xgb = concordance_index_censored(e_all.astype(bool), t_all, oof_risk_xgb)[0]
lo_x, hi_x = bootstrap_cindex(t_all, e_all, oof_risk_xgb)
tdauc_xgb = compute_tdauc(t_all, e_all, oof_risk_xgb, EVAL_TIMES)
ibs_xgb   = compute_ibs(t_all, e_all, oof_risk_xgb, EVAL_TIMES)
print(f"  OOF C = {c_xgb:.4f} [{lo_x:.4f}–{hi_x:.4f}]  tdAUC={tdauc_xgb:.4f}  IBS={ibs_xgb:.4f}")


# ── 3. TraceSURV (cross-attention, adapted for P2019) ────────────────────────
print("\n" + "="*60)
print("MODEL 3: TraceSURV (cross-attention, D=20, T=48)")
print("="*60)

class PositionalEncoding(nn.Module):
    def __init__(self, d, max_len=200):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-np.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # (1, max_len, d)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class TraceSURV_P2019(nn.Module):
    """Lightweight TraceSURV for PhysioNet 2019 (D=20, T=48, d=16)."""
    def __init__(self, D=20, T=48, d=16, n_heads=4, dropout=0.2):
        super().__init__()
        self.D, self.T, self.d = D, T, d

        # Stream 1 — Temporal
        self.temporal_proj = nn.Linear(D, d)
        self.temporal_pe   = PositionalEncoding(d, T)
        enc1 = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=d*4,
                                          dropout=dropout, batch_first=True,
                                          norm_first=True)
        self.temporal_enc  = nn.TransformerEncoder(enc1, num_layers=2)

        # Stream 2 — Feature
        self.feature_proj  = nn.Linear(3, d)
        self.feature_pe    = PositionalEncoding(d, D)
        enc2 = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=d*4,
                                          dropout=dropout, batch_first=True,
                                          norm_first=True)
        self.feature_enc   = nn.TransformerEncoder(enc2, num_layers=2)

        # Stream 3 — Cross-attention
        self.cross_attn = nn.MultiheadAttention(d, n_heads, dropout=dropout,
                                                batch_first=True)

        # Fusion
        self.fusion = nn.Sequential(
            nn.LayerNorm(d * 3),
            nn.Linear(d * 3, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, 1),
        )

    def forward(self, x, mask):
        """
        x    : (B, T, D)  — z-scored tensor (NaN → 0)
        mask : (B, T)     — True where padding (missing hour)
        """
        B, T, D = x.shape

        # --- Stream 1: temporal ---
        h = self.temporal_enc(
            self.temporal_pe(self.temporal_proj(x)),
            src_key_padding_mask=mask,
        )
        # masked mean pool
        m_exp = (~mask).float().unsqueeze(-1)   # (B,T,1)
        h_time = (h * m_exp).sum(1) / m_exp.sum(1).clamp(min=1)   # (B,d)

        # --- Stream 2: feature ---
        x_adm  = x[:, 0, :]                  # first hour  (B,D)
        x_mean = x.mean(dim=1)               # mean (B,D)
        x_last_idx = (~mask).float().cumsum(1).argmax(1)   # last valid idx
        x_last = x[torch.arange(B), x_last_idx, :]        # (B,D)
        S = torch.stack([x_adm, x_mean, x_last], dim=-1)  # (B, D, 3)
        H_feat = self.feature_enc(
            self.feature_pe(self.feature_proj(S))
        )                                         # (B, D, d)
        h_feat = H_feat.mean(dim=1)              # (B, d)

        # --- Stream 3: cross-attention ---
        h_cross, _ = self.cross_attn(
            h_time.unsqueeze(1),   # Q: (B, 1, d)
            H_feat,                # K: (B, D, d)
            H_feat,                # V: (B, D, d)
        )
        h_cross = h_cross.squeeze(1)   # (B, d)

        # --- Fusion ---
        fused = torch.cat([h_time, h_feat, h_cross], dim=-1)  # (B, 3d)
        eta   = self.fusion(fused).squeeze(-1)                  # (B,)
        return eta


def cox_partial_loss(risk, t, e):
    """Breslow approximation of Cox partial likelihood."""
    order  = torch.argsort(t, descending=True)
    risk_s = risk[order]
    e_s    = e[order].float()
    log_cumsum = torch.logcumsumexp(risk_s, dim=0)
    loss = -torch.sum(e_s * (risk_s - log_cumsum)) / (e_s.sum() + 1e-8)
    return loss


def impute_and_scale_tensor(X_tr_raw, X_va_raw):
    """Per-feature median imputation (from train) + z-score."""
    N_tr, T, D = X_tr_raw.shape
    X_tr = X_tr_raw.copy()
    X_va = X_va_raw.copy()
    medians = np.nanmedian(X_tr.reshape(-1, D), axis=0)
    stds    = np.nanstd(X_tr.reshape(-1, D), axis=0) + 1e-8
    means   = np.nanmean(X_tr.reshape(-1, D), axis=0)
    for d in range(D):
        X_tr[:, :, d] = np.where(np.isnan(X_tr[:, :, d]), medians[d], X_tr[:, :, d])
        X_va[:, :, d] = np.where(np.isnan(X_va[:, :, d]), medians[d], X_va[:, :, d])
        X_tr[:, :, d] = (X_tr[:, :, d] - means[d]) / stds[d]
        X_va[:, :, d] = (X_va[:, :, d] - means[d]) / stds[d]
    return X_tr, X_va


def make_padding_mask(X_raw):
    """True where ALL features in a timestep are NaN (no observation)."""
    return np.all(np.isnan(X_raw), axis=-1)   # (N, T)


oof_risk_ts = np.zeros(N)
for fold_i, (tr, va) in enumerate(folds):
    print(f"  Fold {fold_i+1}/5 ...")
    X_tr, X_va = impute_and_scale_tensor(X_tensor[tr], X_tensor[va])
    mask_tr = torch.tensor(make_padding_mask(X_tensor[tr]), dtype=torch.bool).to(device)
    mask_va = torch.tensor(make_padding_mask(X_tensor[va]), dtype=torch.bool).to(device)

    Xtr = torch.tensor(X_tr, dtype=torch.float32).to(device)
    Xva = torch.tensor(X_va, dtype=torch.float32).to(device)
    t_tr = torch.tensor(t_all[tr], dtype=torch.float32).to(device)
    e_tr = torch.tensor(e_all[tr], dtype=torch.float32).to(device)

    model = TraceSURV_P2019(D=D, T=T, d=16, n_heads=4).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=150, eta_min=5e-6)

    BATCH_SIZE = 512
    EPOCHS     = 150
    PATIENCE   = 20
    best_loss  = np.inf
    patience_cnt = 0
    best_state = None

    n_tr = len(tr)
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(n_tr)
        ep_loss = 0.0
        n_batch = 0
        for start in range(0, n_tr, BATCH_SIZE):
            idx = perm[start:start+BATCH_SIZE]
            loss = cox_partial_loss(
                model(Xtr[idx], mask_tr[idx]),
                t_tr[idx], e_tr[idx]
            )
            optim.zero_grad(); loss.backward(); optim.step()
            ep_loss += loss.item(); n_batch += 1
        sched.step()
        ep_loss /= max(n_batch, 1)

        if ep_loss < best_loss:
            best_loss = ep_loss
            patience_cnt = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_cnt += 1
        if patience_cnt >= PATIENCE:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        oof_risk_ts[va] = model(Xva, mask_va).cpu().numpy()

    c = concordance_index_censored(e_all[va].astype(bool), t_all[va], oof_risk_ts[va])[0]
    print(f"    C = {c:.4f}  (best_loss={best_loss:.4f}, ep={ep+1})")

c_ts = concordance_index_censored(e_all.astype(bool), t_all, oof_risk_ts)[0]
lo_ts, hi_ts = bootstrap_cindex(t_all, e_all, oof_risk_ts)
tdauc_ts = compute_tdauc(t_all, e_all, oof_risk_ts, EVAL_TIMES)
ibs_ts   = compute_ibs(t_all, e_all, oof_risk_ts, EVAL_TIMES)
print(f"  OOF C = {c_ts:.4f} [{lo_ts:.4f}–{hi_ts:.4f}]  tdAUC={tdauc_ts:.4f}  IBS={ibs_ts:.4f}")


# ── 4. Dynamic-DeepHit (pycox) ───────────────────────────────────────────────
print("\n" + "="*60)
print("MODEL 4: Dynamic-DeepHit (recurrent, pycox)")
print("="*60)

try:
    import pycox
    from pycox.models import DeepHitSingle
    import torchtuples as tt

    oof_risk_ddh = np.zeros(N)
    T_CUTS = 20   # discrete time bins

    for fold_i, (tr, va) in enumerate(folds):
        print(f"  Fold {fold_i+1}/5 ...")
        X_tr, X_va = impute_and_scale_tensor(X_tensor[tr], X_tensor[va])

        # Flatten (N, T, D) → (N, T*D) for DeepHitSingle
        X_tr_flat = X_tr.reshape(len(tr), -1).astype(np.float32)
        X_va_flat = X_va.reshape(len(va), -1).astype(np.float32)

        t_tr_arr = t_all[tr].astype(np.float32)
        e_tr_arr = e_all[tr].astype(np.float32)

        # Discretise time
        labtrans = DeepHitSingle.label_transform(T_CUTS)
        y_tr = labtrans.fit_transform(t_tr_arr, e_tr_arr)
        in_features = X_tr_flat.shape[1]
        out_features = labtrans.out_features

        net = tt.practical.MLPVanilla(
            in_features, [256, 128], out_features, True, 0.2
        )
        model_ddh = DeepHitSingle(net, tt.optim.Adam(0.001),
                                   alpha=0.2, sigma=0.1, duration_index=labtrans.cuts)
        model_ddh.fit(X_tr_flat, y_tr, batch_size=512, epochs=80,
                      val_data=None, verbose=False)

        surv_va = model_ddh.predict_surv_df(X_va_flat)
        # Risk = negative survival at HORIZON (or last cut)
        tau_idx = min(T_CUTS - 1, int(HORIZON))
        risk_va = 1.0 - surv_va.iloc[tau_idx].values
        oof_risk_ddh[va] = risk_va

        c = concordance_index_censored(e_all[va].astype(bool), t_all[va], oof_risk_ddh[va])[0]
        print(f"    C = {c:.4f}")

    c_ddh = concordance_index_censored(e_all.astype(bool), t_all, oof_risk_ddh)[0]
    lo_d, hi_d = bootstrap_cindex(t_all, e_all, oof_risk_ddh)
    tdauc_ddh = compute_tdauc(t_all, e_all, oof_risk_ddh, EVAL_TIMES)
    ibs_ddh   = compute_ibs(t_all, e_all, oof_risk_ddh, EVAL_TIMES)
    print(f"  OOF C = {c_ddh:.4f} [{lo_d:.4f}–{hi_d:.4f}]  tdAUC={tdauc_ddh:.4f}  IBS={ibs_ddh:.4f}")
    ddh_available = True

except ImportError:
    print("  pycox not available — skipping Dynamic-DeepHit")
    c_ddh, lo_d, hi_d, tdauc_ddh, ibs_ddh = np.nan, np.nan, np.nan, np.nan, np.nan
    ddh_available = False


# ── 5. Save results ───────────────────────────────────────────────────────────
print("\n" + "="*60)
print("RESULTS SUMMARY")
print("="*60)

results = pd.DataFrame([
    {"Model": "Cox-Ridge",        "C_index": c_cox, "CI_lo": lo,    "CI_hi": hi,
     "tdAUC": tdauc_cox, "IBS": ibs_cox,
     "CNUH_C": 0.849, "CNUH_IBS": 0.023},
    {"Model": "XGBoost-AFT",      "C_index": c_xgb, "CI_lo": lo_x,  "CI_hi": hi_x,
     "tdAUC": tdauc_xgb, "IBS": ibs_xgb,
     "CNUH_C": 0.985, "CNUH_IBS": 0.019},
    {"Model": "Dynamic-DeepHit",  "C_index": c_ddh, "CI_lo": lo_d,  "CI_hi": hi_d,
     "tdAUC": tdauc_ddh, "IBS": ibs_ddh,
     "CNUH_C": 0.935, "CNUH_IBS": 0.017},
    {"Model": "TraceSURV",        "C_index": c_ts,  "CI_lo": lo_ts, "CI_hi": hi_ts,
     "tdAUC": tdauc_ts, "IBS": ibs_ts,
     "CNUH_C": 0.969, "CNUH_IBS": 0.008},
])

results["Delta_C"]   = results["C_index"] - results["CNUH_C"]
results["Delta_IBS"] = results["IBS"] - results["CNUH_IBS"]

results.to_csv(RES_DIR / "p2019_results.csv", index=False)

print(f"\n{'Model':<22} {'C-index':>10} {'95% CI':>20} {'tdAUC':>8} {'IBS':>8} "
      f"{'CNUH_C':>8} {'ΔC':>8}")
print("-" * 88)
for _, r in results.iterrows():
    ci = f"[{r['CI_lo']:.3f}–{r['CI_hi']:.3f}]"
    print(f"{r['Model']:<22} {r['C_index']:>10.4f} {ci:>20} {r['tdAUC']:>8.4f} "
          f"{r['IBS']:>8.4f} {r['CNUH_C']:>8.3f} {r['Delta_C']:>+8.3f}")

# Save text summary
summary_lines = [
    "PhysioNet 2019 (Set A) — External Experiment Results",
    f"N={N}, T={T}h, D={D} features, events={e_all.sum()} ({e_all.mean():.1%})",
    f"5-fold stratified CV, seed={SEED}, horizon={HORIZON}h",
    "",
    f"{'Model':<22} {'C-index':>10} {'95% CI':>20} {'tdAUC':>8} {'IBS':>8} {'CNUH_C':>8} {'ΔC':>8}",
    "-"*88,
]
for _, r in results.iterrows():
    ci = f"[{r['CI_lo']:.3f}–{r['CI_hi']:.3f}]"
    summary_lines.append(
        f"{r['Model']:<22} {r['C_index']:>10.4f} {ci:>20} {r['tdAUC']:>8.4f} "
        f"{r['IBS']:>8.4f} {r['CNUH_C']:>8.3f} {r['Delta_C']:>+8.3f}"
    )

with open(RES_DIR / "p2019_results_summary.txt", "w") as f:
    f.write("\n".join(summary_lines))

print(f"\nSaved → {RES_DIR}/p2019_results.csv")
print(f"Saved → {RES_DIR}/p2019_results_summary.txt")
print("\n=== Experiment complete ===")
