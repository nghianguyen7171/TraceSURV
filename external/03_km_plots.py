"""
Step 3: Generate KM curves for PhysioNet 2019 external validation.
Re-runs Cox-Ridge, XGBoost-AFT, TraceSURV (same parameters as 02_run_experiments.py)
and saves OOF risk scores + KM figure.
Dynamic-DeepHit excluded (C < 0.5, below chance; known pycox grid issue).
"""
import warnings; warnings.filterwarnings("ignore")
import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from sksurv.metrics import concordance_index_censored

# ── Paths ─────────────────────────────────────────────────────────────────────
PROC_DIR  = Path("/Users/nguyennghia/PROJECT/SA/CNUH_data/External_exp/processed")
RES_DIR   = Path("/Users/nguyennghia/PROJECT/SA/CNUH_data/External_exp/results")
SCORE_DIR = RES_DIR / "oof_scores"
IMG_DIR   = Path("/Users/nguyennghia/PROJECT/SA/paper/cnuh/images")
SCORE_DIR.mkdir(exist_ok=True)

N_FOLDS = 5
SEED    = 42
device  = (torch.device("mps")  if torch.backends.mps.is_available() else
           torch.device("cuda") if torch.cuda.is_available() else
           torch.device("cpu"))
print(f"Device: {device}")

# ── Load data ─────────────────────────────────────────────────────────────────
surv      = pd.read_parquet(PROC_DIR / "p2019_survival.parquet")
traj      = pd.read_parquet(PROC_DIR / "p2019_trajectory.parquet")
npz       = np.load(PROC_DIR / "p2019_tensor.npz", allow_pickle=True)
X_tensor  = npz["X"].astype(np.float32)          # (N, 48, 20)
t_all     = surv["os_time"].values.astype(float)
e_all     = surv["os_event"].values.astype(int)
feat_names = list(npz["feat_names"])
N, T, D   = X_tensor.shape
print(f"N={N}, T={T}, D={D}, events={e_all.sum()} ({e_all.mean():.1%})")

adm_cols   = feat_names
X_adm_raw  = surv[adm_cols].values.astype(float)
traj_cols  = [c for c in traj.columns if c not in ("Patient","os_time","os_event")]
X_traj_raw = traj[traj_cols].values.astype(float)

skf   = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(skf.split(np.zeros(N), e_all))


# ── Helpers ───────────────────────────────────────────────────────────────────
def impute_scale_2d(X_tr, X_va):
    imp = SimpleImputer(strategy="median")
    scl = StandardScaler()
    return scl.fit_transform(imp.fit_transform(X_tr)), scl.transform(imp.transform(X_va))

def impute_scale_3d(X_tr_raw, X_va_raw):
    Nt, T, D = X_tr_raw.shape
    Xtr, Xva = X_tr_raw.copy(), X_va_raw.copy()
    med  = np.nanmedian(Xtr.reshape(-1, D), axis=0)
    mu   = np.nanmean(Xtr.reshape(-1, D), axis=0)
    sig  = np.nanstd(Xtr.reshape(-1, D), axis=0) + 1e-8
    for d in range(D):
        Xtr[:,:,d] = np.where(np.isnan(Xtr[:,:,d]), med[d], Xtr[:,:,d])
        Xva[:,:,d] = np.where(np.isnan(Xva[:,:,d]), med[d], Xva[:,:,d])
        Xtr[:,:,d] = (Xtr[:,:,d] - mu[d]) / sig[d]
        Xva[:,:,d] = (Xva[:,:,d] - mu[d]) / sig[d]
    return Xtr, Xva

def make_mask(X_raw):
    return np.all(np.isnan(X_raw), axis=-1)


# ── 1. Cox-Ridge ──────────────────────────────────────────────────────────────
SCORE_FILE_COX = SCORE_DIR / "cox_ridge_oof.npy"
if SCORE_FILE_COX.exists():
    print("Cox-Ridge: loading saved scores")
    oof_cox = np.load(SCORE_FILE_COX)
else:
    print("Cox-Ridge: running 5-fold CV ...")
    from lifelines import CoxPHFitter
    oof_cox = np.zeros(N)
    for i, (tr, va) in enumerate(folds):
        X_tr, X_va = impute_scale_2d(X_adm_raw[tr], X_adm_raw[va])
        df_tr = pd.DataFrame(X_tr, columns=feat_names)
        df_tr["os_time"] = t_all[tr]; df_tr["os_event"] = e_all[tr]
        cph = CoxPHFitter(penalizer=1.0)
        cph.fit(df_tr, duration_col="os_time", event_col="os_event")
        oof_cox[va] = cph.predict_partial_hazard(pd.DataFrame(X_va, columns=feat_names)).values
        c = concordance_index_censored(e_all[va].astype(bool), t_all[va], oof_cox[va])[0]
        print(f"  Fold {i+1}: C={c:.4f}")
    np.save(SCORE_FILE_COX, oof_cox)

c_cox = concordance_index_censored(e_all.astype(bool), t_all, oof_cox)[0]
print(f"Cox-Ridge OOF C = {c_cox:.4f}")


# ── 2. XGBoost-AFT ────────────────────────────────────────────────────────────
SCORE_FILE_XGB = SCORE_DIR / "xgboost_aft_oof.npy"
if SCORE_FILE_XGB.exists():
    print("XGBoost-AFT: loading saved scores")
    oof_xgb = np.load(SCORE_FILE_XGB)
else:
    print("XGBoost-AFT: running 5-fold CV ...")
    import xgboost as xgb
    oof_xgb = np.zeros(N)
    for i, (tr, va) in enumerate(folds):
        X_tr, X_va = impute_scale_2d(X_traj_raw[tr], X_traj_raw[va])
        t_tr, e_tr = t_all[tr], e_all[tr]
        y_lo = t_tr.copy().astype(float)
        y_hi = np.where(e_tr == 1, t_tr, np.inf)
        dtrain = xgb.DMatrix(X_tr)
        dtrain.set_float_info("label_lower_bound", y_lo)
        dtrain.set_float_info("label_upper_bound", y_hi)
        params = {"objective":"survival:aft","eval_metric":"aft-nloglik",
                  "aft_loss_distribution":"normal","aft_loss_distribution_scale":1.0,
                  "tree_method":"hist","max_depth":6,"learning_rate":0.05,
                  "subsample":0.8,"colsample_bytree":0.8,"min_child_weight":5,"verbosity":0}
        bst = xgb.train(params, dtrain, num_boost_round=300, verbose_eval=False)
        oof_xgb[va] = -bst.predict(xgb.DMatrix(X_va))
        c = concordance_index_censored(e_all[va].astype(bool), t_all[va], oof_xgb[va])[0]
        print(f"  Fold {i+1}: C={c:.4f}")
    np.save(SCORE_FILE_XGB, oof_xgb)

c_xgb = concordance_index_censored(e_all.astype(bool), t_all, oof_xgb)[0]
print(f"XGBoost-AFT OOF C = {c_xgb:.4f}")


# ── 3. TraceSURV ──────────────────────────────────────────────────────────────
SCORE_FILE_TS = SCORE_DIR / "tracesurv_oof.npy"
if SCORE_FILE_TS.exists():
    print("TraceSURV: loading saved scores")
    oof_ts = np.load(SCORE_FILE_TS)
else:
    print("TraceSURV: running 5-fold CV ...")

    class PositionalEncoding(nn.Module):
        def __init__(self, d, max_len=200):
            super().__init__()
            pe = torch.zeros(max_len, d)
            pos = torch.arange(max_len).unsqueeze(1).float()
            div = torch.exp(torch.arange(0, d, 2).float() * (-np.log(10000.0) / d))
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer("pe", pe.unsqueeze(0))
        def forward(self, x):
            return x + self.pe[:, :x.size(1)]

    class TraceSURV_P2019(nn.Module):
        def __init__(self, D=20, T=48, d=16, n_heads=4, dropout=0.2):
            super().__init__()
            self.temporal_proj = nn.Linear(D, d)
            self.temporal_pe   = PositionalEncoding(d, T)
            enc1 = nn.TransformerEncoderLayer(d, n_heads, d*4, dropout, batch_first=True, norm_first=True)
            self.temporal_enc  = nn.TransformerEncoder(enc1, 2)
            self.feature_proj  = nn.Linear(3, d)
            self.feature_pe    = PositionalEncoding(d, D)
            enc2 = nn.TransformerEncoderLayer(d, n_heads, d*4, dropout, batch_first=True, norm_first=True)
            self.feature_enc   = nn.TransformerEncoder(enc2, 2)
            self.cross_attn    = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
            self.fusion = nn.Sequential(
                nn.LayerNorm(d*3), nn.Linear(d*3, d*2), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(d*2, 1))
        def forward(self, x, mask):
            B, T, D = x.shape
            h = self.temporal_enc(self.temporal_pe(self.temporal_proj(x)),
                                   src_key_padding_mask=mask)
            m = (~mask).float().unsqueeze(-1)
            h_time = (h * m).sum(1) / m.sum(1).clamp(min=1)
            x_adm  = x[:, 0, :]
            x_mean = x.mean(1)
            li = (~mask).float().cumsum(1).argmax(1)
            x_last = x[torch.arange(B), li, :]
            S = torch.stack([x_adm, x_mean, x_last], dim=-1)
            H_feat = self.feature_enc(self.feature_pe(self.feature_proj(S)))
            h_feat = H_feat.mean(1)
            h_cross, _ = self.cross_attn(h_time.unsqueeze(1), H_feat, H_feat)
            h_cross = h_cross.squeeze(1)
            return self.fusion(torch.cat([h_time, h_feat, h_cross], -1)).squeeze(-1)

    def cox_loss(risk, t, e):
        order = torch.argsort(t, descending=True)
        r, ev = risk[order], e[order].float()
        lcs = torch.logcumsumexp(r, 0)
        return -torch.sum(ev * (r - lcs)) / (ev.sum() + 1e-8)

    oof_ts = np.zeros(N)
    for fold_i, (tr, va) in enumerate(folds):
        print(f"  Fold {fold_i+1}/5 ...")
        X_tr, X_va = impute_scale_3d(X_tensor[tr], X_tensor[va])
        mask_tr = torch.tensor(make_mask(X_tensor[tr]), dtype=torch.bool).to(device)
        mask_va = torch.tensor(make_mask(X_tensor[va]), dtype=torch.bool).to(device)
        Xtr = torch.tensor(X_tr, dtype=torch.float32).to(device)
        Xva = torch.tensor(X_va, dtype=torch.float32).to(device)
        t_tr_ = torch.tensor(t_all[tr], dtype=torch.float32).to(device)
        e_tr_ = torch.tensor(e_all[tr], dtype=torch.float32).to(device)

        model = TraceSURV_P2019(D=D, T=T, d=16, n_heads=4).to(device)
        opt   = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)
        sch   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=150, eta_min=5e-6)
        best_loss, patience, best_state = np.inf, 0, None
        n_tr = len(tr)

        for ep in range(150):
            model.train()
            perm = torch.randperm(n_tr)
            ep_loss, nb = 0.0, 0
            for s in range(0, n_tr, 512):
                idx = perm[s:s+512]
                loss = cox_loss(model(Xtr[idx], mask_tr[idx]), t_tr_[idx], e_tr_[idx])
                opt.zero_grad(); loss.backward(); opt.step()
                ep_loss += loss.item(); nb += 1
            sch.step()
            ep_loss /= max(nb, 1)
            if ep_loss < best_loss:
                best_loss = ep_loss; patience = 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience += 1
            if patience >= 20: break

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            oof_ts[va] = model(Xva, mask_va).cpu().numpy()
        c = concordance_index_censored(e_all[va].astype(bool), t_all[va], oof_ts[va])[0]
        print(f"    Fold {fold_i+1}: C={c:.4f} (ep={ep+1})")

    np.save(SCORE_FILE_TS, oof_ts)

c_ts = concordance_index_censored(e_all.astype(bool), t_all, oof_ts)[0]
print(f"TraceSURV OOF C = {c_ts:.4f}")


# ── 4. KM curves ──────────────────────────────────────────────────────────────
print("\nGenerating KM figure ...")

models_data = [
    ("Cox-Ridge",    oof_cox, c_cox, "#2166ac"),
    ("XGBoost-AFT",  oof_xgb, c_xgb, "#1a7837"),
    ("TraceSURV",    oof_ts,  c_ts,  "#b2182b"),
]

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
fig.patch.set_facecolor("white")

for ax, (name, risk, c_val, col_high) in zip(axes, models_data):
    ax.set_facecolor("white")
    median_r = np.median(risk)
    high = risk >= median_r
    low  = ~high

    t_hi, e_hi = t_all[high], e_all[high]
    t_lo, e_lo = t_all[low],  e_all[low]

    lr = logrank_test(t_hi, t_lo, e_hi, e_lo)
    p  = lr.p_value
    p_str = f"p < 0.001" if p < 0.001 else f"p = {p:.3f}"

    kmf_hi = KaplanMeierFitter()
    kmf_lo = KaplanMeierFitter()
    kmf_hi.fit(t_hi, e_hi, label=f"High risk (n={high.sum():,})")
    kmf_lo.fit(t_lo, e_lo, label=f"Low risk  (n={low.sum():,})")

    kmf_hi.plot_survival_function(ax=ax, ci_show=True,
                                   color=col_high, linewidth=2.0)
    kmf_lo.plot_survival_function(ax=ax, ci_show=True,
                                   color="#74add1", linewidth=2.0,
                                   linestyle="--")

    ax.set_title(f"{name}", fontsize=13, fontweight="bold", pad=8)
    ax.set_xlabel("Time (hours)", fontsize=11)
    if ax == axes[0]:
        ax.set_ylabel("Survival probability", fontsize=11)
    ax.set_ylim(0.75, 1.02)
    ax.set_xlim(0, 50)
    ax.spines[["top","right"]].set_visible(False)

    # Annotation box
    ax.text(0.97, 0.97,
            f"C = {c_val:.3f}\n{p_str}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=10, bbox=dict(boxstyle="round,pad=0.35",
                                   facecolor="white", edgecolor="gray",
                                   alpha=0.85))

    # Patients-at-risk table
    eval_pts = [0, 12, 24, 36, 48]
    y_tbl = -0.22
    ax.text(-0.02, y_tbl - 0.06, "At risk:", transform=ax.transAxes,
            fontsize=7.5, va="top", color="gray")
    ax.text(-0.02, y_tbl - 0.14, "High:", transform=ax.transAxes,
            fontsize=7.5, va="top", color=col_high)
    ax.text(-0.02, y_tbl - 0.22, "Low:", transform=ax.transAxes,
            fontsize=7.5, va="top", color="#74add1")

    for ep in eval_pts:
        n_hi = (t_hi >= ep).sum()
        n_lo = (t_lo >= ep).sum()
        xfrac = ep / 50.0 * 0.88 + 0.09
        ax.text(xfrac, y_tbl - 0.14, str(n_hi), transform=ax.transAxes,
                ha="center", fontsize=7.5, va="top", color=col_high)
        ax.text(xfrac, y_tbl - 0.22, str(n_lo), transform=ax.transAxes,
                ha="center", fontsize=7.5, va="top", color="#74add1")
        ax.text(xfrac, y_tbl - 0.06, str(ep), transform=ax.transAxes,
                ha="center", fontsize=7.5, va="top", color="gray")

    ax.legend(loc="lower left", fontsize=9, framealpha=0.85)

fig.suptitle("PhysioNet 2019 Set A — External Validation: Risk Stratification",
             fontsize=13, y=1.01, fontweight="bold")
plt.tight_layout(rect=[0, 0.12, 1, 1])

out = IMG_DIR / "cnuh_fig_ext_km.png"
plt.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
print(f"Saved: {out}")
