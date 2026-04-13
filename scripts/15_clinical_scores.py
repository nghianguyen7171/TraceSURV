"""CNUH ICU — MEWS and NEWS Clinical Scoring Baseline

Computes Modified Early Warning Score (MEWS) and National Early Warning Score
(NEWS) from admission-time vital signs and evaluates them using the same
multi-metric framework as the 15 models in 12_comprehensive_evaluation.py.

Scoring rules (admission time-point, TS=1):
  MEWS (Subbe et al. 2001):  SBP, HR, RR, Temperature, AVPU=0
  NEWS  (RCP 2012):          SBP, HR, RR, Temperature, SpO2, Supp-O2=0, AVPU=0

Missing-data assumptions (documented as limitations):
  - AVPU / GCS: not available → assigned 0 (Alert) for all patients
  - Supplemental O2 flag (NEWS): not available → assigned 0 (no supplemental O2)
  - SpO2 not monitored (SaO2=65.0 sentinel or SaO2_measured=0):
      assigned score = 0 (assume normal oxygenation)

Evaluation:
  - 5-fold stratified CV; for each fold: fit CoxPH(score) on train, predict on test
  - OOF risk scores + OOF survival functions → C-index, tdAUC @24/48/72h, IBS, Brier
  - 300-bootstrap 95% CIs (matching existing evaluation framework)

Outputs:
  Appends two rows to analysis/tables/cnuh_comprehensive_results.csv
  (MEWS and NEWS; skips rows already present to allow safe re-runs)
"""

import warnings
warnings.filterwarnings("ignore")

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold
from sksurv.metrics import (brier_score, cumulative_dynamic_auc,
                             integrated_brier_score)
from sksurv.util import Surv

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT     = Path("/Users/nguyennghia/PROJECT/SA/CNUH_data")
TBL_DIR  = ROOT / "analysis" / "tables"
DATA_DIR = ROOT / "data"

EVAL_TIMES = np.array([24.0, 48.0, 72.0])
N_FOLDS    = 5
N_BOOT     = 300
SEED       = 42

# ── MEWS scoring (Subbe 2001) ─────────────────────────────────────────────────
def mews_score(sbp, hr, rr, temp):
    """Compute 4-component MEWS (AVPU=0 assumed for all)."""
    score = np.zeros(len(sbp), dtype=float)

    # SBP
    score += np.where(sbp <= 70,  3,
             np.where(sbp <= 80,  2,
             np.where(sbp <= 100, 1,
             np.where(sbp <= 199, 0, 2))))

    # HR
    score += np.where(hr <= 40,  2,
             np.where(hr <= 50,  1,
             np.where(hr <= 100, 0,
             np.where(hr <= 110, 1,
             np.where(hr <= 129, 2, 3)))))

    # RR
    score += np.where(rr <= 8,  2,
             np.where(rr <= 14, 1,
             np.where(rr <= 20, 0,
             np.where(rr <= 29, 2, 3))))

    # Temperature
    score += np.where(temp < 35.0,  2,
             np.where(temp <= 38.4, 0, 2))

    # AVPU = Alert = 0 for all
    return score


# ── NEWS scoring (RCP 2012, v1) ───────────────────────────────────────────────
def news_score(sbp, hr, rr, temp, spo2, spo2_measured):
    """Compute 6-component NEWS (AVPU=0, supplemental O2=0 assumed)."""
    score = np.zeros(len(sbp), dtype=float)

    # RR
    score += np.where(rr <= 8,  3,
             np.where(rr <= 11, 1,
             np.where(rr <= 20, 0,
             np.where(rr <= 24, 2, 3))))

    # SpO2 — if not monitored (sentinel 65.0 or SaO2_measured=0) → score 0
    spo2_safe = np.where(spo2_measured == 1, spo2, 96.0)  # default to normal
    score += np.where(spo2_safe <= 91, 3,
             np.where(spo2_safe <= 93, 2,
             np.where(spo2_safe <= 95, 1, 0)))

    # Supplemental O2: unknown → 0 for all

    # Temperature
    score += np.where(temp <= 35.0,  3,
             np.where(temp <= 36.0,  1,
             np.where(temp <= 38.0,  0,
             np.where(temp <= 39.0,  1, 2))))

    # SBP
    score += np.where(sbp <= 90,  3,
             np.where(sbp <= 100, 2,
             np.where(sbp <= 110, 1,
             np.where(sbp <= 219, 0, 3))))

    # HR
    score += np.where(hr <= 40,  3,
             np.where(hr <= 50,  1,
             np.where(hr <= 90,  0,
             np.where(hr <= 110, 1,
             np.where(hr <= 130, 2, 3)))))

    # AVPU = Alert = 0 for all
    return score


# ── Bootstrap helpers (matching 12_comprehensive_evaluation.py) ───────────────
def _bootstrap_ci_cindex(t, e, preds, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    cis = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(t), len(t))
        if e[idx].sum() < 2:
            continue
        try:
            cis.append(concordance_index(t[idx], -preds[idx], e[idx]))
        except Exception:
            pass
    return float(np.percentile(cis, 2.5)), float(np.percentile(cis, 97.5))


def _bootstrap_tdauc(t, e, preds, eval_times, n_boot=N_BOOT, seed=SEED):
    rng    = np.random.default_rng(seed)
    n      = len(t)
    y_all  = Surv.from_arrays(event=e.astype(bool), time=t)
    min_e  = t[e == 1].min()
    max_e  = t[e == 1].max()
    vtimes = eval_times[(eval_times > min_e) & (eval_times < max_e)]
    if len(vtimes) == 0:
        return {f"tdAUC_{int(vt)}h": (np.nan, np.nan) for vt in eval_times}, (np.nan, np.nan)

    boot_vals = {int(vt): [] for vt in vtimes}
    boot_mean = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if e[idx].sum() < 2:
            continue
        try:
            y_b = Surv.from_arrays(event=e[idx].astype(bool), time=t[idx])
            auc_b, mean_b = cumulative_dynamic_auc(y_b, y_b, preds[idx], vtimes)
            for vt, a in zip(vtimes, auc_b):
                boot_vals[int(vt)].append(a)
            boot_mean.append(mean_b)
        except Exception:
            pass

    ci_per_time = {}
    for vt in eval_times:
        vals = boot_vals.get(int(vt), [])
        if len(vals) >= 10:
            ci_per_time[f"tdAUC_{int(vt)}h"] = (float(np.percentile(vals, 2.5)),
                                                  float(np.percentile(vals, 97.5)))
        else:
            ci_per_time[f"tdAUC_{int(vt)}h"] = (np.nan, np.nan)

    ci_mean = (float(np.percentile(boot_mean, 2.5)),
               float(np.percentile(boot_mean, 97.5))) if len(boot_mean) >= 10 else (np.nan, np.nan)
    return ci_per_time, ci_mean


def _bootstrap_ibs(t, e, oof_S, eval_times, n_boot=N_BOOT, seed=SEED):
    rng   = np.random.default_rng(seed)
    n     = len(t)
    min_e = t[e == 1].min()
    max_e = t[e == 1].max()
    bt    = eval_times[(eval_times > min_e) & (eval_times < max_e)]
    if len(bt) == 0 or oof_S is None:
        ibs_ci = (np.nan, np.nan)
        bs_ci  = {f"BS_{int(vt)}h": (np.nan, np.nan) for vt in eval_times}
        return ibs_ci, bs_ci

    bt_idx    = np.array([np.where(eval_times == b)[0][0] for b in bt])
    boot_ibs  = []
    boot_bs   = {int(b): [] for b in bt}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if e[idx].sum() < 2:
            continue
        try:
            S_b = np.clip(oof_S[idx][:, bt_idx], 1e-6, 1 - 1e-6)
            y_b = Surv.from_arrays(event=e[idx].astype(bool), time=t[idx])
            times_b, bs_b = brier_score(y_b, y_b, S_b, bt)
            for tb, bb in zip(times_b, bs_b):
                boot_bs[int(tb)].append(bb)
            if len(bt) > 1:
                boot_ibs.append(integrated_brier_score(y_b, y_b, S_b, bt))
            else:
                boot_ibs.append(float(bs_b[0]))
        except Exception:
            pass

    ibs_ci = (float(np.percentile(boot_ibs, 2.5)),
              float(np.percentile(boot_ibs, 97.5))) if len(boot_ibs) >= 10 else (np.nan, np.nan)
    bs_ci  = {}
    for vt in eval_times:
        vals = boot_bs.get(int(vt), [])
        bs_ci[f"BS_{int(vt)}h"] = (float(np.percentile(vals, 2.5)),
                                    float(np.percentile(vals, 97.5))) if len(vals) >= 10 else (np.nan, np.nan)
    return ibs_ci, bs_ci


def _bootstrap_event_ratio(t, e, preds, n_boot=N_BOOT, seed=SEED):
    rng  = np.random.default_rng(seed)
    n    = len(t)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if e[idx].sum() < 2:
            continue
        try:
            p_b = preds[idx]
            q33, q67 = np.percentile(p_b, [33.33, 66.67])
            top = p_b >= q67
            bot = p_b <= q33
            if top.sum() < 2 or bot.sum() < 2:
                continue
            n_t, n_b = top.sum(), bot.sum()
            ratio = ((e[idx][top].sum() + 0.5) / n_t) / ((e[idx][bot].sum() + 0.5) / n_b)
            boot.append(ratio)
        except Exception:
            pass
    return (float(np.percentile(boot, 2.5)),
            float(np.percentile(boot, 97.5))) if len(boot) >= 10 else (np.nan, np.nan)


# ── OOF prediction via 5-fold Cox ─────────────────────────────────────────────
def oof_cox_predictions(scores, t, e, eval_times, n_folds=N_FOLDS, seed=SEED):
    """
    5-fold CV: fit CoxPH(score) on train, predict risk + survival on test.
    Returns:
      oof_p : (N,)  OOF linear predictor (risk score, higher = higher risk)
      oof_S : (N, len(eval_times))  OOF survival probability at eval_times
    """
    skf   = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof_p = np.full(len(scores), np.nan)
    oof_S = np.full((len(scores), len(eval_times)), np.nan)

    for fold, (tr_idx, te_idx) in enumerate(skf.split(scores, e)):
        df_tr = pd.DataFrame({"score": scores[tr_idx],
                               "time":  t[tr_idx],
                               "event": e[tr_idx].astype(bool)})
        df_te = pd.DataFrame({"score": scores[te_idx],
                               "time":  t[te_idx],
                               "event": e[te_idx].astype(bool)})

        cox = CoxPHFitter(penalizer=0.1)
        cox.fit(df_tr, duration_col="time", event_col="event")

        # Risk score (partial hazard)
        oof_p[te_idx] = cox.predict_partial_hazard(df_te).values

        # Survival function at eval_times
        sf = cox.predict_survival_function(df_te)   # index=times, cols=patients
        sf_times = sf.index.values
        for j, et in enumerate(eval_times):
            # Interpolate: find closest time ≤ et in the step function
            below = sf_times[sf_times <= et]
            if len(below) == 0:
                oof_S[te_idx, j] = 1.0
            else:
                oof_S[te_idx, j] = sf.loc[below[-1]].values

        log.info(f"  Fold {fold+1}/{n_folds} done")

    return oof_p, oof_S


# ── Full metric computation ───────────────────────────────────────────────────
def compute_all_metrics(name, category, scores, t, e, eval_times):
    log.info(f"\n── {name} ──────────────────────────────────────")

    log.info("  Running 5-fold OOF Cox predictions...")
    oof_p, oof_S = oof_cox_predictions(scores, t, e, eval_times)

    metrics = {"Model": name, "Category": category}

    # C-index
    c = concordance_index(t, -oof_p, e)
    ci_lo, ci_hi = _bootstrap_ci_cindex(t, e, oof_p)
    metrics["C_index"] = c
    metrics["CI_lo"]   = ci_lo
    metrics["CI_hi"]   = ci_hi
    log.info(f"  C-index = {c:.3f} [{ci_lo:.3f}–{ci_hi:.3f}]")

    # tdAUC
    y_all = Surv.from_arrays(event=e.astype(bool), time=t)
    min_ev = t[e == 1].min()
    max_ev = t[e == 1].max()
    vtimes = eval_times[(eval_times > min_ev) & (eval_times < max_ev)]

    if len(vtimes) >= 1:
        try:
            auc_vals, mean_auc = cumulative_dynamic_auc(y_all, y_all, oof_p, vtimes)
            for i, vt in enumerate(vtimes):
                metrics[f"tdAUC_{int(vt)}h"] = float(auc_vals[i])
            metrics["mean_tdAUC"] = float(mean_auc)
            log.info(f"  mean tdAUC = {mean_auc:.3f}")
        except Exception as ex:
            log.warning(f"  tdAUC error: {ex}")
            for vt in eval_times:
                metrics[f"tdAUC_{int(vt)}h"] = np.nan
            metrics["mean_tdAUC"] = np.nan
    else:
        for vt in eval_times:
            metrics[f"tdAUC_{int(vt)}h"] = np.nan
        metrics["mean_tdAUC"] = np.nan

    for vt in eval_times:
        if f"tdAUC_{int(vt)}h" not in metrics:
            metrics[f"tdAUC_{int(vt)}h"] = np.nan

    # tdAUC bootstrap CIs
    ci_per_time, ci_mean = _bootstrap_tdauc(t, e, oof_p, eval_times)
    for key, (lo, hi) in ci_per_time.items():
        metrics[f"{key}_lo"] = lo
        metrics[f"{key}_hi"] = hi
    metrics["mean_tdAUC_lo"], metrics["mean_tdAUC_hi"] = ci_mean

    # IBS / Brier
    valid_mask = ~np.any(np.isnan(oof_S), axis=1)
    t_v, e_v   = t[valid_mask], e[valid_mask]
    S_v        = oof_S[valid_mask]
    y_v        = Surv.from_arrays(event=e_v.astype(bool), time=t_v)
    bt         = eval_times[(eval_times > t_v[e_v == 1].min()) &
                             (eval_times < t_v[e_v == 1].max())]

    if len(bt) >= 1:
        bt_idx = np.array([np.where(eval_times == b)[0][0] for b in bt])
        S_bt   = np.clip(S_v[:, bt_idx], 1e-6, 1 - 1e-6)
        try:
            times_bs, bs = brier_score(y_v, y_v, S_bt, bt)
            for t_, b_ in zip(times_bs, bs):
                metrics[f"BS_{int(t_)}h"] = float(b_)
            if len(bt) > 1:
                metrics["IBS"] = float(integrated_brier_score(y_v, y_v, S_bt, bt))
            else:
                metrics["IBS"] = float(bs[0])
            log.info(f"  IBS = {metrics['IBS']:.4f}")
        except Exception as ex:
            log.warning(f"  Brier error: {ex}")
            for vt in eval_times:
                metrics[f"BS_{int(vt)}h"] = np.nan
            metrics["IBS"] = np.nan
    else:
        for vt in eval_times:
            metrics[f"BS_{int(vt)}h"] = np.nan
        metrics["IBS"] = np.nan

    for vt in eval_times:
        if f"BS_{int(vt)}h" not in metrics:
            metrics[f"BS_{int(vt)}h"] = np.nan

    # IBS bootstrap CIs
    ibs_ci, bs_cis = _bootstrap_ibs(t, e, oof_S, eval_times)
    metrics["IBS_lo"], metrics["IBS_hi"] = ibs_ci
    for vt in eval_times:
        key = f"BS_{int(vt)}h"
        lo, hi = bs_cis.get(key, (np.nan, np.nan))
        metrics[f"{key}_lo"] = lo
        metrics[f"{key}_hi"] = hi

    # Event-rate ratio (top vs bottom tertile)
    q33, q67    = np.percentile(oof_p, [33.33, 66.67])
    top_mask    = oof_p >= q67
    bot_mask    = oof_p <= q33
    if top_mask.sum() >= 2 and bot_mask.sum() >= 2:
        lr = logrank_test(t[top_mask], t[bot_mask],
                          event_observed_A=e[top_mask],
                          event_observed_B=e[bot_mask])
        n_t, n_b = top_mask.sum(), bot_mask.sum()
        top_rate = e[top_mask].sum() / n_t
        bot_rate = e[bot_mask].sum() / n_b
        ratio    = ((e[top_mask].sum() + 0.5) / n_t) / ((e[bot_mask].sum() + 0.5) / n_b)
        metrics["logrank_p"]        = float(lr.p_value)
        metrics["event_rate_top"]   = float(top_rate)
        metrics["event_rate_bot"]   = float(bot_rate)
        metrics["event_rate_ratio"] = float(ratio)
        log.info(f"  Event-rate ratio = {ratio:.1f}  (p={lr.p_value:.2e})")
    else:
        metrics["logrank_p"] = metrics["event_rate_top"] = np.nan
        metrics["event_rate_bot"] = metrics["event_rate_ratio"] = np.nan

    er_lo, er_hi = _bootstrap_event_ratio(t, e, oof_p)
    metrics["event_rate_ratio_lo"] = er_lo
    metrics["event_rate_ratio_hi"] = er_hi

    # Formatted string columns (matching existing CSV style)
    c_str   = f"{c:.3f} [{ci_lo:.3f}–{ci_hi:.3f}]"
    mt      = metrics.get("mean_tdAUC", np.nan)
    mt_lo   = metrics.get("mean_tdAUC_lo", np.nan)
    mt_hi   = metrics.get("mean_tdAUC_hi", np.nan)
    tdauc_s = f"{mt:.3f} [{mt_lo:.3f}–{mt_hi:.3f}]" if not np.isnan(mt) else "n/a"
    ibs_v   = metrics.get("IBS", np.nan)
    ibs_lo  = metrics.get("IBS_lo", np.nan)
    ibs_hi  = metrics.get("IBS_hi", np.nan)
    ibs_s   = f"{ibs_v:.3f} [{ibs_lo:.3f}–{ibs_hi:.3f}]" if not np.isnan(ibs_v) else "n/a"
    bs48    = metrics.get("BS_48h", np.nan)
    bs48lo  = metrics.get("BS_48h_lo", np.nan)
    bs48hi  = metrics.get("BS_48h_hi", np.nan)
    bs48_s  = f"{bs48:.3f} [{bs48lo:.3f}–{bs48hi:.3f}]" if not np.isnan(bs48) else "n/a"
    er      = metrics.get("event_rate_ratio", np.nan)
    er_lo   = metrics.get("event_rate_ratio_lo", np.nan)
    er_hi   = metrics.get("event_rate_ratio_hi", np.nan)
    er_s    = f"{er:.3f} [{er_lo:.3f}–{er_hi:.3f}]" if not np.isnan(er) else "n/a"

    metrics["C_str"]     = c_str
    metrics["tdAUC_str"] = tdauc_s
    metrics["IBS_str"]   = ibs_s
    metrics["BS48_str"]  = bs48_s
    metrics["ratio_str"] = er_s

    return metrics


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    log.info("Loading admission-time data...")
    df_static = pd.read_parquet(DATA_DIR / "CNUH_survival_static.parquet")

    t = df_static["os_time"].values.astype(float)
    e = df_static["os_event"].values.astype(int)

    sbp           = df_static["SBP"].values.astype(float)
    hr            = df_static["HR"].values.astype(float)
    rr            = df_static["RR"].values.astype(float)
    temp          = df_static["BT"].values.astype(float)
    spo2          = df_static["SaO2"].values.astype(float)
    spo2_measured = df_static["SaO2_measured"].values.astype(int)

    log.info(f"  N = {len(t)}, events = {e.sum()}")

    # ── Score distributions ───────────────────────────────────────────────────
    mews = mews_score(sbp, hr, rr, temp)
    news = news_score(sbp, hr, rr, temp, spo2, spo2_measured)

    log.info(f"\nMEWS: mean={mews.mean():.1f}, median={np.median(mews):.0f}, "
             f"range=[{mews.min():.0f}, {mews.max():.0f}]")
    log.info(f"NEWS: mean={news.mean():.1f}, median={np.median(news):.0f}, "
             f"range=[{news.min():.0f}, {news.max():.0f}]")

    # Scores among events vs censored
    log.info(f"\nMEWS events={mews[e==1].mean():.1f}  censored={mews[e==0].mean():.1f}")
    log.info(f"NEWS events={news[e==1].mean():.1f}  censored={news[e==0].mean():.1f}")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    results = []

    mews_metrics = compute_all_metrics(
        "MEWS (4-component)", "ClinicalScore",
        mews, t, e, EVAL_TIMES
    )
    results.append(mews_metrics)

    news_metrics = compute_all_metrics(
        "NEWS (6-component)", "ClinicalScore",
        news, t, e, EVAL_TIMES
    )
    results.append(news_metrics)

    # ── Append to existing CSV ────────────────────────────────────────────────
    csv_path = TBL_DIR / "cnuh_comprehensive_results.csv"
    existing = pd.read_csv(csv_path)

    new_names = [r["Model"] for r in results]
    existing  = existing[~existing["Model"].isin(new_names)]  # drop if already present

    new_df    = pd.DataFrame(results)
    # Ensure column order matches existing CSV
    for col in existing.columns:
        if col not in new_df.columns:
            new_df[col] = np.nan
    new_df = new_df[existing.columns]

    combined = pd.concat([existing, new_df], ignore_index=True)
    combined.to_csv(csv_path, index=False)
    log.info(f"\nSaved → {csv_path}  ({len(combined)} rows total)")

    # ── Print summary table ───────────────────────────────────────────────────
    log.info("\n── Clinical Score Results ──────────────────────────────────────")
    for r in results:
        log.info(f"  {r['Model']:<25}  C={r['C_str']}  "
                 f"tdAUC={r['tdAUC_str']}  IBS={r['IBS_str']}")


if __name__ == "__main__":
    main()
