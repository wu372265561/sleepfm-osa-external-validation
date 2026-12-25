#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Locked external validation of frozen SleepFM embeddings on full iSLEEPS 100.

- Final downstream heads (StandardScaler + Ridge for log AHI; StandardScaler +
  L2 LogisticRegression for AHI>=30) are fit once on the full PSG-Audio primary
  cohort n=286, using the median alpha/C selected inside its repeated CV.
- Labels are official `AHI_1_B` from subject_description.xlsx (Figshare v2
  full100 release, audited in 14_isleeps_full100_labels_spo2.py). SN01 has an
  all-zero SpO2 channel -> excluded from the common evaluable set
  (valid_fraction>=0.5), leaving n=99.
- Comparators: automatic ODI3 only (log1p ODI3 -> the same locked head types),
  and secondary SleepFM chunk-mean / RESP-only representations.
- No external labels are used for fitting or tuning. Bootstrap CIs resample the
  39 external subjects only.
"""
import json
import sys
import warnings
from pathlib import Path
import os

import h5py
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, linregress
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             r2_score, roc_curve)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)
ROOT = Path(__file__).resolve().parents[1]
IPO = ROOT / "external" / "isleeps_2026"
EMB = IPO / "embeddings"
OUT = IPO / "results_official100"; OUT.mkdir(parents=True, exist_ok=True)
MODS = ["BAS", "RESP", "EKG", "EMG"]
ALPHA = {"sleepfm_tokmean": 100.0, "sleepfm_chunkmean": 1000.0, "sleepfm_resp": 100.0, "auto_odi_only": 1.0}
CS = {"sleepfm_tokmean": 0.001, "sleepfm_chunkmean": 0.001, "sleepfm_resp": 0.01, "auto_odi_only": 0.001}
NBOOT = 2000
SEED = 20261225


def external_sleepfm():
    rows = {}
    for p in sorted(EMB.glob("SN*.h5")):
        pid = p.stem
        with h5py.File(p, "r") as f:
            tm = [f["tokens"][m][:].astype(np.float32).mean(0) for m in MODS]
            cm = [f["chunks"][m][:].astype(np.float32).mean(0) for m in MODS]
        rows[pid] = {"tok": np.concatenate(tm), "chunk": np.concatenate(cm), "resp": tm[1]}
    return rows


def ece_quantile(y, p, n_bins=10):
    bins = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    if len(bins) < 3: return np.nan
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, len(bins) - 2); e = 0.0
    for b in range(len(bins) - 1):
        m = idx == b
        if m.sum(): e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def reg_metrics(y_ahi, pred_log):
    pred_ahi = np.exp(pred_log); y_ahi = np.asarray(y_ahi, float); pos = y_ahi > 0
    out = {"spearman": float(spearmanr(pred_log, y_ahi).statistic),
           "mae_ahi": float(np.mean(np.abs(pred_ahi - y_ahi))),
           "rmse_ahi": float(np.sqrt(np.mean((pred_ahi - y_ahi) ** 2))),
           "pearson_log": float(pearsonr(pred_log[pos], np.log(y_ahi[pos])).statistic) if pos.sum() > 2 else np.nan,
           "r2_log": float(r2_score(np.log(y_ahi[pos]), pred_log[pos])) if pos.sum() > 2 else np.nan}
    try: out["calibration_slope_reg"] = float(linregress(pred_log[pos], np.log(y_ahi[pos])).slope)
    except Exception: out["calibration_slope_reg"] = np.nan
    return out


def cls_metrics(y, p):
    fpr, tpr, _ = roc_curve(y, p); m = fpr <= 0.10
    out = {"auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p)),
           "brier": float(brier_score_loss(y, p)), "ece10": ece_quantile(y, p, 10),
           "sens_at_spec90": float(tpr[m].max()) if m.any() else np.nan}
    try:
        lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        out["calibration_slope"] = float(LogisticRegression(C=1e6, max_iter=1000, solver="lbfgs").fit(lp.reshape(-1, 1), y).coef_[0, 0])
    except Exception: out["calibration_slope"] = np.nan
    return out


def get_primary():
    z = np.load(ROOT / "features" / "features.npz", allow_pickle=True)
    pf = pd.read_csv(ROOT / "features" / "patient_features.csv")
    assert (z["patient_id"] == pf.patient_id.astype(str).values).all()
    X = {"sleepfm_tokmean": z["X_tokmean"].astype(np.float64),
         "sleepfm_chunkmean": z["X_chunkmean"].astype(np.float64),
         "sleepfm_resp": z["mod_tokmean_RESP"].astype(np.float64),
         "auto_odi_only": np.log1p(pf[["odi3_auto_tst"]].to_numpy(np.float64))}
    return X, z["y_ahi"].astype(float), z["y_log_ahi"].astype(float), z["y_severe30"].astype(int)


def main():
    ext = external_sleepfm()
    data = pd.read_csv(IPO / "data" / "isleeps_full100_official_labels_features.csv").sort_values("patient_id").reset_index(drop=True)
    data["include_external"] = (data.valid_fraction >= 0.5).astype(int)
    ev = data[data.include_external == 1].copy().reset_index(drop=True)
    print("external rows", len(data), "evaluable", len(ev), "excluded", data.loc[data.include_external == 0, "patient_id"].tolist())
    # external features in exact primary MOD order
    for k, key in [("sleepfm_tokmean", "tok"), ("sleepfm_chunkmean", "chunk"), ("sleepfm_resp", "resp")]:
        rows = [ext[p][key] for p in ev.patient_id]
        assert all(r is not None for r in rows), "missing embeddings"
        used = [p for p in ev.patient_id if p in ext]
        print(k, "embedding subjects available", len(used))
    # warn if any eval subject missing embedding
    missing = [p for p in ev.patient_id if p not in ext]
    if missing: raise RuntimeError("missing embeddings " + str(missing))

    Xtr, y_ahi, y_log, y_cls = get_primary()
    y_ext_ahi = ev.ahi.to_numpy(float); y_ext_cls = (y_ext_ahi >= 30).astype(int)
    print("external AHI median/range", np.median(y_ext_ahi), y_ext_ahi.min(), y_ext_ahi.max(),
          "severe30", int(y_ext_cls.sum()), "/", len(ev))
    pred = pd.DataFrame({"patient_id": ev.patient_id, "ahi": y_ext_ahi, "severe30": y_ext_cls})

    metric_rows = []
    all_pred = {}
    for model in ["sleepfm_tokmean", "auto_odi_only", "sleepfm_chunkmean", "sleepfm_resp"]:
        if model == "auto_odi_only":
            Xe = np.log1p(ev[["odi3_auto_tst"]].to_numpy(float))
        else:
            key = {"sleepfm_tokmean": "tok", "sleepfm_chunkmean": "chunk", "sleepfm_resp": "resp"}[model]
            Xe = np.stack([ext[p][key] for p in ev.patient_id]).astype(np.float64)
        sc = StandardScaler().fit(Xtr[model]); Xs = sc.transform(Xtr[model]); Xes = sc.transform(Xe)
        ridge = Ridge(alpha=ALPHA[model]).fit(Xs, y_log)
        lr = LogisticRegression(C=CS[model], solver="lbfgs", max_iter=5000).fit(Xs, y_cls)
        plog = ridge.predict(Xes); pcls = lr.predict_proba(Xes)[:, 1]
        all_pred[model] = {"pred_log": plog, "pred_ahi": np.exp(plog), "p_severe": pcls}
        pred[f"{model}_pred_logahi"] = plog; pred[f"{model}_pred_ahi"] = np.exp(plog); pred[f"{model}_p_severe30"] = pcls
        rm = reg_metrics(y_ext_ahi, plog); cm = cls_metrics(y_ext_cls, pcls)
        print("\n", model, "reg", {k: round(v, 3) for k, v in rm.items()})
        print(model, "cls", {k: round(v, 3) for k, v in cm.items()})
        for task, mm in [("reg", rm), ("cls", cm)]:
            for name, val in mm.items(): metric_rows.append({"task": task, "model": model, "metric": name, "point": val})
    pd.DataFrame(metric_rows).to_csv(OUT / "external_isleeps_metrics.csv", index=False)
    pred.to_csv(OUT / "external_isleeps_predictions.csv", index=False)

    # Nonparametric bootstrap: point-wise 95% CI and paired differences primary SleepFM vs auto ODI
    bootstrap_models = ["sleepfm_tokmean", "auto_odi_only", "sleepfm_chunkmean", "sleepfm_resp"]
    rng = np.random.default_rng(SEED); n = len(ev); boot = []
    for b in range(NBOOT):
        ix = rng.integers(0, n, n)
        row = {"boot": b}
        for model in bootstrap_models:
            pl = all_pred[model]["pred_log"][ix]; pc = all_pred[model]["p_severe"][ix]
            try:
                row[f"{model}_spearman"] = spearmanr(pl, y_ext_ahi[ix]).statistic
                row[f"{model}_mae"] = np.mean(np.abs(np.exp(pl) - y_ext_ahi[ix]))
                row[f"{model}_auroc"] = roc_auc_score(y_ext_cls[ix], pc)
                row[f"{model}_auprc"] = average_precision_score(y_ext_cls[ix], pc)
            except Exception:
                row[f"{model}_spearman"] = np.nan; row[f"{model}_mae"] = np.nan
                row[f"{model}_auroc"] = np.nan; row[f"{model}_auprc"] = np.nan
        boot.append(row)
    bdf = pd.DataFrame(boot); bdf.to_csv(OUT / "external_isleeps_bootstrap_draws.csv", index=False)
    ci = []
    for model in bootstrap_models:
        for met in ["spearman", "mae", "auroc", "auprc"]:
            v = bdf[f"{model}_{met}"].dropna()
            ci.append({"model": model, "metric": met, "mean": float(v.mean()),
                       "ci_low": float(v.quantile(.025)), "ci_high": float(v.quantile(.975))})
    for met in ["spearman", "mae", "auroc", "auprc"]:
        d = (bdf[f"sleepfm_tokmean_{met}"] - bdf[f"auto_odi_only_{met}"]).dropna()
        ci.append({"model": "difference_sleepfm_minus_autoodi", "metric": met, "mean": float(d.mean()),
                   "ci_low": float(d.quantile(.025)), "ci_high": float(d.quantile(.975)),
                   "p_two_sided_approx": float(2 * min((d <= 0).mean(), (d >= 0).mean()))})
    pd.DataFrame(ci).to_csv(OUT / "external_isleeps_bootstrap_ci.csv", index=False)
    print("\nBOOTSTRAP CI"); print(pd.DataFrame(ci).round(3).to_string(index=False))
    summary = {"n_public": int(len(data)), "n_evaluable": int(len(ev)),
               "excluded": data.loc[data.include_external == 0, "patient_id"].tolist(),
               "n_severe30": int(y_ext_cls.sum()), "n_non_severe": int((y_ext_cls == 0).sum()),
               "ahi_median": float(np.median(y_ext_ahi)), "ahi_range": [float(y_ext_ahi.min()), float(y_ext_ahi.max())],
               "n_boot": NBOOT, "seed": SEED,
               "hyperparams_locked_from_primary_cv": {"alpha": ALPHA, "C": CS},
               "models_primary": ["sleepfm_tokmean", "auto_odi_only"], "models_secondary": ["sleepfm_chunkmean", "sleepfm_resp"]}
    (OUT / "external_isleeps_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
