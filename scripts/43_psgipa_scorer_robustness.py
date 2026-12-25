#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PSG-IPA supplementary scorer-robustness analysis (5 patients x 12 scorers).

Not an independent external validation cohort: 5 patients only.  Frozen
PSG-Audio-locked primary SleepFM token-mean and auto-ODI3 heads are applied to
the 5 raw PSGs; associations are then described against each scorer's AHI and
against the within-subject median AHI. No test or CI is used for primary claims.
"""
import importlib.util, json, sys
from pathlib import Path
import os
import numpy as np, pandas as pd, h5py
from scipy.stats import spearmanr, pearsonr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]; IPO = ROOT / "external" / "psgipa_2026"; EMB = IPO / "embeddings"
spec = importlib.util.spec_from_file_location("isleeps15", ROOT / "scripts" / "15_isleeps_full100_external_validation.py")
m15 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m15)
MODS = ["BAS", "RESP", "EKG", "EMG"]; ALPHA = {"sleepfm_tokmean": 100, "sleepfm_chunkmean": 1000, "sleepfm_resp": 100, "auto_odi_only": 1.0}
CS = {"sleepfm_tokmean": 0.001, "sleepfm_chunkmean": 0.001, "sleepfm_resp": 0.01, "auto_odi_only": 0.001}


def get_ext():
    rows = {}
    for p in sorted(EMB.glob("*.h5")):
        with h5py.File(p, "r") as f:
            tm = [f["tokens"][m][:].astype(np.float32).mean(0) for m in MODS]
            cm = [f["chunks"][m][:].astype(np.float32).mean(0) for m in MODS]
        rows[p.stem] = {"tok": np.concatenate(tm), "chunk": np.concatenate(cm), "resp": tm[1]}
    return rows


def main():
    ext = get_ext(); summary = pd.read_csv(IPO / "data" / "psgipa_summary.csv").sort_values("patient_id").reset_index(drop=True)
    pids = summary.patient_id.tolist(); assert sorted(ext) == pids
    long = pd.read_csv(IPO / "data" / "scorer_ahi_long.csv")
    Xtr, y_ahi, y_log, y_cls = m15.get_primary()
    pred = pd.DataFrame({"patient_id": pids, "ahi_median": summary.ahi_median, "ahi_min": summary.ahi_min, "ahi_max": summary.ahi_max, "ahi_range": summary.ahi_range, "ahi_cv": summary.ahi_cv, "odi3_auto_tst": summary.odi3_auto_tst, "n_scorers_severe": summary.scorers_severe30})
    model_preds = {}
    for model in ["sleepfm_tokmean", "auto_odi_only", "sleepfm_chunkmean", "sleepfm_resp"]:
        if model == "auto_odi_only": Xe = np.log1p(summary[["odi3_auto_tst"]].to_numpy(float))
        else:
            key = {"sleepfm_tokmean": "tok", "sleepfm_chunkmean": "chunk", "sleepfm_resp": "resp"}[model]
            Xe = np.stack([ext[p][key] for p in pids]).astype(np.float64)
        sc = StandardScaler().fit(Xtr[model]); Xs = sc.transform(Xtr[model]); Xes = sc.transform(Xe)
        ridge = Ridge(alpha=ALPHA[model]).fit(Xs, y_log); lr = LogisticRegression(C=CS[model], solver="lbfgs", max_iter=5000).fit(Xs, y_cls)
        plog = ridge.predict(Xes); pcls = lr.predict_proba(Xes)[:, 1]
        model_preds[model] = {p: {"pred_log": float(l), "pred_ahi": float(np.exp(l)), "p_severe": float(p)} for p, l, p in zip(pids, plog, pcls)}
        pred[f"{model}_pred_logahi"] = plog; pred[f"{model}_pred_ahi"] = np.exp(plog); pred[f"{model}_p_severe30"] = pcls
    pred.to_csv(IPO / "psgipa_predictions.csv", index=False)
    rows = []
    for model in ["sleepfm_tokmean", "auto_odi_only", "sleepfm_chunkmean", "sleepfm_resp"]:
        for sc in range(1, 13):
            d = long[long.scorer == sc].set_index("patient_id").loc[pids]
            pr = pred.set_index("patient_id").loc[pids]
            rho = float(spearmanr(pr[f"{model}_pred_logahi"], d.ahi).statistic)
            # one positive patient only (SN3); AUROC is still descriptive rank measure
            auc = float(roc_auc_score((d.ahi >= 30).astype(int), pr[f"{model}_p_severe30"]))
            rows.append({"model": model, "scorer": sc, "spearman_5pt": rho, "auroc_5pt": auc, "n_severe": int((d.ahi >= 30).sum())})
    rb = pd.DataFrame(rows); rb.to_csv(IPO / "scorer_robustness_by_scorer.csv", index=False)
    agg = rb.groupby("model").agg(rho_median=("spearman_5pt", "median"), rho_min=("spearman_5pt", "min"), rho_max=("spearman_5pt", "max"), auroc_median=("auroc_5pt", "median"), auroc_min=("auroc_5pt", "min"), auroc_max=("auroc_5pt", "max")).reset_index()
    agg.to_csv(IPO / "scorer_robustness_summary.csv", index=False)
    print("PSG-IPA n=5; scorer AHI per subject:")
    print(summary[["patient_id", "ahi_median", "ahi_min", "ahi_max", "ahi_range", "ahi_cv", "scorers_severe30", "odi3_auto_tst"]].round(2).to_string(index=False))
    print("\npredictions:"); print(pred[["patient_id", "ahi_median", "odi3_auto_tst", "sleepfm_tokmean_pred_ahi", "sleepfm_tokmean_p_severe30", "auto_odi_only_pred_ahi", "auto_odi_only_p_severe30"]].round(2).to_string(index=False))
    print("\nRobustness across 12 scorers:"); print(agg.round(3).to_string(index=False))
    # correlations against median AHI for context
    for model in ["sleepfm_tokmean", "auto_odi_only"]:
        print(model, "vs median AHI Spearman", round(float(spearmanr(pred[model + "_pred_logahi"], pred.ahi_median).statistic), 3), "Pearson pred AHI", round(float(pearsonr(pred[model + "_pred_ahi"], pred.ahi_median).statistic), 3))


if __name__ == "__main__":
    main()
