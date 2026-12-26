#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Re-evaluate the SAME locked iSLEEPS predictions against the source-data-adjudicated reference AHI.

Primary label: flow_ahi_primary computed by script18 directly from each subject's
released Flow Events + Sleep profile (six apnea/hypopnea types during N1-N3/REM,
divided by same-workbook TST).  The released summary column AHI_1_B is retained
as a legacy sensitivity label only because it is arithmetically incompatible
with the raw annotations in 21/100 subjects.  No model is refitted and no
prediction probability/continuous prediction is modified.
"""
import json
import sys
from pathlib import Path

sys.path.append(r"C:\ProgramData\anaconda3\Lib\site-packages")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, linregress
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             roc_curve, r2_score)
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
IPO = ROOT / "external" / "isleeps_2026"
OLD = IPO / "results_official100"
OUT = IPO / "results_reconciled"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261225
NBOOT = 2000
MODELS = ["sleepfm_tokmean", "auto_odi_only", "sleepfm_chunkmean", "sleepfm_resp"]


def ece_quantile(y, p, n_bins=10):
    bins = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    if len(bins) < 3:
        return np.nan
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, len(bins) - 2)
    e = 0.0
    for b in range(len(bins) - 1):
        m = idx == b
        if m.sum():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def reg_metrics(y_ahi, pred_log):
    pred_log = np.asarray(pred_log, float); pred_ahi = np.exp(pred_log); y_ahi = np.asarray(y_ahi, float); pos = y_ahi > 0
    out = {"spearman": float(spearmanr(pred_log, y_ahi).statistic),
           "mae_ahi": float(np.mean(np.abs(pred_ahi - y_ahi))),
           "rmse_ahi": float(np.sqrt(np.mean((pred_ahi - y_ahi) ** 2))),
           "pearson_log": float(pearsonr(pred_log[pos], np.log(y_ahi[pos])).statistic) if pos.sum() > 2 else np.nan,
           "r2_log": float(r2_score(np.log(y_ahi[pos]), pred_log[pos])) if pos.sum() > 2 else np.nan}
    try:
        out["calibration_slope_reg"] = float(linregress(pred_log[pos], np.log(y_ahi[pos])).slope)
    except Exception:
        out["calibration_slope_reg"] = np.nan
    return out


def cls_metrics(y, p):
    fpr, tpr, _ = roc_curve(y, p); m = fpr <= 0.10
    out = {"auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p)),
           "brier": float(brier_score_loss(y, p)), "ece10": ece_quantile(y, p, 10),
           "sens_at_spec90": float(tpr[m].max()) if m.any() else np.nan}
    try:
        lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        out["calibration_slope"] = float(LogisticRegression(C=1e6, max_iter=1000, solver="lbfgs").fit(lp.reshape(-1, 1), y).coef_[0, 0])
    except Exception:
        out["calibration_slope"] = np.nan
    return out


def main():
    pred = pd.read_csv(OLD / "external_isleeps_predictions.csv")
    audit = pd.read_csv(OUT / "isleeps_release_level_ahi_audit_all100.csv")
    # Replace only label fields; keep every locked prediction exactly as saved.
    x = pred.drop(columns=["ahi", "severe30"]).merge(
        audit[["patient_id", "flow_ahi_primary", "official_ahi_1_b", "flow_ahi_all_stages"]], on="patient_id", how="left", validate="one_to_one")
    assert len(x) == 99 and x.flow_ahi_primary.notna().all()
    x = x.rename(columns={"flow_ahi_primary": "ahi", "official_ahi_1_b": "legacy_official_ahi_1_b", "flow_ahi_all_stages": "alt_raw_all_stage_ahi"})
    x["severe30"] = (x["ahi"] >= 30).astype(int)
    x["legacy_official_severe30"] = (x["legacy_official_ahi_1_b"] >= 30).astype(int)
    # put label columns first, preserve prediction columns unchanged
    pcols = [c for c in pred.columns if c not in ("ahi", "severe30")]
    x = x[["patient_id", "ahi", "severe30", "legacy_official_ahi_1_b", "legacy_official_severe30", "alt_raw_all_stage_ahi"] + pcols[1:]]
    x.to_csv(OUT / "external_isleeps_reconciled_predictions.csv", index=False)

    y = x["ahi"].to_numpy(float); yc = x["severe30"].to_numpy(int)
    metrics_rows = []
    for model in MODELS:
        plog = x[f"{model}_pred_logahi"].to_numpy(float); p = x[f"{model}_p_severe30"].to_numpy(float)
        for metric, val in reg_metrics(y, plog).items():
            metrics_rows.append({"task": "reg", "model": model, "metric": metric, "point": float(val)})
        for metric, val in cls_metrics(yc, p).items():
            metrics_rows.append({"task": "cls", "model": model, "metric": metric, "point": float(val)})
    mdf = pd.DataFrame(metrics_rows); mdf.to_csv(OUT / "external_isleeps_reconciled_metrics.csv", index=False)

    # Patient-level nonparametric bootstrap, identical seed and resample count as audit pipeline.
    rng = np.random.default_rng(SEED); n = len(x); boots = []
    for b in range(NBOOT):
        ii = rng.integers(0, n, n); yb = y[ii]; ycb = yc[ii]
        if ycb.sum() == 0 or ycb.sum() == n:
            continue
        row = {"boot": b}
        for model in MODELS:
            pl = x[f"{model}_pred_logahi"].to_numpy(float)[ii]; pp = x[f"{model}_p_severe30"].to_numpy(float)[ii]
            rr = reg_metrics(yb, pl); cc = cls_metrics(ycb, pp)
            row[f"{model}_spearman"] = rr["spearman"]; row[f"{model}_mae"] = rr["mae_ahi"]
            row[f"{model}_auroc"] = cc["auroc"]; row[f"{model}_auprc"] = cc["auprc"]
        boots.append(row)
    bdf = pd.DataFrame(boots); bdf.to_csv(OUT / "external_isleeps_reconciled_bootstrap_draws.csv", index=False)

    ci_rows = []
    for model in MODELS:
        for met in ["spearman", "mae", "auroc", "auprc"]:
            v = bdf[f"{model}_{met}"].to_numpy(float)
            ci_rows.append({"model": model, "metric": met, "mean": float(v.mean()),
                            "ci_low": float(np.quantile(v, .025)), "ci_high": float(np.quantile(v, .975))})
    ci = pd.DataFrame(ci_rows); ci.to_csv(OUT / "external_isleeps_reconciled_bootstrap_ci.csv", index=False)

    # Paired difference SleepFM token mean - auto-ODI3 on the same bootstrap resamples.
    diff_rows = []
    for met in ["spearman", "mae", "auroc", "auprc"]:
        d = bdf[f"sleepfm_tokmean_{met}"] - bdf[f"auto_odi_only_{met}"]
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        diff_rows.append({"difference": "sleepfm_tokmean_minus_auto_odi_only", "metric": met, "mean": float(d.mean()),
                          "ci_low": float(d.quantile(.025)), "ci_high": float(d.quantile(.975)), "p_two_sided_approx": float(p)})
    ddf = pd.DataFrame(diff_rows); ddf.to_csv(OUT / "external_isleeps_reconciled_paired_bootstrap_ci.csv", index=False)

    # Point metrics for legacy official label (for explicit sensitivity table) using same code.
    sens_rows = []
    for labname, labcol in [("primary_raw_annotations", "ahi"), ("legacy_official_AHI_1_B", "legacy_official_ahi_1_b"), ("alt_raw_all_stages", "alt_raw_all_stage_ahi")]:
        yy = x[labcol].to_numpy(float); ym = (yy >= 30).astype(int)
        for model in (["sleepfm_tokmean", "auto_odi_only"] if labname != "primary_raw_annotations" else MODELS):
            pl = x[f"{model}_pred_logahi"].to_numpy(float); pp = x[f"{model}_p_severe30"].to_numpy(float)
            rr = reg_metrics(yy, pl); cc = cls_metrics(ym, pp)
            sens_rows.append({"label": labname, "model": model, "n": len(x), "severe_count": int(ym.sum()), "ahi_median": float(np.median(yy)), **rr, **cc})
    sdf = pd.DataFrame(sens_rows); sdf.to_csv(OUT / "external_isleeps_reference_label_comparison.csv", index=False)

    summary = {"primary_label": "flow_ahi_primary (raw annotations; see script18)", "n": len(x), "n_severe": int(yc.sum()),
               "ahi_median": float(np.median(y)), "n_ahi_zero": int((y == 0).sum()), "n_boot_requested": NBOOT,
               "n_boot_valid": int(len(bdf)), "seed": SEED,
               "point_metrics_primary_models": mdf[mdf.model.isin(["sleepfm_tokmean", "auto_odi_only"])].to_dict("records"),
               "paired_differences": ddf.to_dict("records")}
    (OUT / "external_isleeps_reconciled_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("PRIMARY RAW-ANNOTATION METRICS")
    print(mdf[mdf.model.isin(["sleepfm_tokmean", "auto_odi_only"])].round(4).to_string(index=False))
    print("\nBOOTSTRAP CIs (core eight rows)\n", ci.round(4).to_string(index=False))
    print("\nPAIRED DIFFERENCES\n", ddf.round(4).to_string(index=False))
    print("\nLABEL COMPARISON\n", sdf[["label", "model", "severe_count", "ahi_median", "spearman", "mae_ahi", "auroc", "auprc", "brier", "ece10"]].round(3).to_string(index=False))
    print("\nvalid bootstrap", len(bdf))


if __name__ == "__main__":
    main()
