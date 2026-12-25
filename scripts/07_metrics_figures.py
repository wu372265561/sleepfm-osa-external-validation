"""Compute metrics, bootstrap comparisons and manuscript figures from OOF preds."""
import json
import warnings
from pathlib import Path
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, recall_score, roc_auc_score, roc_curve, r2_score)
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OOF = OUT / "oof"
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
warnings.filterwarnings("ignore")

z = np.load(ROOT / "features" / "features.npz", allow_pickle=True)
pf = pd.read_csv(ROOT / "features" / "patient_features.csv")
y_reg = z["y_log_ahi"].astype(float)
y_ahi = z["y_ahi"].astype(float)
y_cls = z["y_severe30"].astype(int)
N = len(y_reg)
SEEDS = list(range(42, 52))

PRETTY = {
    "sleepfm_tokmean": "SleepFM all (tok mean)",
    "sleepfm_chunkmean": "SleepFM all (chunk mean)",
    "sleepfm_tokmeanstd": "SleepFM all (tok mean+SD)",
    "sleepfm_bas": "SleepFM BAS only",
    "sleepfm_resp": "SleepFM RESP only",
    "sleepfm_ekg": "SleepFM EKG only",
    "sleepfm_emg": "SleepFM EMG only",
    "summary_psg": "Routine PSG summary",
    "sleep_structure_only": "Sleep structure only",
    "odi_only": "ODI only (annotated)",
    "auto_odi_only": "ODI3 auto (raw SpO2)",
    "sleepfm_plus_summary": "SleepFM + PSG summary",
}


def ece_quantile(y, p, n_bins=10):
    bins = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    bins = np.unique(bins)
    if len(bins) < 3:
        return np.nan
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, len(bins) - 2)
    e = 0.0
    for b in range(len(bins) - 1):
        m = idx == b
        if m.sum() == 0:
            continue
        e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def cls_metrics(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    m = fpr <= 0.10
    spec90 = float(tpr[m].max()) if m.any() else np.nan  # sensitivity at specificity >= 0.90
    out = {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece10": ece_quantile(y, p, 10),
        "balanced_accuracy": float(balanced_accuracy_score(y, (p >= 0.5).astype(int))),
        "f1_at_0.5": float(f1_score(y, (p >= 0.5).astype(int))),
        "accuracy": float(accuracy_score(y, (p >= 0.5).astype(int))),
        "sensitivity": float(recall_score(y, (p >= 0.5).astype(int))),
        "specificity": float(recall_score(y, (p >= 0.5).astype(int), pos_label=0)),
        "sens_at_spec90": spec90,
    }
    try:
        lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        lr = LogisticRegression(C=1e6, max_iter=1000, solver="lbfgs").fit(lp.reshape(-1, 1), y)
        out["calibration_slope"] = float(lr.coef_[0, 0])
        out["calibration_intercept"] = float(lr.intercept_[0])
    except Exception:
        out["calibration_slope"] = np.nan; out["calibration_intercept"] = np.nan
    return out


def reg_metrics(y_log, pred_log):
    pred_ahi = np.exp(pred_log)
    out = {
        "spearman": float(spearmanr(pred_log, y_log).statistic),
        "pearson_log": float(pearsonr(pred_log, y_log).statistic),
        "r2_log": float(r2_score(y_log, pred_log)),
        "mae_ahi": float(np.mean(np.abs(pred_ahi - np.exp(y_log)))),
        "rmse_ahi": float(np.sqrt(np.mean((pred_ahi - np.exp(y_log)) ** 2))),
    }
    try:
        from scipy.stats import linregress
        out["calibration_slope_reg"] = float(linregress(pred_log, y_log).slope)
    except Exception:
        out["calibration_slope_reg"] = np.nan
    return out


models = sorted({p.name.split("__")[1][:-4] for p in OOF.glob("*.npz")})
print("models found:", models)

all_rows = []
oof_store = {}
for model in models:
    for task in ("reg", "cls"):
        fp = OOF / f"{task}__{model}.npz"
        if not fp.exists():
            continue
        d = np.load(fp)
        oof = d["oof"]
        oof_store[(task, model)] = oof
        for ri in range(oof.shape[0]):
            if task == "reg":
                mets = reg_metrics(y_reg, oof[ri])
            else:
                mets = cls_metrics(y_cls, oof[ri])
            row = {"model": model, "task": task, "repeat": ri}
            row.update(mets)
            all_rows.append(row)

per_repeat = pd.DataFrame(all_rows)
per_repeat.to_csv(OUT / "per_repeat_metrics.csv", index=False)
summary_rows = []
for (task, model), g in per_repeat.groupby(["task", "model"]):
    row = {"task": task, "model": model, "pretty": PRETTY.get(model, model)}
    for c in g.columns:
        if c in ("model", "task", "repeat"):
            continue
        row[c + "_mean"] = g[c].mean()
        row[c + "_sd"] = g[c].std()
    row["n_features"] = int(json.loads((OUT / "hyperparameters.json").read_text())[model][task]["n_features"])
    summary_rows.append(row)
summary = pd.DataFrame(summary_rows)
summary.to_csv(OUT / "metrics_summary.csv", index=False)
reg_summary = summary[summary.task == "reg"].sort_values("spearman_mean", ascending=False)
cls_summary = summary[summary.task == "cls"].sort_values("auroc_mean", ascending=False)
print("\n=== Regression (predict log AHI) ===")
print(reg_summary[["pretty", "n_features", "spearman_mean", "spearman_sd", "pearson_log_mean", "r2_log_mean", "mae_ahi_mean", "mae_ahi_sd"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print("\n=== Classification (severe OSA AHI>=30) ===")
print(cls_summary[["pretty", "n_features", "auroc_mean", "auroc_sd", "auprc_mean", "balanced_accuracy_mean", "sens_at_spec90_mean", "brier_mean", "ece10_mean"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# ------------------------------------------------------------------ bootstrap CIs / paired comparisons
rng = np.random.default_rng(20261225)
B = 2000
boot_rows = []
for task, primary, competitor in [("reg", "sleepfm_tokmean", "summary_psg"),
                                  ("reg", "sleepfm_tokmean", "odi_only"),
                                  ("reg", "sleepfm_tokmean", "auto_odi_only"),
                                  ("cls", "sleepfm_tokmean", "summary_psg"),
                                  ("cls", "sleepfm_tokmean", "odi_only"),
                                  ("cls", "sleepfm_tokmean", "auto_odi_only")]:
    if (task, primary) not in oof_store or (task, competitor) not in oof_store:
        continue
    p1 = oof_store[(task, primary)].mean(0); p2 = oof_store[(task, competitor)].mean(0)
    if task == "reg":
        names = ["spearman", "mae_ahi"]
        def calc(pp, yy, name):
            if name == "spearman":
                return spearmanr(pp, yy).statistic
            return np.mean(np.abs(np.exp(pp) - np.exp(yy)))
    else:
        names = ["auroc", "auprc"]
        def calc(pp, yy, name):
            if name == "auroc":
                return roc_auc_score(yy, pp)
            return average_precision_score(yy, pp)
    for name in names:
        yy_all = y_reg if task == "reg" else y_cls
        point1, point2 = calc(p1, yy_all, name), calc(p2, yy_all, name)
        vals1, vals2, diffs = [], [], []
        for b in range(B):
            idx = rng.integers(0, N, N)
            if task == "cls" and len(np.unique(y_cls[idx])) < 2:
                continue
            try:
                v1, v2 = calc(p1[idx], yy_all[idx], name), calc(p2[idx], yy_all[idx], name)
            except Exception:
                continue
            vals1.append(v1); vals2.append(v2); diffs.append(v1 - v2)
        boot_rows.append({
            "task": task, "metric": name, "primary": primary, "competitor": competitor,
            "primary_point": float(point1), "competitor_point": float(point2),
            "primary_ci_low": float(np.percentile(vals1, 2.5)), "primary_ci_high": float(np.percentile(vals1, 97.5)),
            "competitor_ci_low": float(np.percentile(vals2, 2.5)), "competitor_ci_high": float(np.percentile(vals2, 97.5)),
            "diff_mean": float(np.mean(diffs)), "diff_ci_low": float(np.percentile(diffs, 2.5)),
            "diff_ci_high": float(np.percentile(diffs, 97.5)),
            "p_two_sided": float(2 * min((np.array(diffs) <= 0).mean(), (np.array(diffs) >= 0).mean())),
            "n_boot_valid": len(diffs),
        })
boot = pd.DataFrame(boot_rows)
boot.to_csv(OUT / "bootstrap_comparisons.csv", index=False)
print("\n=== Bootstrap (mean OOF across 10 repeats; 2000 patient resamples) ===")
print(boot.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

# ------------------------------------------------------------------ figures
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
colors = {"sleepfm_tokmean": "#1f77b4", "summary_psg": "#d62728", "odi_only": "#9467bd",
          "auto_odi_only": "#8c564b", "sleepfm_resp": "#2ca02c", "sleepfm_plus_summary": "#ff7f0e"}

# Fig 1: ROC severe OSA
plt.figure(figsize=(5.6, 5.2))
for m in ["sleepfm_tokmean", "sleepfm_plus_summary", "sleepfm_resp", "summary_psg", "odi_only", "auto_odi_only"]:
    if ("cls", m) not in oof_store:
        continue
    p = oof_store[("cls", m)].mean(0)
    fpr, tpr, _ = roc_curve(y_cls, p)
    plt.plot(fpr, tpr, lw=2, color=colors.get(m), label=f"{PRETTY[m]} (AUROC {roc_auc_score(y_cls, p):.3f})")
plt.plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.title("Severe OSA (AHI ≥ 30), repeated-CV OOF")
plt.legend(loc="lower right", fontsize=8, frameon=False)
plt.tight_layout(); plt.savefig(FIG / "fig1_roc_severe_osa.png", dpi=200); plt.close()

# Fig 2: observed vs predicted AHI
fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.6), sharex=True, sharey=True)
for ax, m in zip(axes, ["sleepfm_tokmean", "summary_psg"]):
    if ("reg", m) not in oof_store:
        continue
    pred = oof_store[("reg", m)].mean(0)
    pred_ahi = np.exp(pred)
    sp = spearmanr(pred, y_reg).statistic
    mae = np.mean(np.abs(pred_ahi - y_ahi))
    ax.scatter(y_ahi, pred_ahi, s=16, alpha=.65, color=colors.get(m, "#333"))
    lo, hi = 3, 140
    ax.plot([lo, hi], [lo, hi], ls="--", color="grey", lw=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Observed AHI (events/h)"); ax.set_ylabel("Predicted AHI (events/h)")
    ax.set_title(f"{PRETTY[m]}\nSpearman ρ={sp:.3f}, MAE={mae:.1f}")
plt.tight_layout(); plt.savefig(FIG / "fig2_ahi_observed_vs_predicted.png", dpi=200); plt.close()

# Fig 3: calibration severe OSA
plt.figure(figsize=(5.2, 5.0))
for m in ["sleepfm_tokmean", "summary_psg", "odi_only", "auto_odi_only"]:
    if ("cls", m) not in oof_store:
        continue
    p = oof_store[("cls", m)].mean(0)
    frac_pos, mean_pred = calibration_curve(y_cls, p, n_bins=5, strategy="quantile")
    plt.plot(mean_pred, frac_pos, marker="o", lw=1.8, color=colors.get(m), label=PRETTY[m])
plt.plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
plt.xlabel("Predicted probability of severe OSA"); plt.ylabel("Observed fraction severe OSA")
plt.title("Calibration (quantile bins, repeated-CV OOF)")
plt.legend(fontsize=8, frameon=False)
plt.tight_layout(); plt.savefig(FIG / "fig3_calibration_severe_osa.png", dpi=200); plt.close()

# Fig 4: model comparison dot plots
fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.5))
for ax, task, metric, title, xlabel in [
    (axes[0], "reg", "spearman", "AHI rank correlation", "Spearman ρ (mean ± s.d. over 10 repeats)"),
    (axes[1], "cls", "auroc", "Severe OSA discrimination", "AUROC (mean ± s.d. over 10 repeats)"),
]:
    sub = per_repeat[per_repeat.task == task].groupby("model")[metric].agg(["mean", "std"]).sort_values("mean")
    for yi, (m, r) in enumerate(sub.iterrows()):
        ax.errorbar(r["mean"], yi, xerr=r["std"], fmt="o", color=colors.get(m, "#555"))
    ax.set_yticks(range(len(sub))); ax.set_yticklabels([PRETTY.get(m, m) for m in sub.index], fontsize=8)
    ax.set_xlabel(xlabel); ax.set_title(title)
plt.tight_layout(); plt.savefig(FIG / "fig4_model_comparison.png", dpi=200); plt.close()

# Save numeric summary for report
reg_out = reg_summary[["pretty", "n_features", "spearman_mean", "spearman_sd", "pearson_log_mean", "r2_log_mean", "mae_ahi_mean", "mae_ahi_sd"]].copy()
cls_out = cls_summary[["pretty", "n_features", "auroc_mean", "auroc_sd", "auprc_mean", "auprc_sd", "balanced_accuracy_mean", "sens_at_spec90_mean", "brier_mean", "ece10_mean", "calibration_slope_mean"]].copy()
reg_out.to_csv(OUT / "table_regression.csv", index=False)
cls_out.to_csv(OUT / "table_classification.csv", index=False)
print("\nSaved figures to", FIG)
