#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Patient-level bootstrap uncertainty for external severe-OSA calibration metrics.

Motivated by strict re-review: Brier, ECE10 and logistic calibration slope were
reported as point estimates only, and slopes in small cohorts can be extreme.
This script uses the SAME locked predictions as the primary analysis and the
SAME 2,000 patient-level resamples / seed as the audit pipeline. It does not
refit any prediction model or alter labels. For iSLEEPS it reads the reconciled
primary labels (= raw expert Flow Events/TST; script18/19). UCDDB and DREAMS
use their already locked external predictions.

Metrics for each bootstrap resample:
  Brier score (binary severe-OSA probability)
  ECE10 (equal-frequency/quantile bins; same function as validation scripts)
  Calibration slope from logistic recalibration on logit(p) with C=1e6.
Bootstrap distributions are descriptive and unadjusted. Calibration slope CIs
can be wide/hit numerical separation; n_valid is reported for each metric.
"""
import json
import sys
import warnings
from pathlib import Path

sys.path.append(r"C:\ProgramData\anaconda3\Lib\site-packages")
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261225
NBOOT = 2000
MODELS = ["sleepfm_tokmean", "auto_odi_only", "sleepfm_chunkmean", "sleepfm_resp"]
COHORTS = [
    ("iSLEEPS", "external/isleeps_2026/results_reconciled/external_isleeps_reconciled_predictions.csv"),
    ("UCDDB", "external/ucddb_2026/results/external_ucddb_predictions.csv"),
    ("DREAMS", "external/dreams_apnea_2026/results/external_dreams_predictions.csv"),
]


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


def calibration_slope(y, p):
    y = np.asarray(y, int); p = np.asarray(p, float)
    if len(np.unique(y)) < 2 or np.std(p) < 1e-12:
        return np.nan
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    if np.std(lp) < 1e-12:
        return np.nan
    try:
        return float(LogisticRegression(C=1e6, max_iter=2000, solver="lbfgs").fit(lp.reshape(-1, 1), y).coef_[0, 0])
    except Exception:
        return np.nan


def main():
    summaries, draws_all = [], []
    rng = np.random.default_rng(SEED)
    for cohort, rel in COHORTS:
        df = pd.read_csv(ROOT / rel)
        y = df["severe30"].to_numpy(int); n = len(df)
        assert n == len(y)
        draws = []
        for b in range(NBOOT):
            ii = rng.integers(0, n, n)
            yb = y[ii]; row = {"cohort": cohort, "boot": b, "n_unique": len(np.unique(ii))}
            for model in MODELS:
                pb = df[f"{model}_p_severe30"].to_numpy(float)[ii]
                row[f"{cohort}|{model}|brier"] = float(brier_score_loss(yb, pb))
                row[f"{cohort}|{model}|ece10"] = ece_quantile(yb, pb, 10)
                row[f"{cohort}|{model}|calibration_slope"] = calibration_slope(yb, pb)
            draws.append(row)
        dd = pd.DataFrame(draws)
        draws_all.append(dd)
        for model in MODELS:
            p = df[f"{model}_p_severe30"].to_numpy(float)
            points = {"brier": float(brier_score_loss(y, p)), "ece10": ece_quantile(y, p, 10), "calibration_slope": calibration_slope(y, p)}
            for metric, point in points.items():
                v = dd[f"{cohort}|{model}|{metric}"].replace([np.inf, -np.inf], np.nan).dropna()
                summaries.append({"cohort": cohort, "n": n, "n_severe": int(y.sum()), "model": model, "metric": metric,
                                  "point": point, "boot_mean": float(v.mean()) if len(v) else np.nan,
                                  "boot_median": float(v.median()) if len(v) else np.nan,
                                  "ci_low": float(v.quantile(.025)) if len(v) else np.nan,
                                  "ci_high": float(v.quantile(.975)) if len(v) else np.nan,
                                  "n_boot_requested": NBOOT, "n_boot_valid": int(len(v)),
                                  "n_boot_nonfinite": int(NBOOT - len(v)), "seed": SEED})
        print(cohort, "done", len(dd))
    all_draws = pd.concat(draws_all, ignore_index=True)
    all_draws.to_csv(OUT / "external_calibration_bootstrap_draws.csv", index=False)
    out = pd.DataFrame(summaries)
    out.to_csv(OUT / "external_calibration_uncertainty.csv", index=False)
    # paired differences for primary models where both draws are finite
    pair_rows = []
    for cohort, _ in COHORTS:
        dd = all_draws[all_draws.cohort == cohort]
        for metric in ["brier", "ece10", "calibration_slope"]:
            a = dd[f"{cohort}|sleepfm_tokmean|{metric}"].replace([np.inf, -np.inf], np.nan)
            b = dd[f"{cohort}|auto_odi_only|{metric}"].replace([np.inf, -np.inf], np.nan)
            d = (a - b).dropna()
            pair_rows.append({"cohort": cohort, "difference": "sleepfm_tokmean_minus_auto_odi_only", "metric": metric,
                              "median": float(d.median()), "ci_low": float(d.quantile(.025)), "ci_high": float(d.quantile(.975)),
                              "n_valid_pairs": int(len(d)), "n_boot": NBOOT})
    pair = pd.DataFrame(pair_rows); pair.to_csv(OUT / "external_calibration_paired_differences.csv", index=False)
    (OUT / "external_calibration_uncertainty.log").write_text(
        "Point estimates and percentile bootstrap intervals (2,000 patient-level resamples; seed 20261225)\n\n" +
        out.to_string(index=False) + "\n\nPaired differences\n" + pair.to_string(index=False), encoding="utf-8")
    print("\nPOINT + BOOTSTRAP CI\n", out.round(4).to_string(index=False))
    print("\nPAIRED DIFFERENCES\n", pair.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
