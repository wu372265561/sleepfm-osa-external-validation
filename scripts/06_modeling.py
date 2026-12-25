"""Fit all pre-specified models with patient-level repeated stratified CV.

Outputs out-of-fold predictions for each task × model × repeat to
  results/oof/<task>__<model>.npz
and a manifest of selected hyperparameters:
  results/hyperparameters.json

Tasks:
  reg : y = log(AHI), RidgeCV inside each outer training fold
  cls : y = severe OSA (AHI>=30), L2 LogisticRegressionCV inside each outer fold

No test-fold information is used for scaling or hyper-parameter selection.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path
import os

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEAT = ROOT / "features"
OUT = ROOT / "results" / "oof"
OUT.mkdir(parents=True, exist_ok=True)

N_REPEATS = 10
SEEDS = list(range(42, 42 + N_REPEATS))
N_SPLITS = 5
ALPHAS = np.array([0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
CS = np.array([0.001, 0.01, 0.1, 1.0, 10.0, 100.0])

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def load_data():
    z = np.load(FEAT / "features.npz", allow_pickle=True)
    pf = pd.read_csv(FEAT / "patient_features.csv")
    assert (z["patient_id"] == pf.patient_id.astype(str).values).all()
    summary_cols = ["sex_male", "tst_h", "wake_frac_rec", "n1_frac_tst", "n2_frac_tst", "n3_frac_tst",
                    "rem_frac_tst", "log1p_arousal_index", "log1p_desaturation_index",
                    "log1p_limb_index", "log1p_snore_index"]
    fs = {
        "sleepfm_tokmean": z["X_tokmean"],
        "sleepfm_chunkmean": z["X_chunkmean"],
        "sleepfm_tokmeanstd": z["X_tokmeanstd"],
        "sleepfm_bas": z["mod_tokmean_BAS"],
        "sleepfm_resp": z["mod_tokmean_RESP"],
        "sleepfm_ekg": z["mod_tokmean_EKG"],
        "sleepfm_emg": z["mod_tokmean_EMG"],
        "summary_psg": pf[summary_cols].to_numpy(np.float32),
        "sleep_structure_only": pf[["sex_male", "tst_h", "wake_frac_rec", "n1_frac_tst", "n2_frac_tst",
                                     "n3_frac_tst", "rem_frac_tst"]].to_numpy(np.float32),
        "odi_only": pf[["log1p_desaturation_index"]].to_numpy(np.float32),
        "auto_odi_only": np.log1p(pf[["odi3_auto_tst"]].to_numpy(np.float32)),
        "sleepfm_plus_summary": np.concatenate([z["X_tokmean"], pf[summary_cols].to_numpy(np.float32)], axis=1),
    }
    y = {
        "reg": z["y_log_ahi"].astype(np.float64),
        "cls": z["y_severe30"].astype(np.int64),
    }
    return fs, y, z, pf


def outer_splits(y_cls, seed):
    return list(StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed).split(np.zeros(len(y_cls)), y_cls))


def inner_splits(y_cls_tr, seed):
    return list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + 7777).split(np.zeros(len(y_cls_tr)), y_cls_tr))


def fit_one_model(X, y_reg, y_cls, task, model_name, seed_base=0):
    """Return OOF predictions for all repeats for one task/model."""
    n = len(y_reg)
    preds = np.full((N_REPEATS, n), np.nan, dtype=np.float64)
    chosen = []
    for ri, seed in enumerate(SEEDS):
        y_for_split = y_cls
        for fi, (tr, te) in enumerate(outer_splits(y_for_split, seed)):
            inner = inner_splits(y_for_split[tr], seed + fi)
            if task == "reg":
                pipe = make_pipeline(StandardScaler(),
                                     RidgeCV(alphas=ALPHAS, cv=inner, scoring="neg_mean_squared_error"))
                pipe.fit(X[tr], y_reg[tr])
                preds[ri, te] = pipe.predict(X[te])
                chosen.append(float(pipe.named_steps["ridgecv"].alpha_))
            else:
                pipe = make_pipeline(StandardScaler(),
                                     LogisticRegressionCV(Cs=CS, cv=inner, scoring="roc_auc", solver="lbfgs",
                                                          max_iter=5000, n_jobs=1, refit=True))
                pipe.fit(X[tr], y_cls[tr])
                preds[ri, te] = pipe.predict_proba(X[te])[:, 1]
                chosen.append(float(pipe.named_steps["logisticregressioncv"].C_[0]))
    assert np.isfinite(preds).all()
    return preds, chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="reg,cls")
    ap.add_argument("--models", default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    fs, y, z, pf = load_data()
    tasks = args.tasks.split(",")
    names = args.models.split(",") if args.models else list(fs.keys())
    hpath = ROOT / "results" / "hyperparameters.json"
    hp = json.loads(hpath.read_text()) if hpath.exists() else {}
    for task in tasks:
        for name in names:
            out = OUT / f"{task}__{name}.npz"
            if out.exists() and not args.overwrite:
                print("exists, skip:", out.name, flush=True)
                continue
            X = np.asarray(fs[name], dtype=np.float64)
            t0 = time.time()
            preds, chosen = fit_one_model(X, y["reg"], y["cls"], task, name)
            np.savez_compressed(out, oof=preds, y_reg=y["reg"], y_cls=y["cls"], patient_id=z["patient_id"])
            hp.setdefault(name, {})[task] = {"n_features": int(X.shape[1]), "selected": chosen,
                                              "median_selected": float(np.median(chosen)),
                                              "elapsed_s": round(time.time()-t0, 1)}
            hpath.write_text(json.dumps(hp, indent=2), encoding="utf-8")
            print(f"{task:3s} {name:24s} done in {time.time()-t0:6.1f}s | median hparam {np.median(chosen):g}", flush=True)


if __name__ == "__main__":
    main()
