"""Assemble patient-level SleepFM feature matrices and the frozen label table.

Outputs:
  features/features.npz
  features/patient_features.csv (labels + baseline summary features)
  features/feature_summary.json
"""
import json
import sys
from pathlib import Path
import os

sys.path.insert(0, str(Path(os.environ.get("SLEEPFM_ROOT", str(Path(__file__).resolve().parents[1].parent / "SleepFM"))).resolve() / ".deps"))

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EMB = ROOT / "embeddings"
FEAT = ROOT / "features"
FEAT.mkdir(exist_ok=True)
MODS = ["BAS", "RESP", "EKG", "EMG"]

labels = pd.read_csv(ROOT / "data" / "labels_final.csv")
labels = labels[labels.include_primary].sort_values("patient_id").reset_index(drop=True)
n = len(labels)
print("primary patients:", n)

X_tokmean, X_tokstd, X_chunkmean = [], [], []
mod_tokmean = {m: [] for m in MODS}
chunk_counts = []
for pid in labels.patient_id:
    fpath = EMB / f"{pid}.h5"
    with h5py.File(fpath, "r") as f:
        tm, ts, cm = [], [], []
        for m in MODS:
            tok = f["tokens"][m][:].astype(np.float32)
            ch = f["chunks"][m][:].astype(np.float32)
            mu = tok.mean(0); sd = tok.std(0)
            tm.append(mu); ts.append(sd); cm.append(ch.mean(0))
            mod_tokmean[m].append(mu)
        X_tokmean.append(np.concatenate(tm)); X_tokstd.append(np.concatenate(ts)); X_chunkmean.append(np.concatenate(cm))
        chunk_counts.append(int(f.attrs["n_chunks"]))

X_tokmean = np.stack(X_tokmean).astype(np.float32)
X_tokstd = np.stack(X_tokstd).astype(np.float32)
X_chunkmean = np.stack(X_chunkmean).astype(np.float32)
X_tokmeanstd = np.concatenate([X_tokmean, X_tokstd], axis=1).astype(np.float32)

np.savez_compressed(
    FEAT / "features.npz",
    patient_id=labels.patient_id.to_numpy().astype("U"),
    y_ahi=labels.ahi.to_numpy(np.float32),
    y_log_ahi=labels.ahi_log.to_numpy(np.float32),
    y_severe30=labels.severe30.to_numpy(np.int64),
    y_severe15=labels.severe15.to_numpy(np.int64),
    y_severity4=labels.severity4.to_numpy(np.int64),
    X_tokmean=X_tokmean, X_tokmeanstd=X_tokmeanstd, X_chunkmean=X_chunkmean,
    mod_tokmean_BAS=np.stack(mod_tokmean["BAS"]), mod_tokmean_RESP=np.stack(mod_tokmean["RESP"]),
    mod_tokmean_EKG=np.stack(mod_tokmean["EKG"]), mod_tokmean_EMG=np.stack(mod_tokmean["EMG"]),
    chunk_count=np.asarray(chunk_counts, dtype=np.int64),
)
print("X_tokmean", X_tokmean.shape, "X_tokmeanstd", X_tokmeanstd.shape, "X_chunkmean", X_chunkmean.shape)

# ---- baseline / routinely available summary features -----------------------
df = labels.copy()
df["sex_male"] = (df.gender.str.strip().str.lower() == "male").astype(int)
for c in ["wake_frac_rec", "n1_frac_tst", "n2_frac_tst", "n3_frac_tst", "rem_frac_tst",
          "tst_h", "arousal_index", "desaturation_index", "limb_index", "snore_index"]:
    df[c] = df[c].astype(float)
df["log1p_arousal_index"] = np.log1p(df.arousal_index)
df["log1p_desaturation_index"] = np.log1p(df.desaturation_index)
df["log1p_limb_index"] = np.log1p(df.limb_index)
df["log1p_snore_index"] = np.log1p(df.snore_index)
df["chunk_count"] = chunk_counts
cols = ["patient_id", "ahi", "ahi_log", "severe30", "severe15", "severity4", "gender", "sex_male",
        "recording_h", "tst_h", "wake_frac_rec", "n1_frac_tst", "n2_frac_tst", "n3_frac_tst", "rem_frac_tst",
        "arousal_index", "desaturation_index", "limb_index", "snore_index",
        "log1p_arousal_index", "log1p_desaturation_index", "log1p_limb_index", "log1p_snore_index",
        "chunk_count"]
df[cols].to_csv(FEAT / "patient_features.csv", index=False)

summary = {
    "n_patients": int(n),
    "modality_order": MODS,
    "X_tokmean_shape": list(X_tokmean.shape),
    "X_tokmeanstd_shape": list(X_tokmeanstd.shape),
    "X_chunkmean_shape": list(X_chunkmean.shape),
    "total_chunks": int(sum(chunk_counts)),
    "total_tokens": int(sum(chunk_counts) * 60),
    "n_chunks_describe": pd.Series(chunk_counts).describe().round(1).to_dict(),
    "finite_all": bool(np.isfinite(X_tokmean).all() and np.isfinite(X_tokstd).all() and np.isfinite(X_chunkmean).all()),
    "severe30_counts": labels.severe30.value_counts().to_dict(),
    "severe15_counts": labels.severe15.value_counts().to_dict(),
    "severity4_counts": labels.severity4.value_counts().to_dict(),
    "baseline_features": ["sex_male", "tst_h", "wake_frac_rec", "n1_frac_tst", "n2_frac_tst", "n3_frac_tst", "rem_frac_tst",
                          "log1p_arousal_index", "log1p_desaturation_index", "log1p_limb_index", "log1p_snore_index"],
}
(FEAT / "feature_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
