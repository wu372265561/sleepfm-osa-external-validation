#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extract frozen SleepFM base-encoder embeddings for iSLEEPS public 40.

Reuses the verified primary-cohort extraction implementation (04_...py) but
points its HDF5/EMB globals at external/isleeps_2026. Same frozen checkpoint:
sleepfm/checkpoints/model_base/best.pt; 5-min chunks, 5-s tokens, per-modality
mean over tokens (128-d each -> 512-d concatenated feature in downstream fit).
"""
import importlib.util
import json
import sys
import time
from pathlib import Path
import os

import numpy as np
import h5py
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
IPO = ROOT / "external" / "isleeps_2026"
HDF5 = IPO / "hdf5"; EMB = IPO / "embeddings"; EMB.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location("primary_extract04", ROOT / "scripts" / "04_extract_all_embeddings.py")
m04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m04)
m04.HDF5 = HDF5
m04.EMB = EMB


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, "torch", torch.__version__, flush=True)
    model, config, channel_groups = m04.load_model(device)
    print("frozen SleepFM loaded", flush=True)
    pids = [f"SN{n:02d}" for n in range(1, 101)]
    rows = []
    t0 = time.time()
    for i, pid in enumerate(pids, 1):
        hfdir = HDF5 / pid
        if not (hfdir / "001.hdf5").exists():
            print("missing hdf5", pid, flush=True); continue
        hp = EMB / f"{pid}.h5"; mp = EMB / f"{pid}.json"
        if hp.exists() and mp.exists() and hp.stat().st_size > 10000:
            print("exists", pid, flush=True); continue
        t1 = time.time()
        try:
            meta = m04.run_patient(pid, model, config, channel_groups, device)
            rows.append({**meta, "patient_id": pid, "elapsed_s": round(time.time()-t1, 2)})
            print(f"[{i}/40] {pid}: chunks={meta['n_chunks']} tokens={meta['n_tokens']} ({time.time()-t1:.1f}s)", flush=True)
        except Exception as e:
            print("FAIL", pid, type(e).__name__, str(e)[:300], flush=True)
    pd.DataFrame(rows).to_csv(IPO / "embedding_manifest.csv", index=False)
    print("elapsed", round(time.time()-t0, 1), flush=True)


if __name__ == "__main__":
    main()
