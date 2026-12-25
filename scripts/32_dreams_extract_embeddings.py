#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extract frozen SleepFM embeddings for DREAMS Apnea (12) with the same models/readout."""
import importlib.util
import json
import sys
import time
from pathlib import Path
import os
import numpy as np, h5py, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
IPO = ROOT / "external" / "dreams_apnea_2026"
HDF5 = IPO / "hdf5"; EMB = IPO / "embeddings"; EMB.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("primary_extract04", ROOT / "scripts" / "04_extract_all_embeddings.py")
m04 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m04)
m04.HDF5 = HDF5; m04.EMB = EMB

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)
    model, config, channel_groups = m04.load_model(device)
    pids = sorted(p.name for p in HDF5.iterdir() if (p / "001.hdf5").exists())
    print("subjects", len(pids), flush=True)
    rows = []; t0 = time.time()
    for i, pid in enumerate(pids, 1):
        hp = EMB / f"{pid}.h5"; mp = EMB / f"{pid}.json"
        if hp.exists() and mp.exists() and hp.stat().st_size > 10000:
            print("exists", pid, flush=True); continue
        t1 = time.time(); meta = m04.run_patient(pid, model, config, channel_groups, device)
        rows.append({**meta, "patient_id": pid, "elapsed_s": round(time.time()-t1, 2)})
        print(f"[{i}/{len(pids)}] {pid}: chunks={meta['n_chunks']} tokens={meta['n_tokens']} ({time.time()-t1:.1f}s)", flush=True)
    pd.DataFrame(rows).to_csv(IPO / "embedding_manifest.csv", index=False)
    print("elapsed", round(time.time()-t0, 1), flush=True)

if __name__ == "__main__":
    main()

