#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Convert DREAMS Apnea 12 EDFs to SleepFM HDF5 using a manual EDF reader.

pyedflib rejects these otherwise structurally valid EDFs (non-ASCII patient
field etc.), so script30's standards-based memmap header reader is reused.
Canonical SleepFM channel names are assigned by modality, keeping the same 18
channels for all 12 subjects.
"""
import importlib.util
import io
import json
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
IPO = ROOT / "external" / "dreams_apnea_2026"
HDF5 = IPO / "hdf5"; HDF5.mkdir(parents=True, exist_ok=True)
SRC = Path(os.environ.get("DREAMS_APNEA_ROOT", str(Path(__file__).resolve().parents[1] / "data_raw" / "DREAMS" / "databases" / "DREAMS_Apnea"))).resolve()
sys.path.insert(0, str(Path(os.environ.get("SLEEPFM_ROOT", str(Path(__file__).resolve().parents[1].parent / "SleepFM"))).resolve() / ".deps")); # use dependencies installed from requirements.txt
sys.path.insert(0, str(Path(os.environ.get("SLEEPFM_ROOT", str(Path(__file__).resolve().parents[1].parent / "SleepFM"))).resolve() / "sleepfm"))
import numpy as np
import pandas as pd
from preprocessing.preprocessing import EDFToHDF5Converter

spec = importlib.util.spec_from_file_location("dreams30", ROOT / "scripts" / "30_dreams_labels_spo2.py")
m30 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m30)
CONV = EDFToHDF5Converter(root_dir=str(HDF5), target_dir=str(HDF5), resample_rate=128, num_threads=1)
CG = json.loads((Path(os.environ.get("SLEEPFM_ROOT", str(Path(__file__).resolve().parents[1].parent / "SleepFM"))).resolve() / "sleepfm" / "configs" / "channel_groups.json").read_text(encoding="utf-8"))


def select(labels):
    labels = [x.strip() for x in labels]
    def idx(raw_alts):
        for raw in raw_alts:
            if raw in labels: return labels.index(raw), raw
        raise KeyError((raw_alts, labels))
    mapping = [
        # O2-A1 is absent from excerpt4/5/7, so it is omitted to keep the same
        # common channel set for all 12 recordings (4 EEG + 2 EOG).
        (["FP1-A2"], "Fp1", "BAS"), (["CZ-A1"], "Cz", "BAS"), (["O1-A2"], "O1", "BAS"),
        (["FP2-A1"], "Fp2", "BAS"),
        (["EOG1-A2", "EOG1"], "EOG-L", "BAS"), (["EOG2-A2", "EOG2"], "EOG-R", "BAS"),
        (["EMG1"], "Chin", "EMG"), (["EMG2"], "Leg 1", "EMG"), (["EMG3"], "Leg 2", "EMG"),
        (["ECG"], "ECG I", "EKG"),
        (["NAF1"], "Airflow", "RESP"), (["NAF2P-A1", "NAF2P"], "Nasal Pressure", "RESP"),
        (["VTH"], "Effort THO", "RESP"), (["VAB"], "Abdomen", "RESP"),
        (["SAO2"], "SpO2", "RESP"), (["PHONO"], "Snore", "RESP"), (["PULSE", "PULS"], "PulseRate", "RESP"),
    ]
    chosen = []
    for alts, canonical, modality in mapping:
        i, raw = idx(alts); assert canonical in CG[modality], (canonical, modality); chosen.append((i, raw, canonical, modality))
    return chosen


def main():
    rows = []
    for n in range(1, 13):
        pid = f"dreams{n:02d}"; outdir = HDF5 / pid; outdir.mkdir(exist_ok=True)
        outp = outdir / "001.hdf5"; metap = outdir / "meta.json"
        if outp.exists() and outp.stat().st_size > 10000 and metap.exists(): print("exists", pid, flush=True); continue
        t0 = time.time(); h = m30.read_edf(SRC / f"excerpt{n}.edf"); chosen = select(h["labels"])
        rates = [float(h["rates"][i]) for i, *_ in chosen]
        signals = [m30.read_channel(h, h["labels"][i]) for i, *_ in chosen]
        dur = min(len(s) / r for s, r in zip(signals, rates)); signals = [s[: int(round(dur * r))] for s, r in zip(signals, rates)]
        names = [c for _, _, c, _ in chosen]; assert len(names) == len(set(names))
        with redirect_stdout(io.StringIO()):
            resampled = CONV.resample_signals(signals, rates); tmp = outp.with_suffix(".tmp.hdf5")
            CONV.save_to_hdf5(resampled, names, [], [], str(tmp))
        tmp.replace(outp)
        meta = {"patient_id": pid, "src": str(SRC / f"excerpt{n}.edf"), "duration_s": dur, "shape": list(resampled.shape),
                "channels": [{"raw_label": raw, "canonical": c, "modality": mo} for _, raw, c, mo in chosen],
                "raw_rates": rates, "elapsed_s": round(time.time() - t0, 1)}
        metap.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"); rows.append(meta)
        print(pid, "ok", len(chosen), "ch", f"{dur/3600:.2f} h", resampled.shape, f"{time.time()-t0:.1f}s", flush=True)
    pd.DataFrame([{"patient_id": m["patient_id"], "duration_s": m["duration_s"], "n_channels": len(m["channels"]), "channels": ";".join(c["canonical"] for c in m["channels"]), "raw_rates": json.dumps(m["raw_rates"])} for m in rows]).to_csv(IPO / "channel_mapping_manifest.csv", index=False)


if __name__ == "__main__":
    main()
