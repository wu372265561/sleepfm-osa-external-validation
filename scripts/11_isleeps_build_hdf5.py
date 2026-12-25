#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Convert public iSLEEPS EDFs to SleepFM-ready HDF5 with explicit channel mapping.

Mapping uses the channels common to the public 40-subject record and their
accepted canonical SleepFM channel names:
  BAS : C4:M1, C3:M2, O2:M1, O1:M2, E1:M2, E2:M2 (6; optional F3/F4 omitted)
  EMG : one chin channel (EMG/Chin 1) + available right/left leg (PLMr/PLMl)
  EKG : ECG 2 or ECG -> ECG II
  RESP: Snore, Pressure Flow->Nasal Pressure, Flow Th->Airflow, SPO2, Pulse,
        Thorax/RIP Thorax->Thorax, Abdomen/RIP Abdomen->Abdomen (Abdomen absent in 6 subjects)
Official preprocessing is used: optional 64-Hz low-pass when native rate>128 Hz,
linear interpolation to 128 Hz, per-channel whole-record z-score, float16 HDF5.
"""
import argparse
import io
import json
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(os.environ.get("ISLEEPS_ROOT", str(Path(__file__).resolve().parents[1] / "data_raw" / "iSLEEPS"))).resolve()
IPO = ROOT / "external" / "isleeps_2026"
HDF5 = IPO / "hdf5"; HDF5.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(os.environ.get("SLEEPFM_ROOT", str(Path(__file__).resolve().parents[1].parent / "SleepFM"))).resolve() / ".deps"))
# use dependencies installed via requirements.txt
sys.path.insert(0, str(Path(os.environ.get("SLEEPFM_ROOT", str(Path(__file__).resolve().parents[1].parent / "SleepFM"))).resolve() / "sleepfm"))
import numpy as np
import pandas as pd
import pyedflib
from preprocessing.preprocessing import EDFToHDF5Converter

CONV = EDFToHDF5Converter(root_dir=str(HDF5), target_dir=str(HDF5), resample_rate=128, num_threads=1)
CHANNEL_GROUPS = json.loads((Path(os.environ.get("SLEEPFM_ROOT", str(Path(__file__).resolve().parents[1].parent / "SleepFM"))).resolve() / "sleepfm" / "configs" / "channel_groups.json").read_text(encoding="utf-8"))


def select(labels):
    """Return list of (raw_index, raw_label, canonical, modality), asserting acceptance."""
    labels = [x.strip() for x in labels]
    idx = {}
    for i, x in enumerate(labels):
        idx.setdefault(x, []).append(i)
    chosen = []

    def take(raw, canonical, modality):
        if raw not in idx:
            return False
        i = idx[raw][0]
        chosen.append((i, raw, canonical, modality)); return True

    # Two equivalent referential styles are used across the 100-subject release
    # (M1/M2 in 1-60 and four of 61-100; A1/A2 in most of 61-100). Both names are
    # present in SleepFM channel_groups and must be accepted as BAS.
    for alternatives in [("C4:M1", "C4:A1"), ("C3:M2", "C3:A2"), ("O2:M1", "O2:A1"),
                         ("O1:M2", "O1:A2"), ("E1:M2", "EOG1:A2"), ("E2:M2", "EOG2:A2")]:
        ok = False
        for raw in alternatives:
            if take(raw, raw, "BAS"):
                ok = True; break
        assert ok, (alternatives, labels)
    # one chin; Chin 1 is the label used by the two subjects with a 512 Hz montage
    if not take("EMG", "Chin", "EMG"):
        assert take("Chin 1", "Chin", "EMG"), labels
    # legs: right -> Leg 1, left -> Leg 2 (when absent, channel is simply omitted)
    if not (take("PLMr", "Leg 1", "EMG") or take("PLM r", "Leg 1", "EMG")):
        raise KeyError("no right leg EMG " + str(labels))
    if not (take("PLMl", "Leg 2", "EMG") or take("PLM l", "Leg 2", "EMG")):
        pass
    if not (take("ECG 2", "ECG II", "EKG") or take("ECG", "ECG II", "EKG")):
        raise KeyError("no ECG")
    for raw, canonical in [("Snore", "Snore"), ("Pressure Flow", "Nasal Pressure"),
                           ("Flow Th", "Airflow"), ("SPO2", "SPO2"), ("Pulse", "Pulse")]:
        assert take(raw, canonical, "RESP"), (raw, labels)
    if not (take("Thorax", "Thorax", "RESP") or take("RIP Thorax", "Thorax", "RESP")):
        raise KeyError("no thorax " + str(labels))
    if not (take("Abdomen", "Abdomen", "RESP") or take("RIP Abdomen", "Abdomen", "RESP")):
        pass
    for _, _, canonical, modality in chosen:
        assert canonical in set(CHANNEL_GROUPS[modality]), (canonical, modality)
    return chosen


def convert_subject(n):
    pid = f"SN{n:02d}"
    outdir = HDF5 / pid; outdir.mkdir(exist_ok=True)
    outp = outdir / "001.hdf5"; metap = outdir / "meta.json"
    if outp.exists() and outp.stat().st_size > 10000 and metap.exists():
        print("exists", pid, flush=True); return
    t0 = time.time()
    f = pyedflib.EdfReader(str(SRC / f"SN{n}.edf"))
    labels = [f.getLabel(i).strip() for i in range(f.signals_in_file)]
    chosen = select(labels)
    rates = [float(f.getSampleFrequency(i)) for i, *_ in chosen]
    signals = [f.readSignal(i).astype(np.float64) for i, *_ in chosen]
    duration = min(len(s) / r for s, r in zip(signals, rates))
    signals = [s[: int(round(duration * r))] for s, r in zip(signals, rates)]
    f.close()
    names = [c for _, _, c, _ in chosen]
    assert len(names) == len(set(names)), names
    with redirect_stdout(io.StringIO()):
        resampled = CONV.resample_signals(signals, rates)
        tmp = outp.with_suffix(".tmp.hdf5")
        CONV.save_to_hdf5(resampled, names, [], [], str(tmp))
    tmp.replace(outp)
    meta = {"patient_id": pid, "subject_number": n, "source_edf": str(SRC / f"SN{n}.edf"),
            "duration_s": duration, "target_rate_hz": 128, "shape": list(resampled.shape),
            "channels": [{"raw_index": i, "raw_label": raw, "canonical": c, "modality": m}
                         for i, raw, c, m in chosen],
            "raw_rates": rates, "elapsed_s": round(time.time() - t0, 1)}
    metap.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{pid} ok: {len(chosen)} ch, {duration/3600:.2f} h, {resampled.shape}, {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--subjects", default=""); ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    ns = [int(x) for x in args.subjects.split(",") if x] if args.subjects else list(range(1, 101))
    if args.limit: ns = ns[: args.limit]
    print("converting", len(ns), "subjects to SleepFM HDF5", flush=True)
    for n in ns: convert_subject(n)
    # mapping manifest
    rows = []
    for p in sorted(HDF5.glob("SN*/meta.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        rows.append({"patient_id": m["patient_id"], "duration_s": m["duration_s"], "n_channels": len(m["channels"]),
                     "n_bas": sum(c["modality"] == "BAS" for c in m["channels"]),
                     "n_resp": sum(c["modality"] == "RESP" for c in m["channels"]),
                     "n_ekg": sum(c["modality"] == "EKG" for c in m["channels"]),
                     "n_emg": sum(c["modality"] == "EMG" for c in m["channels"]),
                     "channels": ";".join(c["canonical"] for c in m["channels"])})
    pd.DataFrame(rows).to_csv(IPO / "channel_mapping_manifest.csv", index=False)
    print("done; mapped", len(rows), "subjects", flush=True)


if __name__ == "__main__":
    main()
