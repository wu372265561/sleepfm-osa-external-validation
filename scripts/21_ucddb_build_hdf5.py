#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Convert UCDDB .rec (EDF-format) files to SleepFM-ready HDF5.

Default TST/tony mapping for the same four modality groups:
 BAS: Lefteye->EOG-L, RightEye->EOG-R, C3A2->C3-A2, C4A1->C4-A1 (4)
 EMG: EMG->Chin, plus Right leg->Leg 1 / Left leg->Leg 2 when present (1-3)
 EKG: ECG->ECG I (1)
 RESP: Flow->Airflow, ribcage->Effort THO, abdo->Abdomen, SpO2->SpO2,
       Sound/Soud->Snore, Pulse->PulseRate (6)
Official SleepFM resampling/z-score/float16 pipeline is used.
"""
import io
import json
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
IPO = ROOT / "external" / "ucddb_2026"
HDF5 = IPO / "hdf5"; HDF5.mkdir(parents=True, exist_ok=True)
SRC = Path(os.environ.get("UCDDB_ROOT", str(Path(__file__).resolve().parents[1] / "data_raw" / "UCDDB"))).resolve()

sys.path.insert(0, str(Path(os.environ.get("SLEEPFM_ROOT", str(Path(__file__).resolve().parents[1].parent / "SleepFM"))).resolve() / ".deps"))
# use dependencies installed from requirements.txt
sys.path.insert(0, str(Path(os.environ.get("SLEEPFM_ROOT", str(Path(__file__).resolve().parents[1].parent / "SleepFM"))).resolve() / "sleepfm"))
import numpy as np
import pandas as pd
import pyedflib
from preprocessing.preprocessing import EDFToHDF5Converter

CONV = EDFToHDF5Converter(root_dir=str(HDF5), target_dir=str(HDF5), resample_rate=128, num_threads=1)
CHANNEL_GROUPS = json.loads((Path(os.environ.get("SLEEPFM_ROOT", str(Path(__file__).resolve().parents[1].parent / "SleepFM"))).resolve() / "sleepfm" / "configs" / "channel_groups.json").read_text(encoding="utf-8"))


def select(labels):
    labels = [x.strip() for x in labels]
    idx = {}
    for i, x in enumerate(labels): idx.setdefault(x, []).append(i)
    chosen = []

    def take(raw, canonical, modality):
        if raw not in idx: return False
        chosen.append((idx[raw][0], raw, canonical, modality)); return True

    for raw, canonical in [("Lefteye", "EOG-L"), ("RightEye", "EOG-R"), ("C3A2", "C3-A2"), ("C4A1", "C4-A1")]:
        assert take(raw, canonical, "BAS"), (raw, labels)
    assert take("EMG", "Chin", "EMG"), labels
    if "Right leg" in idx: take("Right leg", "Leg 1", "EMG")
    if "Left leg" in idx: take("Left leg", "Leg 2", "EMG")
    assert take("ECG", "ECG I", "EKG"), labels
    for raw, canonical in [("Flow", "Airflow"), ("ribcage", "Effort THO"), ("abdo", "Abdomen"),
                           ("SpO2", "SpO2"), ("Pulse", "PulseRate")]:
        assert take(raw, canonical, "RESP"), (raw, labels)
    assert take("Sound", "Snore", "RESP") or take("Soud", "Snore", "RESP"), labels
    for _, _, c, m in chosen: assert c in CHANNEL_GROUPS[m], (c, m, labels)
    return chosen


def main():
    rows = []
    for q in sorted(SRC.glob("*.rec")):
        pid = q.stem.lower(); outdir = HDF5 / pid; outdir.mkdir(exist_ok=True)
        outp = outdir / "001.hdf5"; metap = outdir / "meta.json"
        if outp.exists() and outp.stat().st_size > 10000 and metap.exists():
            print("exists", pid, flush=True); continue
        t0 = time.time()
        f = pyedflib.EdfReader(str(q)); labels = [f.getLabel(i).strip() for i in range(f.signals_in_file)]
        chosen = select(labels); rates = [float(f.getSampleFrequency(i)) for i, *_ in chosen]
        signals = [f.readSignal(i).astype(np.float64) for i, *_ in chosen]
        duration = min(len(s) / r for s, r in zip(signals, rates))
        signals = [s[: int(round(duration * r))] for s, r in zip(signals, rates)]
        f.close()
        names = [c for _, _, c, _ in chosen]; assert len(names) == len(set(names))
        with redirect_stdout(io.StringIO()):
            resampled = CONV.resample_signals(signals, rates)
            tmp = outp.with_suffix(".tmp.hdf5"); CONV.save_to_hdf5(resampled, names, [], [], str(tmp))
        tmp.replace(outp)
        meta = {"patient_id": pid, "src": str(q), "duration_s": duration, "target_rate_hz": 128,
                "shape": list(resampled.shape), "channels": [{"raw_index": i, "raw_label": raw, "canonical": c, "modality": m} for i, raw, c, m in chosen],
                "raw_rates": rates, "elapsed_s": round(time.time() - t0, 1)}
        metap.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        rows.append(meta)
        print(pid, "ok", len(chosen), "ch", f"{duration/3600:.2f} h", resampled.shape, f"{time.time()-t0:.1f}s", flush=True)
    # channel manifest from all meta
    ms = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(HDF5.glob("ucddb*/meta.json"))]
    pd.DataFrame([{"patient_id": m["patient_id"], "duration_s": m["duration_s"], "n_channels": len(m["channels"]),
                   "n_bas": sum(c["modality"] == "BAS" for c in m["channels"]), "n_resp": sum(c["modality"] == "RESP" for c in m["channels"]),
                   "n_ekg": sum(c["modality"] == "EKG" for c in m["channels"]), "n_emg": sum(c["modality"] == "EMG" for c in m["channels"]),
                   "channels": ";".join(c["canonical"] for c in m["channels"]), "raw_rates": json.dumps(m["raw_rates"])}
                  for m in ms]).to_csv(IPO / "channel_mapping_manifest.csv", index=False)
    print("done; subjects", len(ms), flush=True)


if __name__ == "__main__":
    main()
