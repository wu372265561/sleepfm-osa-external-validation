#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Convert PSG-IPA raw Respiration EDs (5 subjects) to SleepFM HDF5."""
import io, json, sys, time
from contextlib import redirect_stdout
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[1]; IPO = ROOT / "external" / "psgipa_2026"
HDF5 = IPO / "hdf5"; HDF5.mkdir(parents=True, exist_ok=True)
SRC = Path(os.environ.get("PSG_IPA_ROOT", str(Path(__file__).resolve().parents[1] / "data_raw" / "PSG-IPA"))).resolve() / "Resp_events" / "PSG"
sys.path.insert(0, str(Path(os.environ.get("SLEEPFM_ROOT", str(Path(__file__).resolve().parents[1].parent / "SleepFM"))).resolve() / "sleepfm"))
import numpy as np, pandas as pd, pyedflib
from preprocessing.preprocessing import EDFToHDF5Converter
CONV = EDFToHDF5Converter(root_dir=str(HDF5), target_dir=str(HDF5), resample_rate=128, num_threads=1)
CG = json.loads((Path(os.environ.get("SLEEPFM_ROOT", str(Path(__file__).resolve().parents[1].parent / "SleepFM"))).resolve() / "sleepfm" / "configs" / "channel_groups.json").read_text(encoding="utf-8"))


def select(labels):
    idx = {l: i for i, l in enumerate(labels)}
    pairs = [("EEG F4-M1", "F4-M1", "BAS"), ("EEG O2-M1", "O2-M1", "BAS"),
             ("EOG E1-M2", "E1-M2", "BAS"), ("EOG E2-M2", "E2-M2", "BAS"),
             ("EMG chin", "Chin", "EMG"), ("EMG LAT", "Leg 1", "EMG"), ("EMG RAT", "Leg 2", "EMG"),
             ("ECG", "ECG I", "EKG"), ("Resp nasal", "Nasal Pressure", "RESP"),
             ("Resp abdomen", "Abdomen", "RESP"), ("Resp chest", "Effort THO", "RESP"), ("SaO2", "SpO2", "RESP")]
    chosen = []
    for raw, canonical, mod in pairs:
        assert raw in idx, (raw, labels); assert canonical in CG[mod], (canonical, mod)
        chosen.append((idx[raw], raw, canonical, mod))
    # third EEG: C4-M1 in SN1-4; Cz-M1 in SN5. Keep both accepted identities.
    for raw, canonical in [("EEG C4-M1", "C4-M1"), ("EEG Cz-M1", "Cz")]:
        if raw in idx:
            assert canonical in CG["BAS"]; chosen.insert(2, (idx[raw], raw, canonical, "BAS")); break
    else: raise KeyError(("third EEG", labels))
    return chosen


def main():
    rows = []
    for sub in range(1, 6):
        pid = f"SN{sub}"; outdir = HDF5 / pid; outdir.mkdir(exist_ok=True); outp = outdir / "001.hdf5"; metap = outdir / "meta.json"
        if outp.exists() and outp.stat().st_size > 10000 and metap.exists(): print("exists", pid, flush=True); continue
        t0 = time.time(); f = pyedflib.EdfReader(str(SRC / f"{pid}_Respiration.edf")); labels = [f.getLabel(i).strip() for i in range(f.signals_in_file)]
        chosen = select(labels); rates = [float(f.getSampleFrequency(i)) for i, *_ in chosen]; signals = [f.readSignal(i).astype(np.float64) for i, *_ in chosen]
        dur = min(len(s) / r for s, r in zip(signals, rates)); signals = [s[: int(round(dur * r))] for s, r in zip(signals, rates)]; f.close()
        names = [c for _, _, c, _ in chosen]; assert len(names) == len(set(names))
        with redirect_stdout(io.StringIO()):
            resampled = CONV.resample_signals(signals, rates); tmp = outp.with_suffix(".tmp.hdf5"); CONV.save_to_hdf5(resampled, names, [], [], str(tmp))
        tmp.replace(outp)
        meta = {"patient_id": pid, "src": str(SRC / f"{pid}_Respiration.edf"), "duration_s": dur, "shape": list(resampled.shape),
                "channels": [{"raw_label": raw, "canonical": c, "modality": m} for _, raw, c, m in chosen], "raw_rates": rates, "elapsed_s": round(time.time()-t0, 1)}
        metap.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"); rows.append(meta)
        print(pid, "ok", len(chosen), "ch", f"{dur/3600:.2f}h", resampled.shape, f"{time.time()-t0:.1f}s", flush=True)
    pd.DataFrame([{"patient_id": m["patient_id"], "duration_s": m["duration_s"], "n_channels": len(m["channels"]), "channels": ";".join(c["canonical"] for c in m["channels"]), "raw_rates": json.dumps(m["raw_rates"])} for m in rows]).to_csv(IPO / "channel_mapping_manifest.csv", index=False)


if __name__ == "__main__":
    main()
