"""Convert one PSG-Audio (APNEA_dataset) EDF segment into SleepFM-ready HDF5.

PSG-Audio has 20 channels at 1/10/100/200/500/48000 Hz. SleepFM expects every
channel at 128 Hz, standardized, stored as separate HDF5 datasets (float16).
Only the 16 physiological channels selected below are loaded; the 48 kHz
Microphone/Tracheal audio channels are NOT touched by this converter.

Channel names are mapped to canonical names already present in
sleepfm/configs/channel_groups.json, so the stock SleepFM SetTransformerDataset
can consume the resulting HDF5 without editing its channel table.

Usage:
    python psgaudio_to_hdf5.py --edf "path/to/00000995-100507[001].edf" \
        --out "SleepFM/real_data/psgaudio_995_seg001/psg.hdf5"
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
import os

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / ".deps"))
sys.path.insert(0, str(REPO / "sleepfm"))

import numpy as np
import pyedflib

from preprocessing.preprocessing import EDFToHDF5Converter  # noqa: E402

# (raw EDF label, zero-based occurrence among channels with that label,
#  canonical SleepFM channel name, SleepFM modality)
SELECT = [
    ("EEG A1-A2", 0, "EEG A1-A2", "BAS"),
    ("EEG C3-A2", 0, "EEG C3-A2", "BAS"),
    ("EEG C4-A1", 0, "EEG C4-A1", "BAS"),
    ("EOG LOC-A2", 0, "EOG LOC-A2", "BAS"),
    ("EOG ROC-A2", 0, "EOG ROC-A2", "BAS"),
    ("EMG Chin", 0, "EMG Chin", "EMG"),
    ("Leg 1", 0, "Leg 1", "EMG"),
    ("Leg 2", 0, "Leg 2", "EMG"),
    ("ECG I", 0, "ECG I", "EKG"),
    ("Snore", 0, "Snore", "RESP"),
    # PSG-Audio has two channels called "Flow Patient":
    #   first = thermistor -> canonical "Airflow"
    #   second = pressure cannula -> canonical "Nasal Pressure"
    ("Flow Patient", 0, "Airflow", "RESP"),
    ("Flow Patient", 1, "Nasal Pressure", "RESP"),
    ("Effort THO", 0, "Effort THO", "RESP"),
    ("Effort ABD", 0, "Abdomen", "RESP"),          # only spelling differs
    ("SpO2", 0, "SpO2", "RESP"),
    ("PulseRate", 0, "PulseRate", "RESP"),
]


def resolve_channels(labels):
    by_label = defaultdict(list)
    for i, lab in enumerate(labels):
        by_label[lab.strip()].append(i)
    chosen = []
    for raw, occ, canonical, modality in SELECT:
        if raw not in by_label or occ >= len(by_label[raw]):
            raise KeyError(f"EDF has no {raw!r} occurrence #{occ}; labels={labels}")
        idx = by_label[raw][occ]
        chosen.append({"raw": raw, "raw_index": idx, "occurrence": occ,
                       "canonical": canonical, "modality": modality})
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resample-rate", type=int, default=128)
    args = ap.parse_args()

    edf_path = Path(args.edf).resolve()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with pyedflib.EdfReader(str(edf_path)) as f:
        labels = [f.getLabel(i) for i in range(f.signals_in_file)]
        chosen = resolve_channels(labels)
        raw_dur = f.file_duration
        print(f"EDF: {edf_path.name} | signals={f.signals_in_file} | duration={raw_dur:.1f}s")
        print("Selected channels (raw index -> canonical -> modality):")
        for c in chosen:
            print(f"  {c['raw_index']:2d} {c['raw']!r:18s} -> {c['canonical']:15s} {c['modality']}")

        signals = [f.readSignal(c["raw_index"]).astype(np.float64) for c in chosen]
        rates = [float(f.getSampleFrequency(c["raw_index"])) for c in chosen]

    # common duration across channels, trim tiny edge mismatches
    duration = min(len(s) / r for s, r in zip(signals, rates))
    signals = [s[: int(round(duration * r))] for s, r in zip(signals, rates)]
    print(f"Read {len(signals)} channels; common duration={duration:.3f}s; raw rates={sorted(set(rates))}")

    # Reuse the official resampling + z-score implementation.
    # (Use a normal folder instead of TemporaryDirectory: the DSH Windows sandbox
    #  refuses temp cleanup, while the target folder is writable.)
    conv = EDFToHDF5Converter(root_dir=str(out_path.parent), target_dir=str(out_path.parent),
                              resample_rate=args.resample_rate, num_threads=1)
    t1 = time.time()
    resampled = conv.resample_signals(signals, rates)
    print(f"resampled -> {resampled.shape} in {time.time()-t1:.1f}s")
    names = [c["canonical"] for c in chosen]
    conv.save_to_hdf5(resampled, names, [], [], str(out_path))

    meta = {
        "source_edf": str(edf_path),
        "source_edf_bytes": edf_path.stat().st_size,
        "source_duration_s": raw_dur,
        "common_duration_s": duration,
        "target_rate_hz": args.resample_rate,
        "output_shape": list(resampled.shape),
        "output_dtype": "float16",
        "preprocessing": "official EDFToHDF5Converter.resample_signals: lowpass(64Hz) if rate>128, linear interpolation to 128Hz, per-channel z-score, float16 HDF5",
        "channels": chosen,
        "excluded": {
            "RR (10Hz)": "not in SleepFM channel table",
            "Body (1Hz)": "not in SleepFM channel table",
            "Mic (48kHz)": "48 kHz audio; excluded to avoid loading/high-rate resampling (not needed for the sleep-staging demo)",
            "Tracheal (48kHz)": "48 kHz audio; not in SleepFM channel table",
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(out_path.with_suffix(".meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"Saved {out_path} ({out_path.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
