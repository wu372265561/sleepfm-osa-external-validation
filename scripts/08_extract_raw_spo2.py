"""Extract raw SpO2 (1 Hz) from original PSG-Audio EDF segments.

This is a second selective pass over the 16-TB HDD because the SleepFM
preprocessing z-scored and resampled SpO2 to 128 Hz, losing the absolute
percentage scale needed for an automatic ODI3. EDF SpO2 is at 1 Hz (one int16
sample per 1-s data record) and occupies only 2 bytes of every ~197 KB record.
Memory-mapped page reads avoid reading the audio payload.

Outputs per patient: raw_spo2/<pid>.npz with concatenated 1-Hz SpO2 values in
segment order plus the length (seconds) of each segment.
"""
import argparse
import json
import mmap
import sys
import time
from pathlib import Path
import os

REPO = Path(os.environ.get("SLEEPFM_ROOT", str(Path(__file__).resolve().parents[1].parent / "SleepFM"))).resolve()
sys.path.insert(0, str(REPO / ".deps"))

import numpy as np
import pandas as pd
import pyedflib

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "raw_spo2"
OUT.mkdir(exist_ok=True)


def read_spo2_edf(path):
    """Return (values float32, sampling_freq_hz, duration_s)."""
    path = Path(path)
    with pyedflib.EdfReader(str(path)) as f:
        labels = [f.getLabel(i).strip() for i in range(f.signals_in_file)]
        if labels.count("SpO2") != 1:
            raise ValueError(f"SpO2 channel count != 1: {labels}")
        i = labels.index("SpO2")
        n_signals = f.signals_in_file
        smp = [int(f.samples_in_datarecord(k)) for k in range(n_signals)]
        nrec = int(f.datarecords_in_file)
        rate = float(f.getSampleFrequency(i))
        if abs(rate - 1.0) > 1e-6 or smp[i] != 1:
            raise ValueError(f"unexpected SpO2 layout rate={rate} smp={smp[i]}")
        dstart = 256 + 256 * n_signals
        recbytes = sum(smp) * 2
        off = sum(smp[:i]) * 2
        dmin = f.getDigitalMinimum(i); dmax = f.getDigitalMaximum(i)
        pmin = f.getPhysicalMinimum(i); pmax = f.getPhysicalMaximum(i)
        gain = (pmax - pmin) / (dmax - dmin)
        offset = pmin - gain * dmin
        dur = float(f.file_duration)
        if dstart + recbytes * nrec != path.stat().st_size:
            raise ValueError("EDF size/header mismatch")
    out = np.empty(nrec, dtype=np.float32)
    with open(path, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for r in range(nrec):
                pos = dstart + r * recbytes + off
                v = mm[pos:pos + 2]
                out[r] = (int.from_bytes(v, "little", signed=True)) * gain + offset
        finally:
            mm.close()
    return out, rate, dur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    inv = pd.read_csv(ROOT / "data" / "edf_inventory.csv")
    lab = pd.read_csv(ROOT / "data" / "labels_final.csv")
    inc = set(lab.loc[lab.include_primary, "patient_id"].astype(str))
    inv = inv[inv.read_ok & inv.patient_id.isin(inc)].sort_values(["patient_id", "segment"])
    # include ALL readable segments of primary patients (including short tail segments)
    inv = inv.to_dict("records")
    print("EDF segments to read (all primary, including <5min tails):", len(inv), flush=True)
    # group by patient
    pats = sorted(set(r["patient_id"] for r in inv))
    print("patients:", len(pats), flush=True)
    t0 = time.time()
    for pi, pid in enumerate(pats, 1):
        outp = OUT / f"{pid}.npz"
        if outp.exists():
            continue
        rows = sorted([r for r in inv if r["patient_id"] == pid], key=lambda r: r["segment"])
        arrays, lengths, rates, durations = [], [], [], []
        for r in rows:
            vals, rate, dur = read_spo2_edf(r["path"])
            arrays.append(vals); lengths.append(len(vals)); rates.append(rate); durations.append(dur)
        np.savez_compressed(outp, spo2=np.concatenate(arrays).astype(np.float32),
                            segment_lengths=np.asarray(lengths, dtype=np.int32),
                            segment_ids=np.asarray([int(r["segment"]) for r in rows], dtype=np.int32),
                            rates=np.asarray(rates, dtype=np.float32),
                            durations=np.asarray(durations, dtype=np.float32))
        if pi % 5 == 0 or pi == len(pats):
            print(f"  [{pi}/{len(pats)}] {pid}: {len(rows)} segs, {sum(lengths)} s, elapsed {time.time()-t0:.0f}s", flush=True)
    # manifest summary
    nfiles = len(list(OUT.glob("*.npz")))
    print("finished; patient npz files:", nfiles, "elapsed", round(time.time()-t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
