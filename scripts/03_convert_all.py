"""Bulk-convert all complete PSG-Audio EDF segments to SleepFM-ready HDF5.

Uses the verified 16-channel PSG-Audio mapping, 128 Hz resampling, z-score and
float16 HDF5 writing from the official EDFToHDF5Converter implementation.
Only the primary cohort (n=286 patients) from labels_final.csv is converted.
Existing valid outputs are skipped, so the script is resumable.
"""
import argparse
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stdout
from pathlib import Path
import os

REPO = Path(os.environ.get("SLEEPFM_ROOT", str(Path(__file__).resolve().parents[1].parent / "SleepFM"))).resolve()
sys.path.insert(0, str(REPO / ".deps"))
sys.path.insert(0, str(REPO / "sleepfm"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compat"))

import h5py
import numpy as np
import pandas as pd
from loguru import logger

from fast_edf import read_selected_signals
from preprocessing.preprocessing import EDFToHDF5Converter

logger.remove()  # silence per-file loguru INFO in worker threads

ROOT = Path(__file__).resolve().parents[1]
HDF5_ROOT = ROOT / "hdf5"
EMPTY = ROOT / "_empty_root"
EMPTY.mkdir(exist_ok=True)
HDF5_ROOT.mkdir(exist_ok=True)

# One shared converter: methods only read self.resample_rate; safe for this use.
_CONV = EDFToHDF5Converter(root_dir=str(EMPTY), target_dir=str(HDF5_ROOT),
                           resample_rate=128, num_threads=1)


def convert_one(rec):
    pid = rec["patient_id"]
    seg = int(rec["segment"])
    src = Path(rec["path"])
    out_dir = HDF5_ROOT / pid
    out = out_dir / f"{seg:03d}.hdf5"
    t0 = time.time()
    if out.exists() and out.stat().st_size > 10_000:
        return dict(patient_id=pid, segment=seg, hdf5=str(out), status="exists",
                    status_ok=True, elapsed_s=0.0)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        # Fast selective reader: mmap only the physiological prefix of each
        # 1-s EDF data record (skips the two 48 kHz audio channels).
        signals, rates, labels, chosen = read_selected_signals(src)
        duration = min(len(s) / r for s, r in zip(signals, rates))
        signals = [s[: int(round(duration * r))] for s, r in zip(signals, rates)]
        with redirect_stdout(io.StringIO()):
            resampled = _CONV.resample_signals(signals, rates)
            names = [c["canonical"] for c in chosen]
            tmp = out.with_suffix(".tmp.hdf5")
            _CONV.save_to_hdf5(resampled, names, [], [], str(tmp))
        tmp.replace(out)
        with h5py.File(out, "r") as hf:
            n = int(next(iter(hf.values())).shape[0])
            nchan = len(hf.keys())
        return dict(patient_id=pid, segment=seg, hdf5=str(out), status="ok", status_ok=True,
                    n_channels=nchan, n_samples=n, duration_s=duration, elapsed_s=round(time.time()-t0, 2))
    except Exception as e:
        return dict(patient_id=pid, segment=seg, hdf5=str(out), status=f"ERROR:{type(e).__name__}:{str(e)[:200]}",
                    status_ok=False, elapsed_s=round(time.time()-t0, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    inv = pd.read_csv(ROOT / "data" / "edf_inventory.csv")
    labels = pd.read_csv(ROOT / "data" / "labels_final.csv")
    inc = set(labels.loc[labels.include_primary, "patient_id"])
    jobs = inv[(inv.read_ok) & (inv.patient_id.isin(inc))].sort_values(["patient_id", "segment"]).to_dict("records")
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"converting {len(jobs)} EDF segments with {args.workers} threads...", flush=True)
    t0 = time.time()
    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(convert_one, r) for r in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            records.append(rec)
            if i % 50 == 0 or i == len(jobs) or not rec["status_ok"]:
                ok = sum(1 for r in records if r["status_ok"])
                print(f"  {i}/{len(jobs)} done, ok={ok}, failed={i-ok}, elapsed={time.time()-t0:.0f}s", flush=True)
    recdf = pd.DataFrame(records).sort_values(["patient_id", "segment"])
    outcsv = ROOT / "data" / "preprocess_manifest.csv"
    if not args.limit:
        recdf.to_csv(outcsv, index=False)
    print("status counts:", recdf.status.value_counts().to_dict())
    print("failed rows:")
    if (~recdf.status_ok).any():
        print(recdf.loc[~recdf.status_ok].to_string(index=False))
    print("total hdf5:", sum(1 for r in records if r["status_ok"]), "elapsed:", round(time.time()-t0, 1), "s")


if __name__ == "__main__":
    main()
