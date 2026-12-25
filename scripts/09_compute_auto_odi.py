"""Automatic ODI3 from raw 1-Hz SpO2 (no human desaturation annotations used in detection).

Algorithm (fixed after sanity-checking candidate automatic definitions against
the scored RelativeDesaturation rate on an early subset, without using AHI):
- valid samples: finite, 0 < SpO2 <= 100 (0 = device dropout/initialisation).
- local basal reference = mean of the highest 4 valid SpO2 values in the
  preceding 40 s (including the current value); this follows the commonly used
  "highest values in a recent window" basal-reference principle (e.g. Medilog
  Darwin2 SpO2 calculation FAQ: mean of highest 4 values in the last 40 s).
- an event starts when SpO2 <= basal - 3.0 percentage points. The basal value
  is frozen for the event; the event ends when SpO2 recovers to >= basal - 1.5.
  A new event can start only after recovery.
- the 40-s window is reset at invalid samples / gaps >2 s; each EDF segment is
  processed independently (no baseline crosses segment boundaries).
- ODI3_auto = events / TST hours (same denominator as AHI); a recording-hour
  rate is also saved for sensitivity.

Inputs: raw_spo2/<pid>.npz (from 08_extract_raw_spo2.py), labels_final.csv.
Outputs: data/auto_odi_features.csv, data/auto_odi_segments.csv,
         data/auto_odi_summary.json; merges new columns into
         features/patient_features.csv.
"""
import json
from collections import deque
from pathlib import Path
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data"

BASELINE_WINDOW_S = 40.0
BASELINE_TOP_K = 4
DROP_PCT = 3.0
RECOVERY_GAP_PCT = 1.5


def analyse_chunk(t, x):
    """Detect hysteresis threshold events in one contiguous valid chunk.

    Returns list of (onset_time, duration_s, basal, nadir).
    """
    n = len(x)
    if n == 0:
        return []
    events = []
    state = False
    basal = 0.0
    onset_idx = 0
    nadir = 0.0
    recent = deque()  # (time, value) within trailing window including current
    for i in range(n):
        ti, vi = float(t[i]), float(x[i])
        recent.append((ti, vi))
        while recent and recent[0][0] < ti - BASELINE_WINDOW_S:
            recent.popleft()
        vals = [p[1] for p in recent]
        if len(vals) >= BASELINE_TOP_K:
            top = np.sort(vals)[-BASELINE_TOP_K:].mean()
        else:
            top = float(np.mean(vals))
        if not state:
            if vi <= top - DROP_PCT:
                state = True
                basal = top
                onset_idx = i
                nadir = vi
        else:
            nadir = min(nadir, vi)
            if vi >= basal - RECOVERY_GAP_PCT:
                dur = ti - float(t[onset_idx])
                events.append((float(t[onset_idx]), dur, float(basal), float(nadir)))
                state = False
    # do not emit incomplete tail events (no recovery observed)
    return events


def analyse_segment(x):
    """x: float32 raw SpO2 at 1 Hz. Return diagnostics dict."""
    x = np.asarray(x, dtype=float)
    valid_mask = np.isfinite(x) & (x > 0) & (x <= 100)
    idx = np.flatnonzero(valid_mask)
    xv = x[idx]
    out = {"n_samples": len(x), "n_valid": int(len(idx)), "n_missing": int(len(x) - len(idx)),
           "events": [], "valid_values": xv}
    if len(idx) == 0:
        return out
    t_all = idx.astype(float)
    cuts = np.where(np.diff(t_all) > 2.0)[0] + 1
    for tc, xc in zip(np.split(t_all, cuts), np.split(xv, cuts)):
        out["events"].extend(analyse_chunk(tc, xc))
    return out


def main():
    lab = pd.read_csv(OUT / "labels_final.csv")
    prim = lab[lab.include_primary].sort_values("patient_id").reset_index(drop=True)
    rows = []; seg_rows = []
    for pid in prim.patient_id:
        z = np.load(ROOT / "raw_spo2" / f"{pid}.npz")
        vals = z["spo2"]; lens = z["segment_lengths"].astype(int); segids = z["segment_ids"].astype(int)
        offset = 0
        all_events = []; valid_vals = []
        for si, (ln, segid) in enumerate(zip(lens, segids)):
            x = vals[offset: offset + ln]; offset += ln
            r = analyse_segment(x)
            all_events.extend(r["events"]); valid_vals.append(r["valid_values"])
            seg_rows.append({"patient_id": pid, "segment": int(segid), "n_samples": r["n_samples"],
                             "n_valid": r["n_valid"], "n_missing": r["n_missing"],
                             "n_desat_auto": len(r["events"])})
        valid_vals = np.concatenate(valid_vals) if valid_vals else np.array([])
        n_valid = len(valid_vals)
        tst_h = float(prim.loc[prim.patient_id == pid, "tst_h"].iloc[0])
        rec_s = float(prim.loc[prim.patient_id == pid, "recording_s"].iloc[0])
        durations = [e[1] for e in all_events]
        depths = [e[2] - e[3] for e in all_events]
        row = {
            "patient_id": pid,
            "n_samples_spo2": int(len(vals)), "n_valid_spo2": int(n_valid),
            "valid_fraction": n_valid / len(vals) if len(vals) else np.nan,
            "n_auto_desat3": int(len(all_events)),
            "odi3_auto_tst": len(all_events) / tst_h if tst_h > 0 else np.nan,
            "odi3_auto_recording": len(all_events) / (rec_s / 3600.0) if rec_s > 0 else np.nan,
            "odi3_auto_validhours": len(all_events) / (n_valid / 3600.0) if n_valid > 0 else np.nan,
            "spo2_mean": float(valid_vals.mean()) if n_valid else np.nan,
            "spo2_sd": float(valid_vals.std()) if n_valid else np.nan,
            "spo2_min": float(valid_vals.min()) if n_valid else np.nan,
            "spo2_p5": float(np.percentile(valid_vals, 5)) if n_valid else np.nan,
            "spo2_p1": float(np.percentile(valid_vals, 1)) if n_valid else np.nan,
            "t90_pct": float(100.0 * (valid_vals < 90).mean()) if n_valid else np.nan,
            "t85_pct": float(100.0 * (valid_vals < 85).mean()) if n_valid else np.nan,
            "mean_desat_depth": float(np.mean(depths)) if depths else np.nan,
            "mean_desat_duration": float(np.mean(durations)) if durations else np.nan,
        }
        rows.append(row)
    auto = pd.DataFrame(rows)
    auto.to_csv(OUT / "auto_odi_features.csv", index=False)
    pd.DataFrame(seg_rows).to_csv(OUT / "auto_odi_segments.csv", index=False)

    m = prim.merge(auto, on="patient_id")
    ann_rate = m["desaturation_index"].astype(float)
    auto_rate = m["odi3_auto_tst"].astype(float)
    print("auto ODI summary:")
    print(auto[["odi3_auto_tst", "odi3_auto_recording", "n_auto_desat3", "valid_fraction", "spo2_mean", "t90_pct", "mean_desat_depth", "mean_desat_duration"]].describe().round(2).to_string())
    print("\nvalid frac<0.99:", int((auto.valid_fraction < 0.99).sum()), "min", auto.valid_fraction.min())
    print("zero valid patients:", int((auto.n_valid_spo2 == 0).sum()))
    print("\nface-validity correlation with human RelativeDesaturation annotation index (annotation not used by algorithm):")
    print("  Pearson r (rates):", round(pearsonr(ann_rate, auto_rate).statistic, 4),
          " Spearman rho:", round(spearmanr(ann_rate, auto_rate).statistic, 4))
    print("  median annotated:", round(ann_rate.median(), 2), "median auto:", round(auto_rate.median(), 2))
    print("  mean annotated:", round(ann_rate.mean(), 2), "mean auto:", round(auto_rate.mean(), 2))
    print("  total auto events:", int(auto.n_auto_desat3.sum()), " vs annotated total:", int(m.desat_count.sum()))
    summary = {
        "n_patients": int(len(auto)), "n_segments": int(len(seg_rows)),
        "median_odi3_auto_tst": float(auto.odi3_auto_tst.median()),
        "iqr_odi3_auto_tst": [float(auto.odi3_auto_tst.quantile(.25)), float(auto.odi3_auto_tst.quantile(.75))],
        "pearson_r_vs_annotated_desat_index": float(pearsonr(ann_rate, auto_rate).statistic),
        "spearman_rho_vs_annotated_desat_index": float(spearmanr(ann_rate, auto_rate).statistic),
        "median_annotated_desat_index": float(ann_rate.median()),
        "total_auto_events": int(auto.n_auto_desat3.sum()), "total_annotated_events": int(m.desat_count.sum()),
        "n_patients_valid_fraction_lt_099": int((auto.valid_fraction < 0.99).sum()),
        "method": {
            "source": "raw EDF SpO2 at 1 Hz (not the z-scored SleepFM input; no human desaturation events used)",
            "baseline": "mean of highest 4 valid SpO2 values in trailing 40 s including current sample",
            "drop_percentage_points": DROP_PCT, "recovery_gap_points": RECOVERY_GAP_PCT,
            "valid_range": "0 < SpO2 <= 100; non-finite excluded",
            "gaps": ">2 s gap breaks contiguous valid series; each EDF segment processed independently",
            "denominator_primary": "TST hours (same as AHI)",
        },
    }
    (OUT / "auto_odi_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n", json.dumps(summary, indent=2))

    pf_path = ROOT / "features" / "patient_features.csv"
    pf = pd.read_csv(pf_path)
    add_cols = ["patient_id", "n_auto_desat3", "odi3_auto_tst", "odi3_auto_recording", "odi3_auto_validhours",
                "spo2_mean", "spo2_sd", "spo2_min", "spo2_p5", "spo2_p1", "t90_pct", "t85_pct",
                "mean_desat_depth", "mean_desat_duration", "valid_fraction"]
    pf = pf.drop(columns=[c for c in add_cols if c in pf.columns and c != "patient_id"], errors="ignore")
    pf = pf.merge(auto[add_cols], on="patient_id", how="left")
    pf.to_csv(pf_path, index=False)
    print("merged auto ODI columns into", pf_path, "shape", pf.shape)


if __name__ == "__main__":
    main()
