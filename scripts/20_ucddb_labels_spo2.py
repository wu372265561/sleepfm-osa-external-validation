#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""UCDDB labels, sleep staging, official AHI and automatic ODI3 (external validation).

UCDDB: 25 subjects; one .rec file per subject is actually EDF. Official PSG AHI is
in SubjectDetails.xls. TST used for ODI is the sum of N1-4/REM-equivalent R&K
stages (stage codes 1=REM,2=Stage1,3=Stage2,4=Stage3,5=Stage4) * 30 s.
Automatic ODI3 is the same frozen algorithm as primary script 09 applied to
SpO2 decimated to 1 Hz (from the 8-Hz UCDDB SpO2 channel).
"""
import json
import sys
from collections import Counter, deque
from pathlib import Path
import os
import re

# use dependencies installed from requirements.txt
import numpy as np
import pandas as pd
import pyedflib
import xlrd

ROOT = Path(__file__).resolve().parents[1]
IPO = ROOT / "external" / "ucddb_2026"
DATA = IPO / "data"; DATA.mkdir(parents=True, exist_ok=True)
SRC = Path(os.environ.get("UCDDB_ROOT", str(Path(__file__).resolve().parents[1] / "data_raw" / "UCDDB"))).resolve()
BASELINE_WINDOW_S = 40.0; BASELINE_TOP_K = 4; DROP_PCT = 3.0; RECOVERY_GAP_PCT = 1.5
SLEEP_STAGES = {1, 2, 3, 4, 5}


def analyse_chunk(t, x):
    if len(x) == 0: return []
    events = []; state = False; basal = 0.0; onset = 0; nadir = 0.0; recent = deque()
    for i in range(len(x)):
        ti, vi = float(t[i]), float(x[i]); recent.append((ti, vi))
        while recent and recent[0][0] < ti - BASELINE_WINDOW_S: recent.popleft()
        vals = [p[1] for p in recent]
        top = np.sort(vals)[-BASELINE_TOP_K:].mean() if len(vals) >= BASELINE_TOP_K else float(np.mean(vals))
        if not state:
            if vi <= top - DROP_PCT:
                state = True; basal = top; onset = i; nadir = vi
        else:
            nadir = min(nadir, vi)
            if vi >= basal - RECOVERY_GAP_PCT:
                events.append((float(t[onset]), ti - float(t[onset]), float(basal), float(nadir)))
                state = False
    return events


def analyse_1hz(x):
    x = np.asarray(x, dtype=float); valid = np.isfinite(x) & (x > 0) & (x <= 100)
    idx = np.flatnonzero(valid); xv = x[idx]
    out = {"events": [], "n_samples": len(x), "n_valid": int(len(idx)), "n_missing": int(len(x) - len(idx)), "valid_values": xv}
    if not len(idx): return out
    cuts = np.where(np.diff(idx.astype(float)) > 2.0)[0] + 1
    for tc, xc in zip(np.split(idx.astype(float), cuts), np.split(xv, cuts)):
        out["events"].extend(analyse_chunk(tc, xc))
    return out


def main():
    wb = xlrd.open_workbook(str(SRC / "SubjectDetails.xls")); sh = wb.sheet_by_index(0)
    hdr = [str(x).strip() for x in sh.row_values(0)]; details = {}
    for r in range(1, sh.nrows):
        d = dict(zip(hdr, sh.row_values(r))); details[str(d["Study Number"]).strip().lower()] = d
    rows = []; odi_rows = []; spo2_map = {}
    for q in sorted(SRC.glob("*.rec")):
        pid = q.stem.lower(); d = details[pid]
        # stage sequence; strip control characters, accept one integer per line
        stage_txt = (SRC / f"{pid}_stage.txt").read_text(errors="replace")
        stages = [int(x) for x in re.findall(r"(?m)^\s*([0-7])\s*$", stage_txt)]
        counts = Counter(stages)
        tst_s = sum(counts[s] for s in SLEEP_STAGES) * 30
        # respiratory-event audit from technician event sheet (not used for label)
        evtxt = (SRC / f"{pid}_respevt.txt").read_text(errors="replace")
        evtypes = Counter()
        for ln in evtxt.splitlines():
            m = re.match(r"^\s*\d{1,2}:\d{2}:\d{2}\s+(\S+)", ln)
            if m: evtypes[m.group(1)] += 1
        f = pyedflib.EdfReader(str(q)); labels = [f.getLabel(i).strip() for i in range(f.signals_in_file)]
        si = [i for i, x in enumerate(labels) if x == "SpO2"]; assert len(si) == 1, (pid, si)
        fs = float(f.getSampleFrequency(si[0])); sp = f.readSignal(si[0]).astype(np.float64); rec_s = float(f.file_duration); f.close()
        step = int(round(fs)); assert abs(fs - step) < 1e-6
        sp1 = sp[::step]; spo2_map[pid] = sp1.astype(np.float32)
        r = analyse_1hz(sp1); nvalid = len(r["valid_values"]); n = len(sp1); evs = r["events"]
        dur = [e[1] for e in evs]; dep = [e[2] - e[3] for e in evs]
        ahi = float(d["PSG AHI"])
        rows.append({
            "patient_id": pid, "study_number": str(d["Study Number"]).strip(), "sex": str(d["Gender"]).strip(),
            "sex_male": int(str(d["Gender"]).strip().upper() == "M"), "age_years": float(d["Age"]), "bmi": float(d["BMI"]),
            "ahi": ahi, "ahi_log": float(np.log(ahi)), "severe30": int(ahi >= 30), "severe15": int(ahi >= 15),
            "tst_s": int(tst_s), "tst_h": tst_s / 3600.0, "recording_s": rec_s,
            "stage_counts": dict(counts), "n_resp_event_rows": sum(evtypes.values()),
            "resp_event_types": dict(evtypes), "event_count_over_tst": sum(evtypes.values()) / (tst_s / 3600.0),
            "official_ahi_rounded": ahi,
        })
        odi_rows.append({
            "patient_id": pid, "spo2_native_hz": fs, "n_samples_spo2_1hz": n, "n_valid_spo2": nvalid,
            "valid_fraction": nvalid / n if n else np.nan, "n_auto_desat3": len(evs),
            "odi3_auto_tst": len(evs) / (tst_s / 3600.0) if tst_s > 0 else np.nan,
            "odi3_auto_recording": len(evs) / (rec_s / 3600.0) if rec_s > 0 else np.nan,
            "spo2_mean": float(r["valid_values"].mean()) if nvalid else np.nan,
            "spo2_sd": float(r["valid_values"].std()) if nvalid else np.nan,
            "spo2_min": float(r["valid_values"].min()) if nvalid else np.nan,
            "spo2_p5": float(np.percentile(r["valid_values"], 5)) if nvalid else np.nan,
            "spo2_p1": float(np.percentile(r["valid_values"], 1)) if nvalid else np.nan,
            "t90_pct": float(100.0 * (r["valid_values"] < 90).mean()) if nvalid else np.nan,
            "mean_desat_depth": float(np.mean(dep)) if dep else np.nan,
            "mean_desat_duration": float(np.mean(dur)) if dur else np.nan,
        })
    df = pd.DataFrame(rows).merge(pd.DataFrame(odi_rows), on="patient_id", how="left").sort_values("patient_id")
    df.to_csv(DATA / "ucddb_labels_features.csv", index=False)
    np.savez_compressed(DATA / "ucddb_spo2_1hz.npz", **spo2_map)
    print("n", len(df), "AHI median", df.ahi.median(), "range", df.ahi.min(), df.ahi.max(), "severe30", int(df.severe30.sum()), "severe15", int(df.severe15.sum()))
    print("tst_h median", df.tst_h.median(), "range", df.tst_h.min(), df.tst_h.max())
    print("valid_fraction", df.valid_fraction.describe().round(3).to_dict())
    print("ODI", df.odi3_auto_tst.describe().round(2).to_dict())
    print("events vs official corr", df[["event_count_over_tst", "ahi"]].corr().iloc[0, 1].round(3), "MAE", (df.event_count_over_tst - df.ahi).abs().mean().round(2))
    print("total technician event rows:", int(df.n_resp_event_rows.sum()))


if __name__ == "__main__":
    main()
