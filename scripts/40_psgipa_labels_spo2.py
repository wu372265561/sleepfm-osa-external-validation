#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PSG-IPA (5 subjects x 12 scorers): scorer AHI distributions + ODI3.

For each subject-scorer manual Resp_events file, TST = sum of that scorer's
'N1/N2/N3/R' Sleep stage row durations; AHI = count of scorer's
Obstructive/Central/Mixed apnea, Hypopnea or Central hypopnea events / TST h.
(RERA and all non-respiratory annotations excluded.)  The same annotation file
contains both the stage rows and events.  This yields 60 AHI values (5 x12);
we use the within-subject median as the consensus descriptive label.
Automatic ODI3: original SaO2 at4 Hz decimated to1Hz then same frozen rule.
"""
import csv
import json
import re
import sys
from collections import Counter, deque
from pathlib import Path
import os

import numpy as np
import pandas as pd
import pyedflib

ROOT = Path(__file__).resolve().parents[1]
IPO = ROOT / "external" / "psgipa_2026"; DATA = IPO / "data"; DATA.mkdir(parents=True, exist_ok=True)
SRC = Path(os.environ.get("PSG_IPA_ROOT", str(Path(__file__).resolve().parents[1] / "data_raw" / "PSG-IPA"))).resolve()
EVENTS = {"Obstructive apnea", "Hypopnea", "Central apnea", "Mixed apnea", "Central hypopnea"}
SLEEP = {"N1", "N2", "N3", "R"}
BASELINE_WINDOW_S = 40.0; BASELINE_TOP_K = 4; DROP_PCT = 3.0; RECOVERY_GAP_PCT = 1.5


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
                events.append((float(t[onset]), ti - float(t[onset]), float(basal), float(nadir))); state = False
    return events


def analyse_1hz(x):
    x = np.asarray(x, dtype=float); valid = np.isfinite(x) & (x > 0) & (x <= 100)
    idx = np.flatnonzero(valid); xv = x[idx]; out = {"events": [], "n": len(x), "nvalid": int(len(idx)), "vals": xv}
    if not len(idx): return out
    cuts = np.where(np.diff(idx.astype(float)) > 2.0)[0] + 1
    for tc, xc in zip(np.split(idx.astype(float), cuts), np.split(xv, cuts)):
        out["events"].extend(analyse_chunk(tc, xc))
    return out


def main():
    asp = []
    for sub in range(1, 6):
        for sc in range(1, 13):
            p = SRC / f"Resp_events/Annotations/manual/SN{sub}_Respiration_manual_scorer{sc}.txt"
            lines = p.read_text(errors="replace").splitlines(); ev = 0; tst = 0.0; stages = Counter()
            for r in csv.reader(lines[1:]):
                if len(r) < 5: continue
                ann = r[4].strip(); dur = float(r[3]) if r[3].strip() else 0.0
                if ann in EVENTS: ev += 1
                if ann.startswith("Sleep stage "):
                    st = ann.replace("Sleep stage ", "").strip(); stages[st] += 1
                    if st in SLEEP: tst += dur
            asp.append({"patient_id": f"SN{sub}", "scorer": sc, "n_events": ev, "tst_h": tst / 3600.0,
                        "ahi": ev / (tst / 3600.0) if tst else np.nan, "stages": json.dumps(stages)})
    df = pd.DataFrame(asp).sort_values(["patient_id", "scorer"]); df.to_csv(DATA / "scorer_ahi_long.csv", index=False)
    summarize = []
    rows = []
    for sub in range(1, 6):
        pid = f"SN{sub}"; q = df[df.patient_id == pid].ahi
        # raw PSG/SpO2
        f = pyedflib.EdfReader(str(SRC / f"Resp_events/PSG/{pid}_Respiration.edf"))
        labels = [f.getLabel(i).strip() for i in range(f.signals_in_file)]
        si = [i for i, l in enumerate(labels) if l == "SaO2"]; assert len(si) == 1
        fs = float(f.getSampleFrequency(si[0])); sp = f.readSignal(si[0]).astype(float); dur = float(f.file_duration); f.close()
        step = int(round(fs)); sp1 = sp[::step]; r = analyse_1hz(sp1); evs = r["events"]; nv = r["nvalid"]
        rows.append({"patient_id": pid, "ahi_median": float(q.median()), "ahi_min": float(q.min()), "ahi_max": float(q.max()),
                     "ahi_range": float(q.max() - q.min()), "ahi_sd": float(q.std(ddof=1)), "ahi_cv": float(q.std(ddof=1) / q.mean()),
                     "severe30_median": int(q.median() >= 30), "scorers_severe30": int((q >= 30).sum()),
                     "odi3_auto_tst": len(evs) / (q.median() and (df[(df.patient_id == pid)].tst_h.median())) if False else np.nan,
                     "spo2_native_hz": fs, "valid_fraction": nv / len(sp1), "n_auto_desat3": len(evs)})
        rows[-1]["odi3_auto_tst"] = len(evs) / float(df[df.patient_id == pid].tst_h.median())
        summarize.append(rows[-1])
        np.savez_compressed(DATA / f"{pid}_spo2_1hz.npz", spo2=sp1.astype(np.float32))
    out = pd.DataFrame(rows); out.to_csv(DATA / "psgipa_summary.csv", index=False)
    print("scorer rows", len(df), "AHI values median/range", df.ahi.median(), df.ahi.min(), df.ahi.max())
    print(out[["patient_id","ahi_median","ahi_min","ahi_max","ahi_range","ahi_cv","scorers_severe30","odi3_auto_tst","valid_fraction"]].round(2).to_string(index=False))
    print("scorers severity agreement:", (out.scorers_severe30.isin([0,12])).sum(), "/5 subjects unanimous")
    print("within-subject AHI CV median", out.ahi_cv.median().round(3), "range", out.ahi_cv.min().round(3), out.ahi_cv.max().round(3))


if __name__ == "__main__":
    main()
