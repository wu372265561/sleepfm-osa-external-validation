#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DREAMS Apnea (n=12) labels from expert annotations + automatic ODI3.

Annual-data EDFs are non-compliant for pyedflib because of characters in the
header patient field; a minimal standard-EDF memmap reader is used instead.
Hypnogram is R&K sampled every 5 s: 5=Wake,4=REM,3=S1,2=S2,1=S3,0=S4,
negative=movement/unknown.  TST = epochs with code0-4 *5 s.  Respiratory events
are counted from the four sections of Visual_scoring1_excerptN.txt; only events
whose onset epoch is scored sleep are included in derived AHI.
"""
import json
import re
import sys
from collections import Counter, deque
from pathlib import Path
import os

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IPO = ROOT / "external" / "dreams_apnea_2026"
DATA = IPO / "data"; DATA.mkdir(parents=True, exist_ok=True)
SRC = Path(os.environ.get("DREAMS_APNEA_ROOT", str(Path(__file__).resolve().parents[1] / "data_raw" / "DREAMS" / "databases" / "DREAMS_Apnea"))).resolve()
BASELINE_WINDOW_S = 40.0; BASELINE_TOP_K = 4; DROP_PCT = 3.0; RECOVERY_GAP_PCT = 1.5


def read_edf(path):
    """Return labels, rates, physical_min/max, digital_min/max, spr, mmap data."""
    with open(path, "rb") as fh:
        hdr = fh.read(256)
        ns = int(hdr[252:256].decode("latin1").strip()); hb = int(hdr[184:192].decode("latin1").strip())
        fh.seek(0); b = fh.read(hb)
    def field(start, n, width):
        return [b[start + i * width:start + (i + 1) * width].decode("latin1").strip() for i in range(n)]
    labels = field(256, ns, 16)
    pos = 256 + ns * 16 + ns * 80
    dim = field(pos, ns, 8); pos += ns * 8
    pmin = np.array([float(x) for x in field(pos, ns, 8)]); pos += ns * 8
    pmax = np.array([float(x) for x in field(pos, ns, 8)]); pos += ns * 8
    dmin = np.array([float(x) for x in field(pos, ns, 8)]); pos += ns * 8
    dmax = np.array([float(x) for x in field(pos, ns, 8)]); pos += ns * 8
    pos += ns * 80
    spr = np.array([int(x) for x in field(pos, ns, 8)]); pos += ns * 8
    nrec = int(hdr[236:244].decode("latin1").strip()); dur = float(hdr[244:252].decode("latin1").strip())
    recbytes = int(spr.sum()) * 2
    assert path.stat().st_size == hb + nrec * recbytes, (path, path.stat().st_size, hb + nrec * recbytes)
    mm = np.memmap(path, dtype="<i2", mode="r", offset=hb, shape=(nrec, int(spr.sum())))
    rates = spr / dur
    return {"labels": labels, "rates": rates.tolist(), "pmin": pmin, "pmax": pmax, "dmin": dmin,
            "dmax": dmax, "spr": spr, "nrec": nrec, "dur": dur, "mm": mm, "path": path}


def read_channel(h, label):
    labels = h["labels"]; idxs = [i for i, l in enumerate(labels) if l == label]
    if len(idxs) != 1: raise KeyError((label, idxs, labels))
    i = idxs[0]; spr = h["spr"]; start = int(spr[:i].sum()); n = int(spr[i])
    raw = np.asarray(h["mm"][:, start:start + n]).reshape(-1).astype(np.float64)
    return h["pmin"][i] + (raw - h["dmin"][i]) * (h["pmax"][i] - h["pmin"][i]) / (h["dmax"][i] - h["dmin"][i])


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
    rows = []; odi_rows = []; spo2map = {}
    for n in range(1, 13):
        pid = f"dreams{n:02d}"
        hyn_lines = (SRC / f"Hypnogram_excerpt{n}.txt").read_text(errors="replace").splitlines()
        stages = []
        for l in hyn_lines[1:]:
            m = re.match(r"^\s*(-?\d+)", l)
            if m: stages.append(int(m.group(1)))
        stages = np.array(stages)
        tst_epochs = int(np.isin(stages, [0, 1, 2, 3, 4]).sum()); tst_s = tst_epochs * 5
        # parse scoring sections
        sections = {}; cur = None
        for ln in (SRC / f"Visual_scoring1_excerpt{n}.txt").read_text(errors="replace").splitlines():
            s = ln.strip()
            if not s: continue
            if s.startswith("["):
                cur = s.strip("[]"); sections[cur] = []
            elif cur is not None:
                parts = s.split()
                if len(parts) >= 2:
                    try: sections[cur].append((float(parts[0]), float(parts[1])))
                    except ValueError: pass
        # identify sections by substring
        cats = {}
        for sec, evs in sections.items():
            low = sec.lower()
            if "hypopnea" in low: cat = "hypopnea"
            elif "obstructive" in low: cat = "obstructive_apnea"
            elif "central" in low: cat = "central_apnea"
            elif "mixed" in low: cat = "mixed_apnea"
            else: cat = sec
            cats[cat] = cats.get(cat, 0) + len(evs)
        all_ev = sum(v for k, v in cats.items() if k in {"hypopnea", "obstructive_apnea", "central_apnea", "mixed_apnea"})
        # events whose onset falls in sleep epochs (0-4)
        sleep_ev = 0; total_filtered = 0
        for sec, evs in sections.items():
            low = sec.lower()
            if not any(x in low for x in ["hypopnea", "obstructive", "central", "mixed"]): continue
            for t0, dur in evs:
                total_filtered += 1
                ei = int(t0 // 5)
                if 0 <= ei < len(stages) and 0 <= stages[ei] <= 4: sleep_ev += 1
        h = read_edf(SRC / f"excerpt{n}.edf")
        spo2 = read_channel(h, "SAO2")
        fs = float(h["rates"][h["labels"].index("SAO2")]); step = int(round(fs)); assert abs(fs - step) < 1e-6
        spo2_1hz = spo2[::step]; spo2map[pid] = spo2_1hz.astype(np.float32)
        ro = analyse_1hz(spo2_1hz); evs = ro["events"]; nvalid = ro["nvalid"]; nsamp = ro["n"]; vals = ro["vals"]
        dep = [e[2] - e[3] for e in evs]; dur = [e[1] for e in evs]
        ahi_all = all_ev / (tst_s / 3600.0) if tst_s else np.nan
        ahi_sleep = sleep_ev / (tst_s / 3600.0) if tst_s else np.nan
        rows.append({
            "patient_id": pid, "subject_number": n, "n_hypn_epochs": len(stages), "tst_s": int(tst_s), "tst_h": tst_s / 3600.0,
            "recording_s": h["dur"] * h["nrec"],
            "n_events_all": all_ev, "n_events_sleep_onset": int(sleep_ev),
            "n_hypopnea": cats.get("hypopnea", 0), "n_obstructive": cats.get("obstructive_apnea", 0),
            "n_central": cats.get("central_apnea", 0), "n_mixed": cats.get("mixed_apnea", 0),
            "ahi_all_events": ahi_all, "ahi": ahi_sleep, "ahi_log": float(np.log(ahi_sleep)) if ahi_sleep > 0 else np.nan,
            "severe30": int(ahi_sleep >= 30), "severe15": int(ahi_sleep >= 15),
            "sleep_frac_of_hypn": tst_s / (len(stages) * 5),
            "stage_counts": dict(Counter(map(str, stages.tolist()))),
        })
        odi_rows.append({
            "patient_id": pid, "spo2_native_hz": fs, "n_samples_spo2_1hz": nsamp, "n_valid_spo2": nvalid,
            "valid_fraction": nvalid / nsamp, "n_auto_desat3": len(evs),
            "odi3_auto_tst": len(evs) / (tst_s / 3600.0) if tst_s else np.nan,
            "odi3_auto_recording": len(evs) / (h["dur"] * h["nrec"] / 3600.0),
            "spo2_mean": float(vals.mean()) if nvalid else np.nan, "spo2_sd": float(vals.std()) if nvalid else np.nan,
            "spo2_min": float(vals.min()) if nvalid else np.nan, "spo2_p5": float(np.percentile(vals, 5)) if nvalid else np.nan,
            "t90_pct": float(100 * (vals < 90).mean()) if nvalid else np.nan,
            "mean_desat_depth": float(np.mean(dep)) if dep else np.nan, "mean_desat_duration": float(np.mean(dur)) if dur else np.nan,
        })
    df = pd.DataFrame(rows).merge(pd.DataFrame(odi_rows), on="patient_id", how="left").sort_values("patient_id")
    df.to_csv(DATA / "dreams_labels_features.csv", index=False)
    np.savez_compressed(DATA / "dreams_spo2_1hz.npz", **spo2map)
    print("n", len(df), "TST median/range", df.tst_h.median(), df.tst_h.min(), df.tst_h.max())
    print("AHI all events median/range", df.ahi_all_events.median(), df.ahi_all_events.min(), df.ahi_all_events.max())
    print("AHI sleep-onset median/range", df.ahi.median(), df.ahi.min(), df.ahi.max(), "severe30", int(df.severe30.sum()), "severe15", int(df.severe15.sum()))
    print("event rows by subject", df[["patient_id","n_events_all","n_events_sleep_onset","ahi_all_events","ahi"]].round(2).to_string(index=False))
    print("valid frac", df.valid_fraction.describe().round(3).to_dict(), "ODI", df.odi3_auto_tst.describe().round(2).to_dict())
    print("stage code totals", Counter().update(v for s in df.stage_counts for v in [])) if False else None


if __name__ == "__main__":
    main()
