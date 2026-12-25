#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Official 100-subject iSLEEPS labels + automatic ODI3.

After the Figshare v2 mirror was obtained (record 29253068), the official
subject_description.xlsx was available.  Its rows are ordered:
  rows 1-10  SN1..SN10,
  rows 11-20 AN1..AN10 (CONFIRMED to correspond in order to release files
  SN11..SN20; internal EDF PatientCode values SN1..SN10 match the numeric
  suffixes of the AN names), rows 21-100 SN21..SN100.
We map by row order to SN001..SN100 (i.e. SN1..SN100) and use the official
AHI_1_B column as the primary iSLEEPS AHI label.  The earlier derived-AHI
analysis is retained separately for audit only.

Automatic ODI3 uses the primary definition exactly (SPO2 decimated to 1 Hz)
and the same frozen hysteresis rule.
"""
import json
import sys
from collections import Counter, deque
from pathlib import Path
import os

# use dependencies installed from requirements.txt
import numpy as np
import pandas as pd
import pyedflib
import openpyxl

ROOT = Path(__file__).resolve().parents[1]
IPO = ROOT / "external" / "isleeps_2026"
DATA = IPO / "data"; DATA.mkdir(parents=True, exist_ok=True)
SRC = Path(os.environ.get("ISLEEPS_ROOT", str(Path(__file__).resolve().parents[1] / "data_raw" / "iSLEEPS"))).resolve()

BASELINE_WINDOW_S = 40.0
BASELINE_TOP_K = 4
DROP_PCT = 3.0
RECOVERY_GAP_PCT = 1.5
AHI_EVENTS = {"hypopnea", "obstructive apnea", "central apnea", "mixed apnea"}
SLEEP_STAGES = {"N1", "N2", "N3", "REM"}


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
    x = np.asarray(x, dtype=float)
    valid = np.isfinite(x) & (x > 0) & (x <= 100)
    idx = np.flatnonzero(valid); xv = x[idx]
    out = {"events": [], "n_samples": len(x), "n_valid": int(len(idx)), "n_missing": int(len(x) - len(idx)), "valid_values": xv}
    if not len(idx): return out
    cuts = np.where(np.diff(idx.astype(float)) > 2.0)[0] + 1
    for tc, xc in zip(np.split(idx.astype(float), cuts), np.split(xv, cuts)):
        out["events"].extend(analyse_chunk(tc, xc))
    return out


def main():
    wb = openpyxl.load_workbook(SRC / "subject_description.xlsx", data_only=True, read_only=True)
    ws = wb.active; rows = list(ws.iter_rows(values_only=True)); wb.close()
    hdr = [str(x).strip() for x in rows[0]]; records = rows[1:]
    assert len(records) == 100, len(records)
    meta = pd.DataFrame(records, columns=rows[0])
    ahi_col = [c for c in meta.columns if "AHI" in str(c)][0]
    rows_out = []; odi_rows = []; spo2_map = {}
    for i, rec in enumerate(records, 1):
        pid = f"SN{i:02d}"
        wb = openpyxl.load_workbook(SRC / f"SN{i}.xlsx", data_only=True, read_only=True)
        sp = [r for r in wb["Sleep profile"].iter_rows(values_only=True) if len(r) > 1 and hasattr(r[0], "year") and r[1] is not None]
        stages = Counter(str(r[1]).strip().upper() for r in sp)
        tst_s = sum(v for k, v in stages.items() if k in SLEEP_STAGES) * 30
        flow = [r for r in wb["Flow Events"].iter_rows(values_only=True) if len(r) > 4 and hasattr(r[0], "year") and r[3] is not None and r[4] is not None]
        ev_sleep = [r for r in flow if str(r[3]).strip().lower() in AHI_EVENTS and str(r[4]).strip().upper() in SLEEP_STAGES]
        ev_all = [r for r in flow if str(r[3]).strip().lower() in AHI_EVENTS]
        wb.close()
        # official AHI: last relevant column exactly named AHI_1_B in this release
        official = pd.to_numeric(pd.Series([rec[list(meta.columns).index(ahi_col)]]), errors="coerce").iloc[0]
        age = pd.to_numeric(pd.Series([rec[list(meta.columns).index("Age_1.2")]]), errors="coerce").iloc[0]
        sexcode = pd.to_numeric(pd.Series([rec[list(meta.columns).index("sex")]]), errors="coerce").iloc[0]
        bmi = pd.to_numeric(pd.Series([rec[list(meta.columns).index("BMI2.g.1")]]), errors="coerce").iloc[0]

        f = pyedflib.EdfReader(str(SRC / f"SN{i}.edf")); labels = [f.getLabel(j).strip() for j in range(f.signals_in_file)]
        si = [j for j, x in enumerate(labels) if x == "SPO2"]; assert len(si) == 1, (pid, si)
        fs = float(f.getSampleFrequency(si[0])); spo2_native = f.readSignal(si[0]).astype(np.float64); rec_s = float(f.file_duration); f.close()
        step = int(round(fs)); assert abs(fs - step) < 1e-6
        spo2_1hz = spo2_native[::step]; spo2_map[pid] = spo2_1hz.astype(np.float32)
        r = analyse_1hz(spo2_1hz); nvalid = len(r["valid_values"]); n = len(spo2_1hz); evs = r["events"]
        dur = [e[1] for e in evs]; dep = [e[2] - e[3] for e in evs]
        ahi = float(official)
        rows_out.append({
            "patient_id": pid, "subject_number": i, "source_name": str(rec[0]).strip(),
            "age_years": age, "sex_code": sexcode, "sex_male": int(sexcode == 1) if pd.notna(sexcode) else np.nan,
            "bmi": bmi, "ahi_official": ahi,
            "ahi": ahi,  # primary external label after obtaining official metadata
            "ahi_log": float(np.log(ahi)) if np.isfinite(ahi) and ahi > 0 else np.nan,
            "severe30": int(ahi >= 30) if np.isfinite(ahi) else np.nan,
            "severe15": int(ahi >= 15) if np.isfinite(ahi) else np.nan,
            "ahi_derived_sleep": len(ev_sleep) / (tst_s / 3600.0) if tst_s > 0 else np.nan,
            "ahi_derived_allstages": len(ev_all) / (tst_s / 3600.0) if tst_s > 0 else np.nan,
            "n_ahi_events_sleep": len(ev_sleep), "n_ahi_events_all_stages": len(ev_all),
            "tst_s": int(tst_s), "tst_h": tst_s / 3600.0, "recording_s": rec_s,
            "wake_frac_rec": stages.get("WAKE", 0) * 30 / rec_s if rec_s else np.nan,
            "n1_frac_tst": stages.get("N1", 0) * 30 / tst_s if tst_s else np.nan,
            "n2_frac_tst": stages.get("N2", 0) * 30 / tst_s if tst_s else np.nan,
            "n3_frac_tst": stages.get("N3", 0) * 30 / tst_s if tst_s else np.nan,
            "rem_frac_tst": stages.get("REM", 0) * 30 / tst_s if tst_s else np.nan,
        })
        odi_rows.append({
            "patient_id": pid, "spo2_native_hz": fs, "n_samples_spo2_1hz": n,
            "n_valid_spo2": nvalid, "valid_fraction": nvalid / n if n else np.nan,
            "n_auto_desat3": len(evs), "odi3_auto_tst": len(evs) / (tst_s / 3600.0) if tst_s > 0 else np.nan,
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
    df = pd.DataFrame(rows_out).merge(pd.DataFrame(odi_rows), on="patient_id", how="left")
    df.to_csv(DATA / "isleeps_full100_official_labels_features.csv", index=False)
    np.savez_compressed(DATA / "isleeps_spo2_1hz_full100.npz", **spo2_map)
    # Agreement audit with derived labels where the earlier 40-subject table exists
    old = pd.read_csv(DATA / "isleeps_labels_features.csv")[["patient_id", "ahi", "ahi_all_stages"]].rename(columns={"ahi": "derived_sleep40", "ahi_all_stages": "derived_all40"})
    cmp = df[["patient_id", "ahi", "severe30"]].merge(old, on="patient_id", how="inner")
    cmp.to_csv(DATA / "official_vs_derived_ahi_first40.csv", index=False)
    print("n", len(df), "official AHI median(IQR)", df.ahi.median(), df.ahi.quantile(.25), df.ahi.quantile(.75), "range", df.ahi.min(), df.ahi.max())
    print("severe30", int(df.severe30.sum()), "severe15", int(df.severe15.sum()), "AHI=0", df.loc[df.ahi == 0, "patient_id"].tolist())
    print("valid_fraction<0.5", df.loc[df.valid_fraction < 0.5, ["patient_id", "valid_fraction"]].to_dict("records"))
    print("age/BMI missing", df.age_years.isna().sum(), df.bmi.isna().sum(), "sex", df.sex_code.value_counts(dropna=False).to_dict())
    print("ODI summary", df.odi3_auto_tst.describe().round(2).to_dict())
    print("official vs derived first40: corr", cmp[["ahi", "derived_sleep40", "derived_all40"]].corr().round(3).to_dict(), "MAE sleep/all", (cmp.ahi-cmp.derived_sleep40).abs().mean(), (cmp.ahi-cmp.derived_all40).abs().mean())
    print("severe agreement derived_sleep40 vs official:", (cmp.severe30 == (cmp.derived_sleep40 >= 30)).mean())


if __name__ == "__main__":
    main()
