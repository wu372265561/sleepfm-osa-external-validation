"""Build the frozen patient-level label / phenotype table for Study A.

Primary label:
  AHI = (all respiratory apnoea events + hypopnoea events) / total sleep time (h)
  sleep time from the clinical UserStaging hypnogram (Wake excluded), clipped to
  the actual EDF recording duration.
  severe OSA = AHI >= 30 events/h (secondary binary target).

Also extracts pre-specified annotation-derived summary features (not used for
label): arousal index, oxygen-desaturation index, limb-movement index, snoring
index, sleep-stage fractions, gender.
"""
import csv
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
import os

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RML = Path(os.environ.get("PSG_AUDIO_V3_ROOT", str(Path(__file__).resolve().parents[1] / "data_raw" / "PSG-Audio" / "V3"))).resolve() / "APNEA_RML"


def local(e):
    return e.tag.split("}")[-1]


rows = []
skipped = []
for rml_path in sorted(RML.glob("*.rml")):
    pid = rml_path.stem
    root = ET.parse(rml_path).getroot()

    inv = pd.read_csv(DATA / "edf_inventory.csv")
    inv_p = inv[inv.patient_id == pid]
    total = float(inv_p.loc[inv_p.read_ok, "duration_s"].sum())
    complete = bool(inv_p.read_ok.all())
    # staging
    sds = [e for e in root.iter() if local(e) == "StagingData"]
    ub = None
    for sd in sds:
        for blk in sd:
            if local(blk) == "UserStaging":
                ub = blk
                break
    st = []
    if ub is not None:
        for c in ub:
            if local(c).endswith("Staging"):
                for e in c.iter():
                    if local(e) == "Stage":
                        st.append((float(e.attrib.get("Start", 0)), e.attrib.get("Type", "")))
    st.sort()
    # clip intervals to actual recording
    dur = defaultdict(float)
    for i, (s, typ) in enumerate(st):
        e = st[i + 1][0] if i + 1 < len(st) else total
        s2, e2 = max(0.0, s), min(total, e)
        dur[typ] += max(0.0, e2 - s2)
    tst = sum(dur[k] for k in ("NonREM1", "NonREM2", "NonREM3", "REM"))
    # events
    events = [e for e in root.iter() if local(e) == "Event"]
    ev_by_type = Counter(e.attrib.get("Type", "") for e in events)
    resp = [e for e in events if e.attrib.get("Family") == "Respiratory"]
    inrange = [e for e in resp if 0 <= float(e.attrib.get("Start", 0)) < total]
    ev_t = Counter(e.attrib.get("Type", "") for e in inrange)
    n_apnea = sum(ev_t.get(k, 0) for k in ("ObstructiveApnea", "CentralApnea", "MixedApnea"))
    n_hypo = ev_t.get("Hypopnea", 0)
    n_ahi = n_apnea + n_hypo
    tst_h = tst / 3600.0 if tst > 0 else np.nan
    ahi = n_ahi / tst_h if tst_h and tst_h > 0 else np.nan
    # demographics
    patient = [e for e in root.iter() if local(e) == "Patient"][0]
    gender = next((c.text.strip() for c in patient if local(c) == "Gender" and c.text), "")

    row = {
        "patient_id": pid,
        "include_primary": complete and np.isfinite(ahi) and tst > 0,
        "exclusion_reason": "" if complete else "corrupt/missing EDF segment(s)",
        "gender": gender,
        "n_segments_total": int(len(inv_p)),
        "n_segments_ok": int(inv_p.read_ok.sum()),
        "recording_s": total,
        "recording_h": total / 3600.0,
        "tst_s": tst,
        "tst_h": tst_h,
        "wake_s": dur.get("Wake", 0.0),
        "n1_s": dur.get("NonREM1", 0.0),
        "n2_s": dur.get("NonREM2", 0.0),
        "n3_s": dur.get("NonREM3", 0.0),
        "rem_s": dur.get("REM", 0.0),
        "not_scored_s": dur.get("NotScored", 0.0) + dur.get("QuietSleep", 0.0),
        "wake_frac_rec": dur.get("Wake", 0.0) / total if total else np.nan,
        "n1_frac_tst": dur.get("NonREM1", 0.0) / tst if tst > 0 else np.nan,
        "n2_frac_tst": dur.get("NonREM2", 0.0) / tst if tst > 0 else np.nan,
        "n3_frac_tst": dur.get("NonREM3", 0.0) / tst if tst > 0 else np.nan,
        "rem_frac_tst": dur.get("REM", 0.0) / tst if tst > 0 else np.nan,
        "n_user_stages": len(st),
        "stage_last_start_s": st[-1][0] if st else np.nan,
        "n_resp_events_total": len(resp),
        "n_resp_events_inrange": len(inrange),
        "n_resp_events_excluded_out_of_range": len(resp) - len(inrange),
        "n_obstructive": ev_t.get("ObstructiveApnea", 0),
        "n_central": ev_t.get("CentralApnea", 0),
        "n_mixed": ev_t.get("MixedApnea", 0),
        "n_hypopnea": n_hypo,
        "n_apnea": n_apnea,
        "n_ahi_events": n_ahi,
        "ahi": ahi,
        "ahi_log": float(np.log(ahi)) if ahi and ahi > 0 else np.nan,
        "ai": n_apnea / tst_h if tst_h and tst_h > 0 else np.nan,
        "hi": n_hypo / tst_h if tst_h and tst_h > 0 else np.nan,
        "obstructive_ahi": ev_t.get("ObstructiveApnea", 0) / tst_h if tst_h and tst_h > 0 else np.nan,
        "severe30": int(ahi >= 30) if np.isfinite(ahi) else np.nan,
        "severe15": int(ahi >= 15) if np.isfinite(ahi) else np.nan,
        "severity4": (0 if ahi < 5 else 1 if ahi < 15 else 2 if ahi < 30 else 3) if np.isfinite(ahi) else np.nan,
        "arousal_index": ev_by_type.get("Arousal", 0) / tst_h if tst_h and tst_h > 0 else np.nan,
        "desaturation_index": ev_by_type.get("RelativeDesaturation", 0) / tst_h if tst_h and tst_h > 0 else np.nan,
        "limb_index": ev_by_type.get("LegMovement", 0) / tst_h if tst_h and tst_h > 0 else np.nan,
        "snore_index": ev_by_type.get("Snore", 0) / tst_h if tst_h and tst_h > 0 else np.nan,
        "desat_count": ev_by_type.get("RelativeDesaturation", 0),
        "arousal_count": ev_by_type.get("Arousal", 0),
        "leg_count": ev_by_type.get("LegMovement", 0),
        "snore_count": ev_by_type.get("Snore", 0),
    }
    rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(DATA / "labels_final.csv", index=False)
prim = df[df.include_primary].copy()
summary = {
    "n_all": int(len(df)),
    "n_primary_included": int(len(prim)),
    "excluded": df.loc[~df.include_primary, "patient_id"].tolist(),
    "tst_h_primary_describe": prim.tst_h.describe().round(2).to_dict(),
    "recording_h_primary_describe": prim.recording_h.describe().round(2).to_dict(),
    "ahi_primary_describe": prim.ahi.describe().round(2).to_dict(),
    "ahi_quantiles": {str(q): round(float(prim.ahi.quantile(q)), 2) for q in [0, .05, .25, .5, .75, .95, 1]},
    "severity4_counts": prim.severity4.map({0: "normal(<5)", 1: "mild(5-15)", 2: "moderate(15-30)", 3: "severe(>=30)"}).value_counts().to_dict(),
    "severe30_counts": prim.severe30.value_counts().to_dict(),
    "severe15_counts": prim.severe15.value_counts().to_dict(),
    "excluded_out_of_range_resp_events_all": int(df.n_resp_events_excluded_out_of_range.sum()),
    "excluded_out_of_range_resp_events_primary": int(prim.n_resp_events_excluded_out_of_range.sum()),
    "n_patients_with_out_of_range_events_primary": int((prim.n_resp_events_excluded_out_of_range > 0).sum()),
    "gender_counts_primary": prim.gender.value_counts().to_dict(),
    "n_hi_eq0": int((prim.n_hypopnea == 0).sum()),
    "max_ahi_rows": prim.nlargest(3, "ahi")[["patient_id", "ahi", "tst_h", "n_ahi_events"]].to_dict("records"),
}
(DATA / "labels_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
print("\nGender mapping check:")
print(prim.groupby("gender")[["ahi", "severe30", "severe15"]].mean(), prim.gender.value_counts())
