"""Audit PSG-Audio EDF segments and RML annotations; build draft labels.

Outputs (written next to this script's data dir):
  edf_inventory.csv     one row per EDF segment (header-only read, no signals)
  rml_audit.csv         one row per patient: event counts, staging summary, AHI candidates
  audit_summary.json    machine-readable summary used for the protocol
"""
import csv
import glob
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(os.environ.get("SLEEPFM_ROOT", str(Path(__file__).resolve().parents[1].parent / "SleepFM"))).resolve()
sys.path.insert(0, str(REPO / ".deps"))
import numpy as np
import pyedflib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compat"))
from psgaudio_to_hdf5 import resolve_channels  # reuse verified mapping

DATA = Path(os.environ.get("PSG_AUDIO_V3_ROOT", str(Path(__file__).resolve().parents[1] / "data_raw" / "PSG-Audio" / "V3"))).resolve()
OUT = Path(__file__).resolve().parents[1] / "data"
OUT.mkdir(parents=True, exist_ok=True)

PAT_RE = re.compile(r"^(\d{8}-\d{6})\[(\d+)\]\.edf$", re.I)


def local(tag):
    return tag.split("}")[-1]


def audit_edf():
    rows = []
    edf_root = DATA / "APNEA_EDF"
    t0 = time.time()
    folders = sorted([p for p in edf_root.iterdir() if p.is_dir()])
    for fi, folder in enumerate(folders):
        pid = folder.name
        files = sorted(folder.glob("*.edf"), key=lambda p: int(PAT_RE.search(p.name).group(2)))
        if not files:
            rows.append(dict(patient_id=pid, segment=None, edf_file="", size_bytes=0, read_ok=False,
                             error="no EDF files", duration_s=None, n_signals=None, channels_ok=False))
            continue
        for f in files:
            m = PAT_RE.search(f.name)
            seg = int(m.group(2)) if m else -1
            rec = dict(patient_id=pid, segment=seg, edf_file=f.name, path=str(f),
                       size_bytes=f.stat().st_size, read_ok=False, duration_s=None,
                       n_signals=None, sfreq_set="", channels_ok=False, error="")
            try:
                r = pyedflib.EdfReader(str(f))
                try:
                    rec["duration_s"] = float(r.file_duration)
                    rec["n_signals"] = int(r.signals_in_file)
                    rates = sorted(set(round(float(r.getSampleFrequency(i)), 3) for i in range(r.signals_in_file)))
                    rec["sfreq_set"] = ";".join(f"{x:g}" for x in rates)
                    labels = [r.getLabel(i) for i in range(r.signals_in_file)]
                    try:
                        chosen = resolve_channels(labels)
                        rec["channels_ok"] = len(chosen) == 16
                    except Exception as ce:  # channel names differ / missing
                        rec["error"] = f"channel_map:{ce}"
                    rec["read_ok"] = bool(rec["duration_s"] and rec["duration_s"] > 0 and rec["channels_ok"])
                finally:
                    r.close()
            except Exception as e:
                rec["error"] = f"{type(e).__name__}:{str(e)[:180]}"
            rows.append(rec)
            if (len(rows) % 100) == 0:
                print(f"  EDF headers read: {len(rows)}  elapsed={time.time()-t0:.1f}s", flush=True)
    with open(OUT / "edf_inventory.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"EDF inventory rows={len(rows)} elapsed={time.time()-t0:.1f}s")
    return rows


def audit_rml(edf_rows):
    dur_by_pid = defaultdict(float)
    nseg_by_pid = defaultdict(int)
    bad_by_pid = defaultdict(list)
    for r in edf_rows:
        dur_by_pid[r["patient_id"]] += float(r["duration_s"] or 0)
        if r["read_ok"]:
            nseg_by_pid[r["patient_id"]] += 1
        else:
            bad_by_pid[r["patient_id"]].append(r["edf_file"])
    rows = []
    stage_types = Counter()
    all_event_types = Counter()
    for p in sorted((DATA / "APNEA_RML").glob("*.rml")):
        pid = p.stem
        rec = dict(patient_id=pid, rml_file=p.name, rml_bytes=p.stat().st_size)
        try:
            root = ET.parse(p).getroot()
            # ---------------- events: ScoringData/Events/Event
            events = [e for e in root.iter() if local(e.tag) == "Event"]
            fam = Counter(e.attrib.get("Family", "") for e in events)
            for e in events:
                all_event_types[(e.attrib.get("Family", ""), e.attrib.get("Type", ""))] += 1
            resp = [e for e in events if e.attrib.get("Family") == "Respiratory"]
            tc = Counter(e.attrib.get("Type", "") for e in resp)
            for k, v in tc.items():
                rec[f"ev_{k}"] = v
            rec["n_resp_events"] = len(resp)
            rec["n_apnea"] = sum(tc.get(k, 0) for k in ["ObstructiveApnea", "CentralApnea", "MixedApnea"])
            rec["n_hypopnea"] = tc.get("Hypopnea", 0)
            rec["n_ahi_events"] = rec["n_apnea"] + rec["n_hypopnea"]
            rec["other_resp_events"] = rec["n_resp_events"] - rec["n_ahi_events"]
            rec["event_max_start_s"] = max([float(e.attrib.get("Start", 0)) for e in resp], default=0.0)
            rec["event_min_start_s"] = min([float(e.attrib.get("Start", 0)) for e in resp], default=0.0)
            # duplicate check on respiratory events (exact tuple)
            sig = Counter((e.attrib.get("Type"), e.attrib.get("Start"), e.attrib.get("Duration")) for e in resp)
            rec["resp_duplicate_tuples"] = sum(v - 1 for v in sig.values() if v > 1)
            # all events out of range
            rec["all_event_max_start_s"] = max([float(e.attrib.get("Start", 0)) for e in events], default=0.0)

            # ---------------- staging: ScoringData/StagingData/*/UserStaging
            sds = [e for e in root.iter() if local(e.tag) == "StagingData"]
            rec["n_stagingdata"] = len(sds)
            rec["staging_displays"] = "|".join(sorted(set(sd.attrib.get("StagingDisplay", "") for sd in sds)))
            user_blocks = []
            for sd in sds:
                for blk in sd:
                    if local(blk.tag) == "UserStaging":
                        user_blocks.append(blk)
            rec["n_userstaging_blocks"] = len(user_blocks)
            if user_blocks:
                ub = user_blocks[0]
                childs = [c for c in ub if local(c.tag).endswith("Staging")]
                rec["user_staging_child"] = "|".join(local(c.tag) for c in childs)
                st = []
                for c in childs:
                    for e in c.iter():
                        if local(e.tag) == "Stage":
                            st.append((float(e.attrib.get("Start", 0)), e.attrib.get("Type", "")))
                # choose the AASM staging child if multiple
                st.sort(key=lambda x: x[0])
                rec["n_user_stages"] = len(st)
                rec["user_stage_first_s"] = st[0][0] if st else None
                rec["user_stage_last_s"] = st[-1][0] if st else None
                for _, typ in st:
                    stage_types[typ] += 1
                # durations: from each transition to next transition; final to total recording duration
                total_d = dur_by_pid.get(pid, 0.0)
                end = total_d if total_d > 0 else (st[-1][0] if st else 0.0)
                d = defaultdict(float)
                for i, (s, typ) in enumerate(st):
                    e = st[i + 1][0] if i + 1 < len(st) else end
                    d[typ] += max(0.0, e - s)
                sleep_types = ["NonREM1", "NonREM2", "NonREM3", "REM"]
                rec["tst_s"] = sum(d[k] for k in sleep_types)
                rec["recording_s"] = total_d
                for k in ["Wake", "NonREM1", "NonREM2", "NonREM3", "REM", "NotScored", "QuietSleep"]:
                    rec[f"stage_s_{k}"] = round(d.get(k, 0.0), 1)
                if total_d > 0 and st:
                    rec["stage_covers_fraction"] = round((st[-1][0]) / total_d, 4)
                    rec["last_interval_s"] = round(total_d - st[-1][0], 1)
                # AHI = (apneas + hypopneas) / hours of sleep, using UserStaging TST
                if rec["tst_s"] > 0:
                    rec["ahi"] = rec["n_ahi_events"] / (rec["tst_s"] / 3600.0)
                    rec["ai"] = rec["n_apnea"] / (rec["tst_s"] / 3600.0)
                    rec["hi"] = rec["n_hypopnea"] / (rec["tst_s"] / 3600.0)
                    # if not scored events were significant, also recording-time based index for sensitivity
                    rec["events_per_rec_hour"] = rec["n_ahi_events"] / (total_d / 3600.0) if total_d > 0 else np.nan
                else:
                    rec["ahi"] = rec["ai"] = rec["hi"] = rec["events_per_rec_hour"] = np.nan
            else:
                rec["n_user_stages"] = 0
                rec["tst_s"] = 0.0
                rec["ahi"] = rec["ai"] = rec["hi"] = np.nan
            rec["n_segments_ok"] = nseg_by_pid[pid]
            rec["n_segments_total"] = nseg_by_pid[pid] + len(bad_by_pid[pid])
            rec["bad_edf_files"] = "|".join(bad_by_pid[pid])
            rec["parse_ok"] = True
        except Exception as e:
            rec["parse_ok"] = False
            rec["error"] = f"{type(e).__name__}:{str(e)[:200]}"
        rows.append(rec)
    keys = sorted(set().union(*[set(r.keys()) for r in rows]))
    with open(OUT / "rml_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    print("RML rows", len(rows), "stage types", dict(stage_types))
    print("top event types:", all_event_types.most_common(15))
    return rows


def main():
    t0 = time.time()
    edf_rows = audit_edf()
    rml_rows = audit_rml(edf_rows)
    # summary
    df = [r for r in rml_rows if r.get("parse_ok")]
    ahi = np.array([r["ahi"] for r in df if isinstance(r.get("ahi"), (int, float)) and np.isfinite(r["ahi"])])
    from collections import Counter as C
    def sev(x):
        if x < 5: return "normal"
        if x < 15: return "mild"
        if x < 30: return "moderate"
        return "severe"
    sev_c = C(sev(x) for x in ahi)
    # usable: valid TST>0 and all EDF segments readable (so complete night embeddings)
    complete_ids = [r["patient_id"] for r in df if r["n_segments_ok"] == r["n_segments_total"] and r["tst_s"] > 0]
    summary = {
        "n_patients_rml": len(rml_rows),
        "n_patients_parse_ok": len(df),
        "n_edf_rows": len(edf_rows),
        "n_edf_read_ok": sum(1 for r in edf_rows if r["read_ok"]),
        "bad_edf": [r for r in edf_rows if not r["read_ok"]],
        "n_segments_per_patient": dict(C(r["n_segments_ok"] for r in df)),
        "n_patients_with_all_segments_ok": len(complete_ids),
        "n_with_ahi": int(len(ahi)),
        "ahi_describe": {k: float(v) for k, v in zip(["min","p25","median","p75","max","mean","std"], [ahi.min(), *np.percentile(ahi,[25,50,75]), ahi.max(), ahi.mean(), ahi.std()])} if len(ahi) else {},
        "severity_4class_counts": dict(sev_c),
        "severity_4class_pct": {k: round(100*v/len(ahi),1) for k,v in sev_c.items()} if len(ahi) else {},
        "n_ahi_lt5": int((ahi<5).sum()), "n_ahi_5_15": int(((ahi>=5)&(ahi<15)).sum()),
        "n_ahi_15_30": int(((ahi>=15)&(ahi<30)).sum()), "n_ahi_ge30": int((ahi>=30).sum()),
        "n_ahi_ge15": int((ahi>=15).sum()),
        "n_ahi_ge15_complete": int(sum(1 for r in df if r["patient_id"] in complete_ids and np.isfinite(r.get("ahi", np.nan)) and r["ahi"]>=15)),
        "elapsed_s": time.time()-t0,
    }
    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
