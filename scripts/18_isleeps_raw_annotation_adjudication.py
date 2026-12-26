#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Adjudicate the iSLEEPS reference AHI from released raw expert annotations.

Motivation
----------
The released subject_description.xlsx contains a summary column AHI_1_B, but
for many subjects it cannot be reproduced from the apnea/hypopnea rows in that
same subject's released workbook. In extreme cases the summary value implies
hundreds more events than exist in the raw Flow Events sheet. We therefore
treat the released raw annotations as the source data and recompute a
transparent reference AHI from Flow Events + the subject's own Sleep profile.

Adjudication rule (fixed here; no outcome/model performance is consulted)
-----------------------------------------------------------------------
Primary reference = all respiratory events labelled Hypopnea, Obstructive
Apnea, Central Apnea, Mixed Apnea, Central Hypopnea or Obstructive Hypopnea
whose event-level sleep stage is N1/N2/N3/REM, divided by TST from the same
workbook's 30-s Sleep profile (N1+N2+N3+REM epochs x 30 s). RERA and body
events are excluded, as are events labelled Wake or Artefact. This follows the
iSLEEPS data descriptor's definition of AHI as apnea/hypopnea events per hour
of total sleep time. Outputs also retain core-sleep and all-stage variants for
audit. Official AHI_1_B is retained only as a comparison/sensitivity label.

The original Figshare subject_description.xlsx (MD5 e336d886... ) is checked;
the script does not modify raw files.
"""
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.append(r"C:\ProgramData\anaconda3\Lib\site-packages")
import numpy as np
import pandas as pd
import openpyxl
from scipy.stats import spearmanr, pearsonr

ROOT = Path(__file__).resolve().parents[1]
IPO = ROOT / "external" / "isleeps_2026"
DATA = IPO / "data"
OUT = IPO / "results_reconciled"
OUT.mkdir(parents=True, exist_ok=True)
RAW = Path(os.environ.get("ISLEEPS_ROOT") or os.environ.get("ISLEEPS_RAW_DIR") or r"F:\PSG-Audio\公共数据集\01_OSA_AHI_PSG\iSLEEPS")

SEED = 20261225
NBOOT = 2000
SLEEP_STAGES = {"N1", "N2", "N3", "REM"}
CORE_EVENTS = {"Hypopnea", "Obstructive Apnea", "Central Apnea", "Mixed Apnea"}
HYPOPNEA_VARIANTS = {"Central Hypopnea", "Obstructive Hypopnea"}
AHI_EVENTS = CORE_EVENTS | HYPOPNEA_VARIANTS
EXCLUDED_EVENT_WORDS = {"RERA", "Body event"}
FIGSHARE_MD5 = "e336d886014f5e0173dea0228d932f78"


def md5(path: Path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    t0 = time.time()
    meta_path = RAW / "subject_description.xlsx"
    meta_md5 = md5(meta_path)
    wb = openpyxl.load_workbook(meta_path, data_only=True, read_only=True)
    ws = wb.active
    meta_rows = list(ws.iter_rows(values_only=True))
    wb.close()
    assert len(meta_rows) == 101, len(meta_rows)
    hdr = [str(x).strip() if x is not None else "" for x in meta_rows[0]]
    assert hdr[-1] == "AHI_1_B", hdr[-1]
    records = meta_rows[1:]

    # Verify the per-subject released workbooks against the Figshare manifest.
    rec = json.loads((RAW / "figshare_record_29253068.json").read_text(encoding="utf-8"))
    expected = {f["name"].lower(): f["supplied_md5"] for f in rec["files"] if f.get("name", "").endswith(".xlsx")}
    xlsx_md5_matches = 0
    rows = []
    event_names = Counter()
    for sn in range(1, 101):
        pid = f"SN{sn:02d}"
        meta_rec = records[sn - 1]
        source_name = str(meta_rec[0]).strip()
        official = float(meta_rec[-1])
        book = RAW / f"SN{sn}.xlsx"
        if expected.get(book.name.lower()) == md5(book):
            xlsx_md5_matches += 1
        wb = openpyxl.load_workbook(book, data_only=True, read_only=True)
        flow = []
        for r in wb["Flow Events"].iter_rows(min_row=9, values_only=True):
            if len(r) > 4 and r[3] is not None and r[4] is not None:
                flow.append((str(r[3]).strip(), str(r[4]).strip()))
        stages = []
        for r in wb["Sleep profile"].iter_rows(min_row=9, values_only=True):
            if len(r) > 1 and hasattr(r[0], "year") and r[1] is not None:
                stages.append(str(r[1]).strip().upper())
        wb.close()
        tst_epochs = sum(1 for x in stages if x in SLEEP_STAGES)
        tst_h = tst_epochs * 30.0 / 3600.0
        n_core_sleep = sum(1 for n, s in flow if n in CORE_EVENTS and s.upper() in SLEEP_STAGES)
        n_primary = sum(1 for n, s in flow if n in AHI_EVENTS and s.upper() in SLEEP_STAGES)
        n_ext_all = sum(1 for n, s in flow if n in AHI_EVENTS)
        for n, _ in flow:
            event_names[n] += 1
        ahi_primary = n_primary / tst_h if tst_h > 0 else np.nan
        ahi_core = n_core_sleep / tst_h if tst_h > 0 else np.nan
        ahi_all = n_ext_all / tst_h if tst_h > 0 else np.nan
        # AHI_1_B is reported to 1 decimal. Even its lower rounding bound
        # cannot demand more events than the workbook contains.
        implied = official * tst_h
        implied_low = (official - 0.05) * tst_h
        infeasible = bool(implied_low > n_ext_all + 1e-9)
        rows.append({
            "patient_id": pid, "source_name_at_release": source_name,
            "official_ahi_1_b": official, "tst_h": tst_h,
            "n_events_core_sleep": n_core_sleep,
            "n_events_primary_sleep": n_primary,
            "n_events_all_apnea_hypopnea_any_stage": n_ext_all,
            "flow_ahi_primary": ahi_primary, "flow_ahi_core_sleep": ahi_core,
            "flow_ahi_all_stages": ahi_all,
            "official_implied_events_at_tst": implied,
            "difference_primary_minus_official": ahi_primary - official,
            "abs_difference": abs(ahi_primary - official),
            "ratio_primary_over_official": ahi_primary / official if official > 0 else np.nan,
            "severe_official": int(official >= 30), "severe_primary": int(ahi_primary >= 30),
            "severe_discordant": int((official >= 30) != (ahi_primary >= 30)),
            "official_events_arithmetically_infeasible": int(infeasible),
        })

    df = pd.DataFrame(rows).sort_values("patient_id")
    df.to_csv(OUT / "isleeps_release_level_ahi_audit_all100.csv", index=False)
    yoff = df.official_ahi_1_b.to_numpy(float); yraw = df.flow_ahi_primary.to_numpy(float)
    diff = yraw - yoff
    summary = {
        "analysis": "iSLEEPS source-data reference-label adjudication; no prediction used",
        "raw_source": str(RAW), "official_metadata_md5": meta_md5,
        "expected_official_metadata_md5": FIGSHARE_MD5,
        "official_metadata_md5_matches_figshare": meta_md5 == FIGSHARE_MD5,
        "released_xlsx_files_matching_figshare_md5": xlsx_md5_matches,
        "n_subjects": int(len(df)), "seed_unused_here": SEED, "n_boot_unused_here": NBOOT,
        "event_names_observed": dict(event_names),
        "primary_event_names": sorted(AHI_EVENTS), "excluded_event_names_or_types": ["RERA", "Body event"],
        "sleep_stages": sorted(SLEEP_STAGES),
        "primary_reference": "flow_ahi_primary = six apnea/hypopnea event types during N1/N2/N3/REM divided by same-workbook Sleep-profile TST",
        "official_median": float(np.median(yoff)), "raw_primary_median": float(np.median(yraw)),
        "official_range": [float(yoff.min()), float(yoff.max())], "raw_primary_range": [float(yraw.min()), float(yraw.max())],
        "spearman": float(spearmanr(yraw, yoff).statistic), "pearson": float(pearsonr(yraw, yoff).statistic),
        "mae": float(np.mean(np.abs(diff))), "median_absolute_difference": float(np.median(np.abs(diff))),
        "abs_difference_gt_2": int((np.abs(diff) > 2).sum()), "abs_difference_gt_5": int((np.abs(diff) > 5).sum()),
        "abs_difference_gt_20": int((np.abs(diff) > 20).sum()),
        "severe_discordant_n": int(df.severe_discordant.sum()),
        "official_severe_n": int((yoff >= 30).sum()), "raw_primary_severe_n": int((yraw >= 30).sum()),
        "official_values_arithmetically_infeasible_n": int(df.official_events_arithmetically_infeasible.sum()),
        "infeasible_patient_ids": df.loc[df.official_events_arithmetically_infeasible == 1, "patient_id"].tolist(),
    }
    (OUT / "isleeps_release_level_ahi_audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(OUT / "isleeps_release_level_ahi_audit.log", "w", encoding="utf-8") as f:
        f.write(json.dumps(summary, indent=2, ensure_ascii=False))
        f.write("\n\nLargest discrepancies:\n")
        f.write(df.sort_values("abs_difference", ascending=False)[["patient_id", "official_ahi_1_b", "flow_ahi_primary", "n_events_primary_sleep", "tst_h", "abs_difference"]].head(15).round(3).to_string(index=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nLargest discrepancies:\n", df.sort_values("abs_difference", ascending=False)[["patient_id", "official_ahi_1_b", "flow_ahi_primary", "n_events_primary_sleep", "tst_h", "abs_difference"]].head(15).round(3).to_string(index=False))
    print("elapsed_s", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
