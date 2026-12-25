# iSLEEPS metadata AN→SN mapping — confirmed 2026-12-26

The `subject_description.xlsx` metadata rows named `AN1.edf`–`AN10.edf` correspond **in order** to release recordings `SN11.edf`–`SN20.edf`. The study team confirmed this mapping on 2026-12-26; it is no longer an assumption.

| Release EDF | Metadata trimmed name | EDF internal `PatientCode` |
|---|---|---:|
| SN11.edf | AN1.edf | SN1 |
| SN12.edf | AN2.edf | SN2 |
| SN13.edf | AN3.edf | SN3 |
| SN14.edf | AN4.edf | SN4 |
| SN15.edf | AN5.edf | SN5 |
| SN16.edf | AN6.edf | SN6 |
| SN17.edf | AN7.edf | SN7 |
| SN18.edf | AN8.edf | SN8 |
| SN19.edf | AN9.edf | SN9 |
| SN20.edf | AN10.edf | SN10 |

Rows 1–10 (`SN1`–`SN10`) and rows 21–100 (`SN21`–`SN100`) map directly by name. Across the full 100-file release every metadata row maps to exactly one release EDF.

## Corroborating evidence

- Reading `getPatientCode()` from all 100 EDF headers: files SN11–SN20 carry internal codes `SN1`–`SN10`, exactly matching the numeric suffixes of metadata names `AN1`–`AN10` in the same order. Files SN21–SN100 carry matching SN21–SN100 codes; SN3–SN10 carry matching codes (SN1–SN2 blank).
- All EDF `PatientName` fields are `X`; headers do not contain age/sex or other demographic identifiers. The confirmation therefore rests on the team statement plus the identifier suffix pattern and metadata row order, not on probabilistic linkage from demographics.
- No EDF is named `AN*` in the Figshare release (all 100 EDF names are SN1–SN100), which is why the second ten-row metadata block needs the explicit crosswalk above.
- Machine-readable identifier-only crosswalk: [`isleeps_metadata_crosswalk.csv`](isleeps_metadata_crosswalk.csv). Full study crosswalk with age/sex/BMI/AHI is kept in the authors' working archive and is available from the corresponding author subject to iSLEEPS CC BY 4.0 attribution. No model outputs or labels changed; only the documentation status changed from assumed to confirmed.
