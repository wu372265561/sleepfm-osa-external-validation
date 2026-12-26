# Data provenance and licences

This repository does **not** redistribute raw PSG signals or patient-level derived tables. Download each source under its own terms. The notes below record the provenance used in the manuscript; they do not replace the source repositories' licences.

## PSG-Audio (primary development cohort)

- Greek clinical PSG-Audio dataset; 287 enrolled, one corrupt EDF segment excluded, n=286.
- Descriptor/citation: Korompili G, Amfilochiou A, Kokkalas L, et al. PSG-Audio, a scored polysomnography dataset with simultaneous audio recordings for sleep apnea studies. *Sci Data*. 2021;8:197. doi:10.1038/s41597-021-00977-w.
- Raw layout expected by scripts 01–08: `data_raw/PSG-Audio/V3/APNEA_EDF/<patient_id>/*.edf` and `data_raw/PSG-Audio/V3/APNEA_RML/*.rml`.
- Sixteen physiological channels (five EEG, two EOG, one chin EMG, two leg EMG, one ECG, five respiratory); two 48-kHz audio channels not used for embeddings.
- Primary AHI derived from clinical `UserStaging` hypnogram and Respiratory events; severe OSA = AHI≥30.
- No age/BMI was available in the RML annotation used for the primary model.

## iSLEEPS (external cohort; raw-annotation-adjudicated primary AHI, n=99 evaluable)

- Public Zenodo v1 record: https://doi.org/10.5281/zenodo.14873844 (first 40 subjects).
- Complete 100-subject release was obtained from the public Figshare v2 mirror: https://doi.org/10.6084/m9.figshare.29253068.v2.
  - Figshare v2 contained 97 EDFs, 100 subject XLSX and `subject_description.xlsx`.
  - EDFs SN2, SN13 and SN17 were absent from Figshare and were taken from Zenodo v1 record 14873844.
  - All 198 real Figshare files and the three Zenodo EDFs matched published MD5 checks in the authors' download audit. `.DS_Store`/`~$SN*.xlsx` lock files were ignored.
- Pristine metadata: original Figshare `subject_description.xlsx` (MD5 `e336d886014f5e0173dea0228d932f78`); summary column `AHI_1_B` is retained only as legacy sensitivity. Source-data audit found it arithmetically incompatible with released raw annotations in21/100 workbooks (raw vs summary Spearman0.690, MAE7.00/h, severe discordance14/100). Primary reference is `flow_ahi_primary`: six apnea/hypopnea event types during N1/N2/N3/REM divided by same-workbook Sleep-profile TST. This is source-data adjudication, not new clinical scoring. See docs/V1.6_REFERENCE_ADJUDICATION_AND_CALIBRATION.md and scripts18–19. Rows ordered SN1–SN10, AN1–AN10, SN21–SN100; AN1–AN10 are confirmed to correspond in order to file names SN11–SN20 (confirmed 2026-12-26). Independent header check: EDF internal PatientCode values of files SN11–SN20 are SN1–SN10, matching the numeric suffixes of AN1–AN10. See [`ISLEEPS_METADATA_MAPPING_CONFIRMATION.md`](ISLEEPS_METADATA_MAPPING_CONFIRMATION.md).
- SN01 had an all-zero SpO₂ channel and was excluded, leaving n=99. Raw-primary AHI median22.18/h (range0–89.31);39/99 severe; two zeros. Legacy summary range0–81.6;37/99 severe.
- Fixed map: 15–17 channels per subject; official SleepFM preprocessing; 100 EDFs produced 9,504 chunks/570,240 tokens.
- Zenodo record licence: CC BY 4.0 per source record; retain attribution to the iSLEEPS authors.

## UCDDB (external cohort; n=25)

- St Vincent's University Hospital / University College Dublin Sleep Apnoea Database, version 1.0.0, PhysioNet: https://physionet.org/content/ucddb/1.0.0/.
- 25 `.rec` EDF-format files, `*_stage.txt` R&K stages, `*_respevt.txt` technician respiratory events, `SubjectDetails.xls` official PSG AHI.
- Official AHI median 16.0/h (range 2–91), 8/25 severe.
- TST from 30-s R&K stages (REM and NREM stages 1–4; stage codes 1–5 in source file), median 5.72 h. Technician event count/TST correlated r=0.997 (MAE 1.14/h) with official AHI—audit only.
- Channel map: Lefteye→EOG-L, RightEye→EOG-R, C3A2→C3-A2, C4A1→C4-A1; EMG→Chin plus Right/Left leg→Leg 1/2 in one subject only; ECG→ECG I; Flow→Airflow, ribcage→Effort THO, abdo→Abdomen, SpO2→SpO2, Sound/Soud→Snore, Pulse→PulseRate. 24 subjects 12 channels, one 14.
- 25 recordings → 2,068 chunks/124,080 tokens.

## DREAMS Apnea (exploratory stress test; n=12)

- DREAMS Databases and Assessment Algorithm, Zenodo: https://doi.org/10.5281/zenodo.2650142. **Licence: CC BY-NC-ND 3.0** (non-commercial, no derivatives). This repo does not redistribute raw DREAMS signals or row-level derived tables. Check licence before reuse.
- Files used: `databases/DREAMS_Apnea/excerpt1..12.edf`, `Hypnogram_excerpt*.txt`, `Visual_scoring1_excerpt*.txt`.
- EDF-like files are 200 Hz (2-s records; 400 samples/channel/record), 21–23 raw channels; `pyedflib` rejected the non-ASCII patient header, so `scripts/30_dreams_labels_spo2.py` reads EDF headers/data by the standard byte layout and checks file length against the record layout.
- R&K hypnogram every 5 s: 5=Wake, 4=REM, 3=S1, 2=S2, 1=S3, 0=S4; negative movement/unknown excluded. TST = stages 0–4×5 s (median 7.34 h).
- AHI was derived as expert central/obstructive/mixed apnoea or hypopnoea events with sleep-onset epoch / TST hours; RERA excluded. Derived AHI median 47.98/h (range 7.21–94.17), 8/12 severe. Without sleep-onset filtering median 50.11/h. This is not an independent clinical AHI summary.
- Fixed 17-channel map: BAS6 (Fp1, Cz, O1, Fp2, EOG-L, EOG-R); EMG3 (EMG1→Chin, EMG2→Leg 1, EMG3→Leg 2; mapped by release order because only EMG1–3 labels are supplied); EKG1 (ECG I); RESP7 (NAF1→Airflow, NAF2P/NAF2P-A1→Nasal Pressure, VTH→Effort THO, VAB→Abdomen, SAO2→SpO2, PHONO→Snore, PULSE/PULS→PulseRate). Optional O2-A1 was omitted from all for an identical channel set.
- 12 recordings → 1,244 chunks/74,640 tokens. Exploratory only; n=12.

## PSG-IPA (descriptive scorer robustness only; not an external-validation cohort)

- PSG-IPA: A PolySomnoGraphic Inter-scorer Performance Assessment database, version 1.0.0, PhysioNet: https://doi.org/10.13026/esx0-nw71; described licence CC BY 4.0. Citation: Alvarez-Estevez D. (2026).
- The full database contains 20 recordings across four scoring tasks (5 per task). We used **only the five Resp_events manual-scoring recordings**, each independently scored by 12 technologists.
- Per-scorer AHI = that scorer's obstructive/central/mixed apnoea, hypopnoea and central hypopnoea event count divided by that scorer's own TST (N1/N2/N3/R durations from the same manual file); RERA, arousals and limb movements excluded.
- Raw channels: 13 (EEG F4-M1, O2-M1, C4-M1 or Cz-M1; EOG E1-M2/E2-M2; EMG chin/LAT/RAT; ECG; Resp nasal/abdomen/chest; SaO2). Five recordings → 412 chunks/24,720 tokens.
- 60 annotation values are repeated scores of five patients; never treat them as 60 independent subjects.

## SleepFM model and preprocessing

- Original SleepFM code/weights are not included. Obtain from the official release. The study used `model_base/best.pt` with config and preprocessing code, no fine-tuning; predicted weights are subject to the upstream licence (study notes: CC BY-NC 4.0).
- The `compat/psgaudio_to_hdf5.py` helper is the project-specific PSG-Audio channel map; it is not official SleepFM code.

## What is intentionally omitted from this public repo

Raw EDF/rec/XLSX/data, model checkpoints, `.hdf5`, `.h5` embeddings, `.npz` feature arrays, row-level predictions and bootstrap draw files. The public `results/external_validation_summary.csv` and `results/metrics_summary.csv` are aggregate summary tables; figures show aggregate results. See the manuscript and supplementary material for full scientific reporting.
