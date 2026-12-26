# SleepFM OSA multi-cohort external validation

Public analysis code and aggregate results for the study:

> **Frozen SleepFM token-mean linear probes generalise inconsistently for continuous apnoea–hypopnoea index estimation: a multi-cohort validation against automatic ODI3**

This local working tree is the v1.2.0 release candidate accompanying manuscript v1.6. The public remote currently remains v1.1.0 until these local commits are pushed; v1.1.0 used the legacy iSLEEPS summary label described below. It contains portable analysis scripts for the PSG-Audio development cohort and external evaluation in iSLEEPS, UCDDB, DREAMS Apnea and PSG-IPA. **No raw participant PSG data, model weights, or patient-level derived tables are redistributed in this repository.**

## Main results at a glance

PSG-Audio (n=286; repeated 10×5 patient-level CV). These are **provisional apparent performance against the unverified UserStaging-derived reference**: independent clinical re-scoring was not possible, so the internal values are not established clinical AHI accuracy.

| Model | Spearman ρ | MAE, events/h | Severe-OSA AUROC |
|---|---:|---:|---:|
| SleepFM token mean | 0.766 ± 0.012 | 13.62 ± 0.33 | 0.872 ± 0.019 |
| Automatic ODI3 (post-hoc) | 0.872 ± 0.001 | 8.87 ± 0.03 | 0.951 ± 0.005 |

Locked external evaluation (heads fit once on PSG-Audio and applied unchanged; **auto-ODI3 was a post-hoc comparator and all external evaluations were exploratory**):

| Cohort | n | SleepFM ρ | SleepFM MAE | SleepFM AUROC | Auto-ODI3 ρ | Auto-ODI3 MAE | Auto-ODI3 AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| iSLEEPS (primary raw-annotation reference) | 99 | 0.267 | 16.02 | 0.775 | 0.796 | 24.38 | 0.891 |
| UCDDB | 25 | 0.459 | 11.85 | 0.662 | 0.833 | 14.56 | 0.963 |
| DREAMS Apnea (exploratory) | 12 | −0.028 | 26.80 | 0.875 | 0.825 | 12.13 | 0.875 |

- **iSLEEPS reference adjudication (v1.2.0):** the released summary `AHI_1_B` was arithmetically incompatible with released raw annotations in21/100 workbooks, so primary AHI was recomputed directly from Flow Events (six apnea/hypopnea types during N1/N2/N3/REM) divided by same-workbook TST. `AHI_1_B` is legacy sensitivity only; v1.1.0 and earlier reported its values. SN01 excluded because SpO₂ was all zero. See [`docs/V1.6_REFERENCE_ADJUDICATION_AND_CALIBRATION.md`](docs/V1.6_REFERENCE_ADJUDICATION_AND_CALIBRATION.md).
- **Pretraining independence:** published SleepFM pretraining sources were SSC, BioSerenity, MESA and MrOS; the evaluated cohorts are not among them. Local checkpoint SHA256 `ffc9fc10233ebc4d0aae71abce87070db51b8bac6e4b16a5c1b4401a5f73f799`. This is cohort-level verification against the published manifest, not private patient-ID inspection.
- **PSG-Audio staging remains unverified:** N3 zero in162/286, REM zero in101/286; sensitivity analyses are data-level only and do not replace clinical adjudication. All internal PSG-Audio numbers are therefore provisional.
- DREAMS AHI was derived from expert annotations/R&K hypnogram TST; n=12 is exploratory. PSG-IPA (5 patients×12 scorers) is descriptive scorer-robustness only.
- External ranking transported inconsistently. Under adjudicated labels Auto-ODI3 ranked higher on ρ/AUROC in all cohorts, while SleepFM had lower MAE in iSLEEPS/UCDDB. Auto-ODI3 had steep calibration slopes in all three cohorts; small-cohort calibration uncertainty was wide, especially DREAMS. Neither is ready to replace clinical PSG.

Detailed aggregate metrics: [`results/external_validation_summary.csv`](results/external_validation_summary.csv); primary PSG-Audio summaries: [`results/metrics_summary.csv`](results/metrics_summary.csv); figures: [`figures/`](figures/).

### v1.6 / release v1.2.0 additions

- **Source-data iSLEEPS adjudication:** scripts18–19; primary metrics `results/external_isleeps_primary_metrics.csv`, pointwise CI `external_isleeps_primary_bootstrap_ci.csv`, paired differences `external_isleeps_primary_paired_bootstrap_ci.csv`, comparison `external_isleeps_reference_label_comparison.csv`, audit summary `external_isleeps_primary_audit_summary.json`. No prediction was refitted and no row-level predictions are redistributed.
- **Calibration uncertainty:** script20; `results/external_calibration_uncertainty.csv`, `external_calibration_paired_differences.csv`, `external_calibration_uncertainty.log`. Brier/ECE10/slope pointwise95%CIs use2,000 patient-level resamples, seed20261225.
- **Staging sensitivity:** scripts16–17 and `results/staging_sensitivity*` remain unchanged; no independent clinical re-scoring was available or claimed.
- Historical v1.1.0 release remains at tag v1.1.0; its iSLEEPS primary metrics used the legacy summary that v1.2.0 adjudicated as unreliable. Earlier `results/external_isleeps_label_sensitivity*` and `docs/POST_REVIEW_SENSITIVITY.md` are retained as historical audit only.

## Repository layout

```text
scripts/                         analysis scripts (see workflow below)
compat/psgaudio_to_hdf5.py       project-specific PSG-Audio channel-mapping helper
results/                         aggregate result tables only (no patient-level rows)
figures/                         external-validation forest and calibration figures
docs/                            data provenance, environment and workflow notes
requirements.txt                 tested software versions
LICENSE                          MIT licence for this repository's code and aggregate outputs
```

The public repository deliberately does **not** contain HDF5/EDF/embeddings, raw SpO₂ arrays, feature matrices, patient-level prediction tables, bootstrap draws, model checkpoints or SleepFM source code. The untrimmed internal study folder is the authors' working archive. Some intermediate tables may contain row-level information from public datasets with differing licences, especially DREAMS Apnea; only aggregate results are redistributed here.

## Quick start

### 1. Software

Python 3.10 was used for the reported results. A new environment can start from:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

The tested environment used Python 3.10.20, numpy 2.2.6, pandas 2.3.3, scipy 1.15.3, scikit-learn 1.7.2, pyedflib 0.1.42, h5py 3.16.0, torch 2.11.0+cu128, torchvision 0.26.0+cu128, matplotlib 3.10.9, xlrd 2.0.2, loguru 0.8.0 and openpyxl. PyTorch CUDA wheels should be installed according to the local CUDA driver; CPU inference is supported by the scripts where device selection is automatic. Exact GPU model is not required for correctness.

### 2. SleepFM base model

This repository uses the official SleepFM base encoder and preprocessing code without fine-tuning. Install/clone the official SleepFM code and obtain the checkpoint used in the study (`model_base/best.pt` and `config.json`). Put it in a sibling directory named `SleepFM`, or set `SLEEPFM_ROOT` to its root. The code expects:

```text
$SLEEPFM_ROOT/sleepfm/
  checkpoints/model_base/{best.pt,config.json}
  configs/channel_groups.json
  models/models.py
  preprocessing/preprocessing.py
  utils.py
```

The scripts insert `$SLEEPFM_ROOT/sleepfm` into `sys.path`; an optional local `.deps` directory under `$SLEEPFM_ROOT` is also added if present. Model weights are **not** included here and remain subject to the official SleepFM licence (CC BY-NC 4.0 in the study notes).

### 3. Raw data

Download the public data from their original sources and place them under `data_raw/` using the defaults below, or set the corresponding environment variable. Raw data are **not** included.

| Cohort | Default path in repo | Environment override | Source |
|---|---|---|---|
| PSG-Audio | `data_raw/PSG-Audio/V3/APNEA_EDF/` and `data_raw/PSG-Audio/V3/APNEA_RML/` | `PSG_AUDIO_V3_ROOT` (directory containing `APNEA_EDF` and `APNEA_RML`) | ScienceDB; descriptor doi:10.1038/s41597-021-00977-w |
| iSLEEPS | `data_raw/iSLEEPS/` (100 `SN*.edf`, 100 `SN*.xlsx`, `subject_description.xlsx`) | `ISLEEPS_ROOT` | Zenodo v1 doi:10.5281/zenodo.14873844; complete release Figshare v2 doi:10.6084/m9.figshare.29253068.v2 |
| UCDDB | `data_raw/UCDDB/` | `UCDDB_ROOT` | PhysioNet https://physionet.org/content/ucddb/1.0.0/ |
| DREAMS Apnea | `data_raw/DREAMS/databases/DREAMS_Apnea/` | `DREAMS_APNEA_ROOT` | Zenodo doi:10.5281/zenodo.2650142; CC BY-NC-ND 3.0 |
| PSG-IPA | `data_raw/PSG-IPA/Resp_events/` and `data_raw/PSG-IPA/Resp_events/PSG/` | `PSG_IPA_ROOT` | PhysioNet doi:10.13026/esx0-nw71; CC BY 4.0 |

The iSLEEPS complete release is reconstructed from Figshare v2 EDFs/subject workbooks/`subject_description.xlsx` plus EDFs SN2, SN13 and SN17 from the Zenodo v1 record. See [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).

## Analysis workflow

All commands run from the repository root. Scripts write to directories relative to the repository root (e.g. `data/`, `hdf5/`, `embeddings/`, `features/`, `results/`, `external/`). Existing outputs are skipped by the conversion/extraction scripts, so they are resumable.

### Primary PSG-Audio development

```bash
python scripts/01_audit_inventory.py
python scripts/02_build_labels.py
python scripts/03_convert_all.py
python scripts/04_extract_all_embeddings.py
python scripts/05_build_features.py
python scripts/06_modeling.py
python scripts/08_extract_raw_spo2.py
python scripts/09_compute_auto_odi.py
python scripts/07_metrics_figures.py   # after predictions/auto-ODI are available
```

Expected raw inputs: EDF segments under `APNEA_EDF/<patient>/*.edf` and RML XML under `APNEA_RML/*.rml`. The primary scripts are configured for the PSG-Audio V3 layout. See [`docs/ENVIRONMENT_AND_WORKFLOW.md`](docs/ENVIRONMENT_AND_WORKFLOW.md) for details and the tested primary outputs.

### iSLEEPS official 100

```bash
python scripts/14_isleeps_full100_labels_spo2.py   # labels, metadata, automatic ODI3
python scripts/11_isleeps_build_hdf5.py            # all 100 EDFs → HDF5
python scripts/12_isleeps_extract_embeddings.py    # frozen SleepFM embeddings
python scripts/15_isleeps_full100_external_validation.py
```

The old derived-label 40-subject scripts (`10_...`, `13_...`) are intentionally not in the public repo; the earlier derived AHI analysis was superseded after official metadata became available.

### UCDDB (n=25)

```bash
python scripts/20_ucddb_labels_spo2.py
python scripts/21_ucddb_build_hdf5.py
python scripts/22_ucddb_extract_embeddings.py
python scripts/23_ucddb_external_validation.py
```

### DREAMS Apnea (n=12; exploratory)

```bash
python scripts/30_dreams_labels_spo2.py
python scripts/31_dreams_build_hdf5.py
python scripts/32_dreams_extract_embeddings.py
python scripts/33_dreams_external_validation.py
```

DREAMS files are read by a standards-based EDF byte reader because `pyedflib` rejects a non-ASCII patient-header field; file length/record layout is checked. Derived AHI is expert event count / R&K TST. Under CC BY-NC-ND 3.0, do not redistribute adapted raw DREAMS signals.

### PSG-IPA scorer robustness (descriptive only)

```bash
python scripts/40_psgipa_labels_spo2.py
python scripts/41_psgipa_build_hdf5.py
python scripts/42_psgipa_extract_embeddings.py
python scripts/43_psgipa_scorer_robustness.py
```

Only the five Resp_events manual-scoring recordings are used (not all 20 database recordings). The 60 scorer annotations are repeated measures on five patients, not independent validation subjects.

## Script map

| Scripts | Purpose |
|---|---|
| `01`–`09` | Primary PSG-Audio inventory/labels, HDF5 conversion, SleepFM embeddings, features, ridge/logistic modelling, raw SpO₂ and automatic ODI3, metrics/figures |
| `11`–`12`, `14`–`15` | Official iSLEEPS 100 labels, HDF5/embedding extraction, locked external validation |
| `16`–`17` | Post-review sensitivity analyses: iSLEEPS official-vs-derived-label re-evaluation (same locked predictions); PSG-Audio staging/TST-denominator audit |
| `18`–`20` | Source-data iSLEEPS raw-annotation adjudication; locked-prediction re-evaluation under the adjudicated primary label; bootstrap uncertainty for Brier/ECE/calibration slope |
| `20`–`23` | UCDDB labels/ODI3, HDF5, embeddings, locked external validation |
| `30`–`33` | DREAMS Apnea annotation parsing/labels/ODI3, manual EDF reader-based HDF5, embeddings, exploratory validation |
| `40`–`43` | PSG-IPA per-scorer AHI, raw-PSG conversion, embeddings, descriptive scorer-robustness analysis |
| `compat/psgaudio_to_hdf5.py` | Channel map for PSG-Audio EDF→HDF5 conversion used by `01`/`03` |

## Data and code availability

- Code and aggregate outputs in this repository: MIT licence (see [`LICENSE`](LICENSE)). This licence does not grant rights to third-party datasets, SleepFM weights or source code; those retain their own terms.
- Scope of that licence and third-party exclusions are summarised in [`NOTICE.md`](NOTICE.md).
- Raw datasets: obtain from their original repositories under their own terms. Do not redistribute raw PSG signals or any dataset whose licence restricts derivatives (notably DREAMS Apnea, CC BY-NC-ND 3.0).
- Row-level predictions, bootstrap draws and full embeddings remain in the authors' working archive and are available from the corresponding author subject to source-data licences. Public aggregate results include metrics, calibration summaries, bootstrap confidence intervals and figures in `results/`/`figures/`.

## Reproducibility/status notes

- This is a retrospective secondary analysis of de-identified public data; no new patient consent was obtained.
- External models were locked before external evaluation. The external cohorts have now been inspected; future model tuning using them would be exploratory and would require a fresh untouched cohort for independent validation.
- DREAMS Apnea is exploratory (n=12). UCDDB is small (n=25). The iSLEEPS metadata rows AN1–AN10 are confirmed to correspond in order to files SN11–SN20 (confirmed 2026-12-26; corroborated by EDF internal PatientCode SN1–SN10 for files SN11–SN20). See [`docs/ISLEEPS_METADATA_MAPPING_CONFIRMATION.md`](docs/ISLEEPS_METADATA_MAPPING_CONFIRMATION.md).
- Scripts preserve the analysis as actually run. Some primary workflow steps expect local raw-data naming conventions from the original PSG-Audio release; see docs for required layout. The repository is not a clinical device or deployment package.

## Citation

If you use this code or the aggregate results, please cite the manuscript when it becomes available. A machine-readable citation file will be added after the author list and manuscript DOI are finalised. Data citations: see [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md).

## Contact

Please use GitHub Issues for code or reproducibility questions. Corresponding-author and manuscript citation details will be added when the manuscript is public.
