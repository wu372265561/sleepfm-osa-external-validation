# Environment and workflow notes

## Environment variables

All paths are controlled by environment variables with defaults under `./data_raw/` and a sibling `../SleepFM` for the official SleepFM checkout.

| Variable | Used by | Meaning |
|---|---|---|
| `SLEEPFM_ROOT` | all conversion/extraction scripts | Root of the official SleepFM checkout containing `sleepfm/`, configs and `checkpoints/model_base`. Default: sibling directory `../SleepFM`. |
| `PSG_AUDIO_V3_ROOT` | 01, 02 | Directory containing `APNEA_EDF/` and `APNEA_RML/`. Default `./data_raw/PSG-Audio/V3`. |
| `ISLEEPS_ROOT` | 11, 14 | Folder with EDFs, subject XLSX, official `subject_description.xlsx` and `figshare_record_29253068.json`/`zenodo_record_14873844.json` provenance JSONs. Default `./data_raw/iSLEEPS`. |
| `UCDDB_ROOT` | 20, 21 | Folder with `.rec`, `*_stage.txt`, `*_respevt.txt`, `SubjectDetails.xls`. Default `./data_raw/UCDDB`. |
| `DREAMS_APNEA_ROOT` | 30, 31 | Folder with `excerpt*.edf`, `Hypnogram_excerpt*.txt`, `Visual_scoring1_excerpt*.txt`. Default `./data_raw/DREAMS/databases/DREAMS_Apnea`. |
| `PSG_IPA_ROOT` | 40, 41 | Root with `Resp_events/Annotations/manual` and `Resp_events/PSG`. Default `./data_raw/PSG-IPA`. |

On PowerShell, for example:

```powershell
$env:SLEEPFM_ROOT = 'D:\SleepFM'
$env:ISLEEPS_ROOT = 'D:\data\iSLEEPS'
$env:UCDDB_ROOT = 'D:\data\UCDDB'
$env:DREAMS_APNEA_ROOT = 'D:\data\DREAMS\databases\DREAMS_Apnea'
$env:PSG_IPA_ROOT = 'D:\data\PSG-IPA'
$env:PSG_AUDIO_V3_ROOT = 'D:\data\PSG-Audio\V3'
python scripts\14_isleeps_full100_labels_spo2.py
```

On bash:

```bash
export SLEEPFM_ROOT=/path/to/SleepFM
export ISLEEPS_ROOT=/path/to/iSLEEPS
python scripts/14_isleeps_full100_labels_spo2.py
```

## Dependencies

- `requirements.txt` lists tested versions. If the exact CUDA torch wheel is unavailable, install a compatible torch/torchvision pair for the machine. GPU is optional for correctness (CPU is supported via `torch.device` selection) but slow for all 286 primary PSG embeddings.
- The official SleepFM package must be importable through `$SLEEPFM_ROOT/sleepfm`: `preprocessing.preprocessing`, `models.models`, `utils`, configs and checkpoint.
- The optional `.deps` folder under `$SLEEPFM_ROOT` is for the authors' original extra pure-Python packages; a clean environment should simply `pip install -r requirements.txt` (xlrd and openpyxl are required for UCDDB/iSLEEPS metadata reading).
- `compat/psgaudio_to_hdf5.py` provides `resolve_channels`, used by primary conversion/fast reader; it implements the project's verified 16-channel PSG-Audio map and is not part of official SleepFM.

## What each stage produces

Primary pipeline writes under the repository root:
- `data/` inventory, labels, audit summary (from 01–02)
- `hdf5/`, `embeddings/`, `features/` (from 03–05)
- `results/` metrics/hyperparameters/predictions (06–09)
- `raw_spo2/` (08)

External pipelines write under:
- `external/isleeps_2026/data`, `hdf5`, `embeddings`, `results_official100`
- `external/ucddb_2026/data`, `hdf5`, `embeddings`, `results`
- `external/dreams_apnea_2026/data`, `hdf5`, `embeddings`, `results`
- `external/psgipa_2026/data`, `hdf5`, `embeddings`, `results`

The repo's public `results/` contains only aggregate summary files from the reported run; it is not overwritten unless you run the scripts locally. The upstream public repo version should keep the aggregate results committed and all raw/derived large files ignored via `.gitignore`.

## Reported run notes

- Primary primary-cohort outputs: PSG-Audio n=286, 16,470 chunks / 988,200 tokens; 10 repeats×stratified 5-fold nested CV; primary fixed heads ridge alpha=100, logistic C=0.001.
- iSLEEPS n=99 evaluable after SN01 exclusion; 100 EDFs processed (9,504 chunks/570,240 tokens); primary AHI adjudicated from raw Flow Events/Sleep-profile TST; released summary AHI_1_B retained as legacy sensitivity only.
- UCDDB n=25; 12–14 channels; 2,068 chunks/124,080 tokens.
- DREAMS n=12; fixed 17 channels; 1,244 chunks/74,640 tokens; 200-Hz source, derived R&K-TST AHI. Do not use n=12 to tune a model.
- PSG-IPA respiration subset: five 13-channel raw PSGs; 412 chunks/24,720 tokens; 12 scorers repeated per patient.
- Bootstrap seed 20261225; 2,000 patient-level resamples for external point estimates. External confidence intervals are exploratory and not adjusted for multiplicity.

## Reproducibility checkpoints

1. Confirm raw files match upstream MD5/SHA checks before conversion.
2. Verify all-zero/missing SpO₂ channels are flagged (iSLEEPS SN01 excluded; `valid_fraction` recorded).
3. Check external channel counts and maps against `docs/DATA_PROVENANCE.md`; DREAMS uses 17 channels for all 12 after omission of optional O2-A1.
4. Check token/chunk counts after extraction against the values above.
5. External heads must be fit using only PSG-Audio n=286 `features/` and applied unchanged. Do not recalibrate on external labels for the primary claim.
6. Do not treat DREAMS as a confirmatory cohort or PSG-IPA as an independent validation cohort.
7. Do not publish patient-level DREAMS-derived files without confirming CC BY-NC-ND terms.

## Known limitations for re-users

- Not all original raw-data folder/naming conventions are replicated by a downloader in this repo; you must obtain each public dataset and arrange paths as documented.
- Scripts retain the analysis code as executed, including code style and some environment-specific details; they are not a packaged clinical software product.
- Some primary PSG-Audio IDs and derived outputs are local and not in this repo; primary summary results are included for transparency but cannot be recomputed without downloading the full original PSG-Audio release and SleepFM checkpoint.
- Only aggregate public results are stored here; full per-patient predictions/bootstrap draws are available from authors subject to source-data licences.


## Post-review sensitivity analyses

- Historical `scripts/16_isleeps_label_sensitivity.py`: v1.5 audit using legacy official summary vs Flow-Events-derived labels. Retained for audit only; official summary is no longer primary.
- `scripts/18_isleeps_raw_annotation_adjudication.py`: reads all100 released iSLEEPS workbooks + pristine metadata, checks MD5, adjudicates raw Flow Events/TST primary label. Needs `ISLEEPS_ROOT` raw-data folder.
- `scripts/19_isleeps_reconciled_external_validation.py`: re-evaluates the same locked predictions under the adjudicated raw label; writes aggregate reconciled metrics/bootstrap CIs.
- `scripts/20_external_calibration_uncertainty.py`: bootstrap pointwise CIs for external Brier/ECE10/calibration slope across iSLEEPS/UCDDB/DREAMS on locked predictions.
- `scripts/17_primary_staging_sensitivity.py`: uses primary out-of-fold predictions and labels to describe staging anomalies, stage-defined subgroups and an events/recording-hour alternative denominator; no refit. Writes `results/staging_sensitivity_summary.csv` and `.json`.
