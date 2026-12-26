> **HISTORICAL v1.5 document — superseded by v1.2.0 / manuscript v1.6.** The official summary AHI_1_B is no longer the primary iSLEEPS reference: it failed arithmetic consistency checks in21/100 workbooks. Current primary is raw-annotation-derived AHI. See docs/V1.6_REFERENCE_ADJUDICATION_AND_CALIBRATION.md.

# Post-review sensitivity analyses (v1.5 manuscript)

These analyses were added after strict internal mock review. No model was refitted and no primary label/reference was changed. They test two threats to interpretation: unusual primary-cohort sleep staging and discordance between two iSLEEPS reference-label sources.

## iSLEEPS: official AHI vs released Flow-Events-derived AHI

- Primary reference remains official `AHI_1_B` from `subject_description.xlsx`.
- Audit across all 100 rows: official vs derived sleep-onset/TST AHI **Spearman 0.691, Pearson 0.725, MAE 6.99/h, severe-30 agreement 86/100 (14 discordant, 15 absolute differences >20/h)**. This is a value-level annotation discrepancy; the AN1–AN10→SN11–SN20 identifier mapping is separately confirmed and is not the cause.
- The same **locked** predictions on the 99 evaluable iSLEEPS patients were re-scored against derived labels:

| Label | Model | ρ | MAE/h | AUROC | AUPRC | Brier |
|---|---|---:|---:|---:|---:|---:|
| Official AHI_1_B (primary) | SleepFM token mean | 0.330 | 15.50 | 0.735 | 0.629 | 0.291 |
| Official AHI_1_B (primary) | Auto-ODI3 head | 0.488 | 28.55 | 0.757 | 0.689 | 0.457 |
| Derived Flow Events, sleep-onset/TST | SleepFM token mean | 0.267 | 16.01 | 0.775 | 0.693 | 0.275 |
| Derived Flow Events, sleep-onset/TST | Auto-ODI3 head | 0.795 | 24.39 | 0.891 | 0.832 | 0.441 |
| Derived Flow Events, all events/TST | SleepFM token mean | 0.258 | 16.45 | 0.773 | 0.695 | 0.272 |
| Derived Flow Events, all events/TST | Auto-ODI3 head | 0.789 | 23.71 | 0.890 | 0.833 | 0.433 |

Paired difference SleepFM−auto-ODI3 under derived sleep-onset/TST: ρ −0.527 (95% CI −0.741 to −0.322), AUROC −0.116 (−0.220 to −0.014), AUPRC −0.137 (−0.283 to 0.003), MAE −8.35/h (−12.84 to −3.89). Thus under official labels the rank difference was not statistically clear, whereas under derived labels auto-ODI3 ranked much higher while SleepFM still had lower MAE. This reference-label dependence must be reported.

- Files: `results/external_isleeps_label_sensitivity_point.csv`, `results/external_isleeps_label_sensitivity_bootstrap_ci.csv`; script `scripts/16_isleeps_label_sensitivity.py`.

## PSG-Audio: staging anomaly and TST-denominator sensitivity

Observed staging among n=286: N3 zero in 162, REM zero in 101, both zero in 57; median TST 4.15 h, N2 83.9% of TST, N3/REM medians 0%/2.8%. AHI correlated with TST r=−0.317, N2 fraction r=0.275 and N3 fraction r=−0.293; some inverse AHI–TST relation is mathematically expected because TST is the denominator.

Using locked out-of-fold predictions without refitting:

| Subgroup | n | SleepFM ρ | SleepFM MAE/h | Auto-ODI3 ρ | Auto-ODI3 MAE/h |
|---|---:|---:|---:|---:|---:|
| All | 286 | 0.766 | 13.62 | 0.872 | 8.87 |
| N3>0 | 124 | 0.708 | 13.47 | 0.874 | 8.32 |
| N3=0 | 162 | 0.752 | 13.73 | 0.847 | 9.29 |
| REM>0 | 185 | 0.824 | 12.87 | 0.892 | 8.80 |
| REM=0 | 101 | 0.636 | 14.98 | 0.827 | 8.99 |
| Both N3>0 and REM>0 | 80 | 0.789 | 12.37 | 0.885 | 8.12 |
| Alternate denominator: events/recording-hour (all n=286) | 286 | 0.775 | 12.73 | 0.871 | 9.14 |

Alternative recording-hour denominator shifts median AHI 58.78→53.76/h and severe counts244→234/286, while labels correlate ρ=0.985 (MAE4.49/h). Internal ranking is similar, so the ranking signal is not solely a TST-denominator artefact; absolute classification/calibration remain denominator-sensitive. Subgroups were observational/post hoc without interaction tests and may differ in case-mix. **No independent clinical re-scoring was available. These data-level analyses do not validate the primary reference standard.** Clinical adjudication of PSG-Audio staging is explicitly recorded as unresolved in the revised manuscript.

- Files: `results/staging_sensitivity_summary.csv`, `results/staging_sensitivity.json`; script `scripts/17_primary_staging_sensitivity.py`.

## Scope and licence

These are aggregate outputs only; no raw PSG data or row-level predictions are redistributed. Code and aggregate outputs are MIT-licensed; source datasets and SleepFM remain under their own terms (see `docs/DATA_PROVENANCE.md`).
