#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Data-level sensitivity audit for primary-cohort sleep-stage anomalies.

NOT a clinical re-score. We quantify the observed stage anomalies and:
1) recompute internal performance descriptively in subgroups defined by
   positive N3 and/or REM vs zero;
2) recompute AHI with recording-hour denominator (events/recording_h) as an
   alternative label to show dependence on TST denominator; predictions are
   the SAME locked OOF predictions, so this is a label-definition sensitivity,
   not a new model fit.
Outputs results/staging_sensitivity_summary.csv, results/staging_sensitivity.json.
"""
from pathlib import Path
import json
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr

ROOT=Path(__file__).resolve().parents[1]; RES=ROOT/'results'; OOF=RES/'oof'
d=pd.read_csv(ROOT/'features'/'patient_features.csv')
lab=pd.read_csv(ROOT/'data'/'labels_final.csv'); lab=lab[lab.include_primary].sort_values('patient_id').reset_index(drop=True)
assert (d.patient_id.astype(str).values==lab.patient_id.astype(str).values).all()
assert len(d)==286
# alt denominators
alt=(lab.n_ahi_events/lab.recording_h).to_numpy(float)  # events per recording hour, not a clinical AHI; sensitivity only
orig=d.ahi.to_numpy(float)
assert np.allclose(orig,lab.ahi.to_numpy(float))
rows=[]
subgroups={'all':np.ones(286,dtype=bool),'n3_positive':(lab.n3_s>0).to_numpy(),'n3_zero':(lab.n3_s==0).to_numpy(),
           'rem_positive':(lab.rem_s>0).to_numpy(),'rem_zero':(lab.rem_s==0).to_numpy(),
           'both_n3_rem_positive':((lab.n3_s>0)&(lab.rem_s>0)).to_numpy()}
for model in ['sleepfm_tokmean','auto_odi_only']:
    z=np.load(OOF/f'reg__{model}.npz',allow_pickle=True); oof=z['oof']; pids=z['patient_id'].astype(str)
    assert (pids==d.patient_id.astype(str).values).all()
    for label_name,y in [('ahi_original',orig),('ahi_per_recording_hour',alt)]:
        for sg,m in subgroups.items():
            rhos=[]; maes=[]; maes_rec=[]
            ym=y[m]
            for rep in range(oof.shape[0]):
                pr=oof[rep,m]; pr_raw=np.exp(pr)
                rhos.append(float(spearmanr(pr,ym).statistic)); maes.append(float(np.mean(abs(pr_raw-ym))))
            rows.append({'model':model,'label':label_name,'subgroup':sg,'n':int(m.sum()),'mean_spearman':float(np.mean(rhos)),'sd_spearman':float(np.std(rhos,ddof=1)),
                         'mean_mae':float(np.mean(maes)),'sd_mae':float(np.std(maes,ddof=1))})
out=pd.DataFrame(rows); out.to_csv(RES/'staging_sensitivity_summary.csv',index=False)
summary={'n':286,'stage_anomaly_counts':{'n3_zero':int((lab.n3_s==0).sum()),'rem_zero':int((lab.rem_s==0).sum()),'both_zero':int(((lab.n3_s==0)&(lab.rem_s==0)).sum())},
         'medians':{'n2_frac_tst':float(d.n2_frac_tst.median()),'n3_frac_tst':float(d.n3_frac_tst.median()),'rem_frac_tst':float(d.rem_frac_tst.median()),'tst_h':float(d.tst_h.median()),'recording_h':float(d.recording_h.median())},
         'pearson_ahi_vs':{k:float(pearsonr(orig,d[k].to_numpy(float)).statistic) for k in ['tst_h','n2_frac_tst','n3_frac_tst','rem_frac_tst']},
         'alternative_denominator':{'description':'AHI_alt = number of AHI events / recording hours (includes wake/non-sleep); NOT a clinical reference, used only to test denominator sensitivity.',
             'median_orig':float(np.median(orig)),'median_alt':float(np.median(alt)),'severe30_orig':int((orig>=30).sum()),'severe30_alt':int((alt>=30).sum()),
             'spearman_orig_vs_alt':float(spearmanr(orig,alt).statistic),'mae_orig_vs_alt':float(np.mean(abs(orig-alt)))}}
(RES/'staging_sensitivity.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2)); print('\nKey internal sensitivity table (original AHI):')
print(out[(out.label=='ahi_original') & (out.subgroup.isin(['all','n3_positive','n3_zero','rem_positive','rem_zero','both_n3_rem_positive']))].round(3).to_string(index=False))
print('\nAlternative denominator (events/recording-hour) descriptive:')
print(out[out.label=='ahi_per_recording_hour'].round(3).to_string(index=False))
