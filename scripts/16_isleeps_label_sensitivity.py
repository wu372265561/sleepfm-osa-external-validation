#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Post-hoc sensitivity: reevaluate the LOCKED iSLEEPS predictions against
Flow-Events-derived AHI labels for all 99 evaluable subjects.

Primary paper labels remain official AHI_1_B. Predictions are unchanged from
script15; this script only changes the reference label used in evaluation.
Two derived labels are audited:
  ahi_derived_sleep      = expert Flow Events (sleep-onset) / TST
  ahi_derived_allstages  = all Flow Events / TST
Also writes official-label bootstrap results for side-by-side reference.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr, linregress
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression

ROOT=Path(__file__).resolve().parents[1]; IPO=ROOT/'external'/'isleeps_2026'; OUT=IPO/'results_official100'; OUT.mkdir(parents=True,exist_ok=True)
SEED=20261225; NBOOT=2000


def ece(y,p,n_bins=10):
    bins=np.unique(np.quantile(p,np.linspace(0,1,n_bins+1)))
    if len(bins)<3: return np.nan
    idx=np.clip(np.digitize(p,bins[1:-1]),0,len(bins)-2); e=0.0
    for b in range(len(bins)-1):
        m=idx==b
        if m.sum(): e+=m.mean()*abs(y[m].mean()-p[m].mean())
    return float(e)


def reg(y,pred):
    pred=np.asarray(pred,float); pl=np.log(pred); pos=y>0
    out={'spearman':float(spearmanr(pl,y).statistic),'mae_ahi':float(np.mean(abs(pred-y))),
         'rmse_ahi':float(np.sqrt(np.mean((pred-y)**2))),'pearson_log':float(pearsonr(pl[pos],np.log(y[pos])).statistic),
         'r2_log':float(1-np.sum((np.log(y[pos])-pl[pos])**2)/np.sum((np.log(y[pos])-np.log(y[pos]).mean())**2)),
         'reg_calibration_slope':float(linregress(pl[pos],np.log(y[pos])).slope)}
    return out


def cls(y,p):
    out={'auroc':float(roc_auc_score(y,p)),'auprc':float(average_precision_score(y,p)),'brier':float(brier_score_loss(y,p)),
         'ece10':ece(y,p)}
    try:
        lp=np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
        out['cls_calibration_slope']=float(LogisticRegression(C=1e6,max_iter=2000).fit(lp.reshape(-1,1),y).coef_[0,0])
    except Exception: out['cls_calibration_slope']=np.nan
    return out


def main():
    pred=pd.read_csv(OUT/'external_isleeps_predictions.csv')
    d=pd.read_csv(IPO/'data'/'isleeps_full100_official_labels_features.csv')
    x=pred.merge(d[['patient_id','ahi_derived_sleep','ahi_derived_allstages']],on='patient_id',how='left',validate='one_to_one')
    assert len(x)==99
    labels=['ahi','ahi_derived_sleep','ahi_derived_allstages']; models=['sleepfm_tokmean','auto_odi_only']
    rows=[]
    for lab in labels:
        y=x[lab].to_numpy(float)
        for m in models:
            pr=x[m+'_pred_ahi'].to_numpy(float); p=x[m+'_p_severe30'].to_numpy(float)
            mm=reg(y,pr); mm.update(cls((y>=30).astype(int),p)); rows.append({'label':lab,'model':m,'n':len(x),'severe_count':int((y>=30).sum()),'ahi_median':float(np.median(y)),**mm})
    point=pd.DataFrame(rows); point.to_csv(OUT/'external_isleeps_label_sensitivity_point.csv',index=False)
    print(point.round(3).to_string(index=False))
    # paired bootstrap on the two derived labels (also official for reference)
    rng=np.random.default_rng(SEED); boots=[]
    for lab in labels:
        y=x[lab].to_numpy(float); ym=(y>=30).astype(int)
        for b in range(NBOOT):
            ii=rng.integers(0,len(x),len(x)); yb=y[ii]; ycb=ym[ii]
            if ycb.sum()==0 or ycb.sum()==len(ycb): continue
            mm={}
            for m in models:
                pr=x[m+'_pred_ahi'].to_numpy(float)[ii]; p=x[m+'_p_severe30'].to_numpy(float)[ii]
                rr=reg(yb,pr); cc=cls(ycb,p); mm[m]=rr|cc
            for met in ['spearman','mae_ahi','auroc','auprc']:
                boots.append({'label':lab,'bootstrap':b,'metric':met,'difference_sleepfm_minus_auto_odi':mm['sleepfm_tokmean'][met]-mm['auto_odi_only'][met]})
    bdf=pd.DataFrame(boots); bdf.to_csv(OUT/'external_isleeps_label_sensitivity_bootstrap_draws.csv',index=False)
    ci=bdf.groupby(['label','metric']).difference_sleepfm_minus_auto_odi.agg(ci_low=lambda v:v.quantile(.025),ci_high=lambda v:v.quantile(.975),mean='mean').reset_index()
    # approximate two-sided bootstrap p, capped at 1
    ps=[]
    for (lab,met),g in bdf.groupby(['label','metric']):
        v=g.difference_sleepfm_minus_auto_odi.to_numpy(); ps.append({'label':lab,'metric':met,'p_two_sided_approx':float(min(1.0,2*min((v<=0).mean(),(v>=0).mean())))})
    ci=ci.merge(pd.DataFrame(ps),on=['label','metric']); ci.to_csv(OUT/'external_isleeps_label_sensitivity_bootstrap_ci.csv',index=False)
    print('\nPaired differences SleepFM-autoODI'); print(ci.round(3).to_string(index=False))


if __name__=='__main__': main()
