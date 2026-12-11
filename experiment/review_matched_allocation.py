"""Matched-count reuse/separation control, holding each fitted candidate fixed."""
import hashlib
import time

import numpy as np
from sklearn.model_selection import StratifiedKFold

from anchored_ensemble import fit_candidate,fit_simplex,candidate_specs,predict_model,validate
from review_update import cost_losses


def equal_class_halves(y,seed):
    y=np.asarray(y,dtype=int)
    if set(np.unique(y))!={0,1} or np.bincount(y).min()<2:
        raise ValueError('Two observations per class are required in the outer complement.')
    rng=np.random.default_rng(seed);a=[];b=[]
    for label in [0,1]:
        ids=rng.permutation(np.flatnonzero(y==label));n=len(ids)//2
        a.extend(ids[:n]);b.extend(ids[n:2*n])
    return np.sort(a),np.sort(b)


def action_digest(action):
    return hashlib.sha256(np.packbits(np.asarray(action,dtype=np.uint8)).tobytes()).hexdigest()


def fit_matched_models(p_h,y_h,p_u,y_u,seed,cost,calibrate,threshold_fn,
                       multipliers=(0.,.5,1.,2.)):
    p_h,y_h=validate(p_h,y_h);p_u,y_u=validate(p_u,y_u)
    if p_h.shape[1]!=p_u.shape[1] or np.bincount(y_u).min()<3:
        raise ValueError('Need aligned expert columns and >=3 update labels/class.')
    started=time.perf_counter()
    anchor=fit_simplex(p_h,y_h,penalty=.001)
    specs=candidate_specs(cost)[:11]
    losses={k:np.empty((len(y_u),11)) for k in ['reuse','separate']}
    actions={k:np.empty((len(y_u),11),dtype=bool) for k in losses}
    detail=dict(fold_allocations=[],selection={},candidate_specs=specs,
                matched_counts=True,base_predictions_fixed=True,
                final_weight_calibration_share_U=True)
    for fold,(training,heldout) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed).split(p_u,y_u)):
        left,right=equal_class_halves(y_u[training],seed+1000+fold)
        fitting,independent=training[left],training[right]
        assert not np.intersect1d(fitting,independent).size
        assert not np.intersect1d(training,heldout).size
        np.testing.assert_array_equal(np.bincount(y_u[fitting]),np.bincount(y_u[independent]))
        detail['fold_allocations'].append(dict(fold=fold,fit_n=len(fitting),
            fit_positive_count=int(y_u[fitting].sum()),separate_n=len(independent),
            separate_positive_count=int(y_u[independent].sum()),heldout_n=len(heldout),
            omitted_from_complement=len(training)-len(fitting)-len(independent)))
        for j,spec in enumerate(specs):
            model=fit_candidate(spec,p_u[fitting],y_u[fitting],anchor.weights)
            raw=[predict_model(model,p_u[ids]) for ids in [fitting,independent,heldout]]
            calibrated,_=calibrate(raw[0],y_u[fitting],raw)
            for mode,k,ids in [('reuse',0,fitting),('separate',1,independent)]:
                tau=threshold_fn(y_u[ids],calibrated[k],'cost',.05,cost)
                actions[mode][heldout,j]=calibrated[2]>=tau
                losses[mode][heldout,j]=cost_losses(y_u[heldout],calibrated[2],tau,cost)
    models={'historical_probability_anchor':anchor};refitted={0:anchor}
    for mode,loss in losses.items():
        paired=loss[:,[0]]-loss;gain=paired.mean(axis=0)
        se=paired.std(axis=0,ddof=1)/np.sqrt(len(y_u))
        hashes=[action_digest(actions[mode][:,j]) for j in range(11)]
        detail[mode+'_distinct_oof_alert_vectors']=len(set(hashes))
        detail[mode+'_candidate_action_hashes']=hashes
        for multiplier in multipliers:
            selected=int(np.argmax(gain-multiplier*se))
            if selected not in refitted:
                refitted[selected]=fit_candidate(specs[selected],p_u,y_u,anchor.weights)
            name=f'matched_{mode}_se{multiplier:g}';models[name]=refitted[selected]
            detail['selection'][name]=dict(selected_index=selected,candidate=specs[selected]['name'],
                gain=float(gain[selected]),pointwise_se=float(se[selected]),
                anchor_retained=selected==0,se_multiplier=multiplier,
                all_gains=gain.tolist(),all_pointwise_se=se.tolist())
    detail['reuse_separate_oof_action_disagreements_by_candidate']=np.sum(actions['reuse']!=actions['separate'],axis=0).tolist()
    detail['total_matched_search_seconds']=time.perf_counter()-started
    return models,detail
