"""Independent cached-score update timings, excluding base inference and disk loading."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from run_review_revision import ROOT,bench,load_baf,load_ulb,make_pool
from bank import split_indices
from anchored_ensemble import Combination,fit_simplex,fit_candidate,fit_greedy,candidate_specs,predict_model
from review_update import stratified_halves,cost_losses


def selector_only(ph,yh,pu,yu,seed,cost,mode):
    """The operational one-SE path, without unrelated comparison fits."""
    anchor=fit_simplex(ph,yh,penalty=.001);specs=candidate_specs(cost)[:11]
    losses=np.empty((len(yu),11))
    for fold,(training,heldout) in enumerate(StratifiedKFold(3,shuffle=True,random_state=seed).split(pu,yu)):
        if mode=='shared':fitting,threshold=training,training
        elif mode=='disjoint_threshold':
            left,right=stratified_halves(yu[training],seed+1000+fold)
            fitting,threshold=training[left],training[right]
        else:raise ValueError('Unknown allocation.')
        for j,spec in enumerate(specs):
            model=fit_candidate(spec,pu[fitting],yu[fitting],anchor.weights)
            raw=[predict_model(model,pu[ids]) for ids in [fitting,threshold,heldout]]
            calibrated,_=bench.calibrate(raw[0],yu[fitting],[raw[1],raw[2]])
            tau=bench.core.choose_threshold(yu[threshold],calibrated[0],'cost',.05,cost)
            losses[heldout,j]=cost_losses(yu[heldout],calibrated[1],tau,cost)
    paired=losses[:,[0]]-losses
    index=int(np.argmax(paired.mean(axis=0)-paired.std(axis=0,ddof=1)/np.sqrt(len(yu))))
    return fit_candidate(specs[index],pu,yu,anchor.weights),index


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--methods',nargs='+',choices=['uniform','fixed_recent_logit','greedy','shared_se','disjoint_se'],
        default=['uniform','fixed_recent_logit','greedy','shared_se','disjoint_se'])
    p.add_argument('--output',type=Path,default=ROOT/'results/standalone_update_timings.csv')
    a=p.parse_args()
    if min(a.repeats,a.jobs)<1:p.error('Positive repeats/jobs required.')
    rows=[]
    with threadpool_limits(a.jobs):
        for dataset in ['BAF','ULB']:
            frame,banks,identities,absent,experts,provenance=load_baf() if dataset=='BAF' else load_ulb()
            cutoffs=[4,5,6] if dataset=='BAF' else [3,4,5,6]
            if absent[2] or any(absent[c] for c in cutoffs):raise ValueError('Required timing bank missing.')
            y=frame.fraud_bool.to_numpy(dtype=int)
            for c in cutoffs:
                series,reps,aliases,names=make_pool(banks,identities,experts,c)
                _,h=split_indices(frame.index[frame.month==c-1],provenance['split_seed']+c)
                u,q=split_indices(frame.index[frame.month==c],provenance['split_seed']+1000+c)
                ph,pu,pq=[np.column_stack([series[i].loc[ids].to_numpy() for i in reps]) for ids in [h,u,q]]
                for repeat in range(a.repeats):
                    order=np.random.default_rng(42+c+repeat).permutation(a.methods)
                    for name in order:
                        start=time.perf_counter()
                        if name=='uniform':
                            model=Combination('probability',np.full(pu.shape[1],1/pu.shape[1]));index=-1
                        elif name=='fixed_recent_logit':
                            anchor=fit_simplex(ph,y[h],penalty=.001)
                            model=fit_simplex(pu,y[u],kind='logit',anchor=anchor.weights,penalty=.1);index=-1
                        elif name=='greedy':model=fit_greedy(pu,y[u]);index=-1
                        else:model,index=selector_only(ph,y[h],pu,y[u],42+c,20,'shared' if name=='shared_se' else 'disjoint_threshold')
                        rawu,rawq=predict_model(model,pu),predict_model(model,pq)
                        calibrated,_=bench.calibrate(rawu,y[u],[rawq])
                        tau=bench.core.choose_threshold(y[q],calibrated[0],'cost',.05,20)
                        seconds=time.perf_counter()-start
                        rows.append(dict(dataset=dataset,cutoff=c,repeat=repeat,method=name,seconds=seconds,
                            selected_index=index,n_history=len(h),n_update=len(u),n_threshold=len(q),
                            includes_final_calibration_and_threshold=True,includes_base_inference=False))
                        print(dataset,c,repeat,name,f'{seconds:.4f}s',flush=True)
    a.output.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(a.output,index=False)
    status=dict(complete=True,rows=len(rows),repeats=a.repeats,jobs=a.jobs,methods=a.methods,
        independent_method_calls=True,mode_refits_not_shared=True,
        includes_disk_loading=False,includes_base_model_inference=False,
        hardware_scope='current local machine, distinct from archived diagnostic timings')
    a.output.with_suffix('.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    return 0


if __name__=='__main__':raise SystemExit(main())
