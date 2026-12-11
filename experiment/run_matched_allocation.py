"""Resume matched-count threshold controls on verified original prediction banks."""
import argparse
import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run_review_revision import ROOT,bench,load_baf,load_ulb,make_pool,summarize
from bank import atomic_json,split_indices
from review_matched_allocation import fit_matched_models
from review_update import score_review_models,fit_review_models


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',choices=['BAF','ULB'],default=['BAF','ULB'])
    p.add_argument('--base-seed',type=int,default=42)
    p.add_argument('--selection-seeds',nargs='+',type=int,default=[42,7,123,2025,2026])
    p.add_argument('--costs',nargs='+',type=float,default=[10.,20.,50.])
    p.add_argument('--delays',nargs='+',type=int,default=[0,1])
    p.add_argument('--test-periods',nargs='+',type=int,default=[5,6,7])
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--baf-data-file',type=Path);p.add_argument('--ulb-data-file',type=Path)
    p.add_argument('--baf-run-dir',type=Path);p.add_argument('--ulb-run-dir',type=Path)
    p.add_argument('--output-dir',type=Path,default=ROOT/'results/review_matched_allocation')
    a=p.parse_args()
    if a.jobs<1 or not 0<=a.base_seed<2**31 or any(not 0<=s<2**31-10002 for s in a.selection_seeds):p.error('Invalid jobs/seed.')
    if any(not np.isfinite(c) or c<=0 for c in a.costs):p.error('Positive finite costs required.')
    for values in [a.datasets,a.selection_seeds,a.costs,a.delays,a.test_periods]:
        if len(values)!=len(set(values)):p.error('Repeated setting.')
    windows=[(d,t,t-d-1) for d in a.delays for t in a.test_periods]
    if any(d<0 or c<2 for d,t,c in windows):p.error('Invalid time windows.')
    sources=[Path(__file__),ROOT/'experiment/review_matched_allocation.py',
        ROOT/'experiment/review_update.py',ROOT/'experiment/anchored_ensemble.py',
        ROOT/'experiment/run_review_revision.py',ROOT/'research_v2/protocol_review_round3.md']
    plan=dict(options={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},windows=windows,
        sources={str(s.relative_to(ROOT)):bench.digest(s) for s in sources},
        packages={s:importlib.metadata.version(s) for s in ['numpy','pandas','scipy','scikit-learn']},
        scope='exploratory fixed-bank matched-count diagnostic on inspected data')
    identity=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:16]
    out=a.output_dir/identity;out.mkdir(parents=True,exist_ok=True);atomic_json(out/'plan.json',plan)
    for source in sources:
        target=out/'source_snapshot'/source.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',force=True,
        handlers=[logging.StreamHandler(),logging.FileHandler(out/'run.log',encoding='utf-8')])
    logging.info('OUTPUT %s',out)
    status=dict(complete=False,datasets={},base_models_retrained=False);atomic_json(out/'status.json',status)
    for dataset in a.datasets:
        try:
            loaded=load_baf(run=a.baf_run_dir,data_file=a.baf_data_file,base_seed=a.base_seed) if dataset=='BAF' else load_ulb(run=a.ulb_run_dir,data_file=a.ulb_data_file,base_seed=a.base_seed)
            frame,banks,identities,absent,experts,provenance=loaded
            required={2}|{w[2] for w in windows}
            missing={c:items for c,items in absent.items() if items and c in required}
            if missing:raise FileNotFoundError('Original source caches missing: '+json.dumps(missing))
        except (ValueError,OSError,RuntimeError) as error:
            status['datasets'][dataset]=dict(complete=False,error=str(error));logging.error('%s %s',dataset,error);atomic_json(out/'status.json',status);continue
        target=out/dataset;target.mkdir(exist_ok=True);atomic_json(target/'cache_sources.json',provenance)
        if a.preflight_only:
            status['datasets'][dataset]=dict(complete=True,preflight_only=True);continue
        y=frame.fraud_bool.to_numpy(dtype=int)
        with threadpool_limits(a.jobs):
            for c in sorted({w[2] for w in windows}):
                series,reps,aliases,names=make_pool(banks,identities,experts,c)
                _,h=split_indices(frame.index[frame.month==c-1],provenance['split_seed']+c)
                u,q=split_indices(frame.index[frame.month==c],provenance['split_seed']+1000+c)
                ids=dict(past=h,cal=u,threshold=q)
                matrices={k:np.column_stack([series[i].loc[index].to_numpy() for i in reps]) for k,index in ids.items()}
                for seed in a.selection_seeds:
                    for cost in a.costs:
                        task=out/'tasks'/f'{dataset}_c{c}_seed{seed}_cost{cost:g}';task.mkdir(parents=True,exist_ok=True)
                        if (task/'SUCCESS.json').is_file():
                            check=json.loads((task/'SUCCESS.json').read_text(encoding='utf-8'))
                            if check['cache_sources_sha256']!=bench.digest(target/'cache_sources.json') or any(bench.digest(task/n)!=check[k] for n,k in [('metrics.csv','metrics_sha256'),('selection.json','selection_sha256')]):raise ValueError('Checkpoint changed.')
                            logging.info('RESUME %s',task.name);continue
                        logging.info('FIT %s',task.name)
                        models,detail=fit_matched_models(matrices['past'],y[h],matrices['cal'],y[u],seed+c,cost,bench.calibrate,bench.core.choose_threshold)
                        original,original_detail=fit_review_models(matrices['past'],y[h],matrices['cal'],y[u],seed+c,cost,bench.calibrate,bench.core.choose_threshold)
                        models.update(original)
                        detail['same_environment_original_allocations']=original_detail
                        detail.update(dataset=dataset,cutoff=c,selection_seed=seed,base_seed=a.base_seed,fn_cost=cost)
                        atomic_json(task/'selection.json',detail);rows=[]
                        for d,t,_ in [w for w in windows if w[2]==c]:
                            ti=frame.index[frame.month==t].to_numpy()
                            matrices['test']=np.column_stack([series[i].loc[ti].to_numpy() for i in reps])
                            labels={k:y[index] for k,index in ids.items()};labels['test']=y[ti]
                            for row in score_review_models(models,matrices,labels,cost,bench.calibrate,bench.core.choose_threshold):
                                row.update(dataset=dataset,selection_seed=seed,base_seed=a.base_seed,delay=d,month=t,cutoff=c,fn_cost=cost);rows.append(row)
                        pd.DataFrame(rows).to_csv(task/'metrics.csv',index=False)
                        atomic_json(task/'SUCCESS.json',dict(metrics_sha256=bench.digest(task/'metrics.csv'),selection_sha256=bench.digest(task/'selection.json'),cache_sources_sha256=bench.digest(target/'cache_sources.json')))
                        summarize(out,windows)
        status['datasets'][dataset]=dict(complete=True,preflight_only=False);atomic_json(out/'status.json',status)
    status['complete']=all(status['datasets'].get(d,{}).get('complete') for d in a.datasets)
    atomic_json(out/'status.json',status)
    return 0 if status['complete'] else 2


if __name__=='__main__':raise SystemExit(main())
