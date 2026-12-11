"""Collect environment-matched base repeats; update folds remain nested within a base seed."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def bank_environment_and_budget(run,dataset):
    sources=json.loads((run/dataset/'cache_sources.json').read_text(encoding='utf-8'))
    base=Path(sources['original_run'])
    plan=json.loads((base/'plan.json').read_text(encoding='utf-8'))
    if dataset=='BAF':
        stack=plan['packages'];options=plan
        expected={'trials':100,'tabm_trials':8,'max_trees':5000,'max_epochs':120,'train_budget':50000}
    else:
        stack=json.loads((base/'model_bank_identity.json').read_text(encoding='utf-8'))['identity']['packages']
        options=plan['options'];expected={'trials':20,'tabm_trials':4,'max_trees':2000,'max_epochs':80}
    if any(options.get(k)!=v for k,v in expected.items()):return None
    for name in ['numpy','pandas','scipy','scikit-learn','lightgbm','xgboost','catboost','tabm','torch','rtdl-num-embeddings']:
        if stack.get(name)!=importlib.metadata.version(name):return None
    return stack


def eligible(plan,status,dataset,seed,packages):
    return (plan.get('base_seed')==seed and plan.get('packages')==packages
        and plan.get('selection_seeds')==[42,7,123,2025,2026]
        and plan.get('costs')==[20.] and not plan.get('preflight_only')
        and status.get('datasets',{}).get(dataset,{}).get('complete') is True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',default=['BAF','ULB'])
    p.add_argument('--base-seeds',nargs='+',type=int,default=[42,7,123])
    p.add_argument('--output-dir',type=Path,default=ROOT/'results/review_training_summary')
    a=p.parse_args()
    packages={name:importlib.metadata.version(name) for name in ['numpy','pandas','scipy','scikit-learn']}
    selected=[];missing=[];frames=[]
    for dataset in a.datasets:
        for seed in a.base_seeds:
            candidates=[]
            for path in (ROOT/'results/review_revision').glob('*/plan.json'):
                status=path.parent/'status.json';summary=path.parent/'summary.csv'
                if not status.is_file() or not summary.is_file():continue
                plan=json.loads(path.read_text(encoding='utf-8'));state=json.loads(status.read_text(encoding='utf-8'))
                if eligible(plan,state,dataset,seed,packages):
                    try:stack=bank_environment_and_budget(path.parent,dataset)
                    except (OSError,KeyError,ValueError):continue
                    if stack is not None:candidates.append(path)
            if not candidates:
                missing.append(dict(dataset=dataset,base_seed=seed));continue
            path=max(candidates,key=lambda x:x.stat().st_mtime)
            d=pd.read_csv(path.parent/'summary.csv',float_precision='round_trip')
            d=d[d.dataset==dataset].copy()
            if not d.complete_test_coverage.all():raise ValueError('Incomplete per-method test coverage.')
            d['base_seed']=seed;frames.append(d)
            selected.append(dict(dataset=dataset,base_seed=seed,run=str(path.parent),
                base_training_packages=bank_environment_and_budget(path.parent,dataset),
                summary_sha256=hashlib.sha256((path.parent/'summary.csv').read_bytes()).hexdigest()))
    a.output_dir.mkdir(parents=True,exist_ok=True)
    state=dict(complete=not missing,missing=missing,packages=packages,sources=selected,
        requested_base_seeds=a.base_seeds,requested_datasets=a.datasets,
        full_prespecified_grid_complete=(not missing and set(a.base_seeds)=={42,7,123} and set(a.datasets)=={'BAF','ULB'}),
        repetition_unit='base seed; average nested update folds before between-base summaries',
        same_environment_seed42_required=True)
    (a.output_dir/'status.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
    if frames:
        d=pd.concat(frames,ignore_index=True);d.to_csv(a.output_dir/'nested_results.csv',index=False)
        base=d.groupby(['dataset','base_seed','delay','fn_cost','method']).agg(
            cost=('cost_per_1000','mean'),update_fold_sd=('cost_per_1000','std'),
            fp=('false_positives','mean'),fn=('false_negatives','mean')).reset_index()
        base.to_csv(a.output_dir/'base_seed_results.csv',index=False)
        base.groupby(['dataset','delay','fn_cost','method']).agg(
            n_base_seeds=('base_seed','nunique'),mean_cost=('cost','mean'),
            between_base_sd=('cost','std')).reset_index().to_csv(a.output_dir/'between_base_summary.csv',index=False)
        pairs=[]
        for dataset,reference in [('BAF','fixed_historical_anchor_ridge01'),('ULB','fixed_recent_uniform_ridge01')]:
            keys=['dataset','base_seed','delay','fn_cost']
            ref=base[(base.dataset==dataset)&(base.method==reference)]
            for method in ['selector_shared_mean','selector_shared_se','selector_disjoint_threshold_mean','selector_disjoint_threshold_se']:
                z=base[(base.dataset==dataset)&(base.method==method)].merge(ref,on=keys,suffixes=('_method','_ref'),validate='one_to_one')
                for _,x in z.iterrows():pairs.append(dict(**{k:x[k] for k in keys},method=method,reference=reference,
                    delta_cost=x.cost_method-x.cost_ref,delta_fp=x.fp_method-x.fp_ref,delta_fn=x.fn_method-x.fn_ref))
        pd.DataFrame(pairs).to_csv(a.output_dir/'paired_base_effects.csv',index=False)
    print(json.dumps(state,indent=2),flush=True)
    return 0 if state['complete'] else 2


if __name__=='__main__':raise SystemExit(main())
