"""Fixed-duration temporal validation on a user-supplied new fraud source.

No downloads or automatic confirmation claim. Freeze the input/options before
running; retain all rules/seeds and verify source independence separately.
"""
import argparse
from argparse import Namespace
import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run_review_revision import ROOT, bench, summarize
from review_update import fit_review_models, score_review_models
from anchored_ensemble import Combination
from bank import atomic_json, fit_bank, split_indices


def add_individual_controls(models,names,families,cutoff):
    models.update({n:Combination('probability',np.eye(len(names))[i]) for i,n in enumerate(names)})
    # At the initial cutoff, current and initial banks are the same fitted bank.
    # Score both named single-expert references, without duplicating pool columns.
    if cutoff==2:
        models.update({'initial_'+family:models['current_'+family] for family in families})


def prepare_fixed_stream(path, label_col, time_col, time_kind, origin, width, drop_cols, time_unit='seconds'):
    if label_col == time_col or width <= 0 or not np.isfinite(width):
        raise ValueError('Distinct label/time columns and a positive finite width are required.')
    raw = pd.read_parquet(path) if path.suffix.lower() == '.parquet' else pd.read_csv(path)
    if not {label_col,time_col}.issubset(raw) or len(drop_cols) != len(set(drop_cols)) or set(drop_cols)-set(raw):
        raise ValueError('Label/time and every unique dropped column must exist.')
    y = pd.to_numeric(raw[label_col],errors='raise')
    if y.isna().any() or not y.isin([0,1]).all() or y.nunique() != 2:
        raise ValueError('Both binary labels are required.')
    if time_kind == 'datetime':
        time = (pd.to_datetime(raw[time_col],utc=True,errors='raise')-pd.to_datetime(origin,utc=True,errors='raise')).dt.total_seconds()
    else:
        time = pd.to_numeric(raw[time_col],errors='raise')-float(origin)
    if not np.isfinite(time).all() or (time < 0).any():
        raise ValueError('Time must be finite and no earlier than the fixed origin.')
    bins = np.floor(time/width).astype(int)
    features = raw.drop(columns=list(dict.fromkeys([label_col,time_col]+drop_cols)))
    if not features.shape[1] or {'month','fraud_bool'} & set(features):
        raise ValueError('Need predictors without reserved names month/fraud_bool.')
    order = np.argsort(time.to_numpy(),kind='stable')
    frame = features.iloc[order].reset_index(drop=True).copy()
    frame['fraud_bool'] = y.iloc[order].to_numpy(dtype=int)
    frame['month'] = bins.iloc[order].to_numpy(dtype=int)
    mapping = pd.DataFrame(dict(sorted_row=np.arange(len(raw)),source_row=raw.index.to_numpy()[order],
        elapsed_from_fixed_origin=time.iloc[order].to_numpy(),period=frame.month))
    preparation = dict(label_column=label_col,time_column=time_col,time_kind=time_kind,time_unit=time_unit,
        fixed_origin=str(origin),fixed_period_seconds=width,feature_names=list(features),drop_columns=drop_cols,
        n=len(raw),exact_duplicates_removed=0,
        period_rule='floor((timestamp-fixed_origin)/fixed_width); no full-file quantiles',
        delay_unit='fixed-width '+time_unit+' period; imposed availability, not observed label arrival')
    return frame,mapping,preparation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-file',type=Path,required=True)
    parser.add_argument('--dataset-name',required=True)
    parser.add_argument('--source-url',required=True)
    parser.add_argument('--label-col',required=True)
    parser.add_argument('--time-col',required=True)
    parser.add_argument('--time-kind',choices=['numeric','datetime'],default='numeric')
    parser.add_argument('--period-origin',default='0')
    parser.add_argument('--period-seconds','--period-width',dest='period_seconds',type=float,required=True)
    parser.add_argument('--time-unit',choices=['seconds','dataset_step'],default='seconds')
    parser.add_argument('--drop-cols',nargs='*',default=[])
    parser.add_argument('--test-periods',nargs='+',type=int,default=[10,11,12])
    parser.add_argument('--delays',nargs='+',type=int,default=[0,1])
    parser.add_argument('--costs',nargs='+',type=float,default=[20.])
    parser.add_argument('--models',nargs='+',choices=['lightgbm','xgboost','catboost','tabm'],default=['lightgbm','xgboost','catboost','tabm'])
    parser.add_argument('--base-seed',type=int,default=42)
    parser.add_argument('--selection-seeds',nargs='+',type=int,default=[42,7,123,2025,2026])
    parser.add_argument('--trials',type=int,default=20)
    parser.add_argument('--tabm-trials',type=int,default=4)
    parser.add_argument('--max-trees',type=int,default=2000)
    parser.add_argument('--max-epochs',type=int,default=80)
    parser.add_argument('--patience',type=int,default=10)
    parser.add_argument('--tree-patience',type=int,default=100)
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'results/review_new_stream')
    args = parser.parse_args()
    if not args.data_file.is_file() or args.data_file.suffix.lower() not in ['.csv','.parquet']:
        parser.error('Supply an existing CSV/parquet; this entry does not download data.')
    if min(args.trials,args.tabm_trials,args.max_trees,args.max_epochs,args.patience,args.tree_patience,args.jobs) < 1:
        parser.error('Training budgets and jobs must be positive.')
    if not 0 <= args.base_seed < 2**31 or any(not 0 <= s <= 2**32-10002 for s in args.selection_seeds):
        parser.error('Invalid seed.')
    if any(d < 0 for d in args.delays) or any(not np.isfinite(c) or c <= 0 for c in args.costs):
        parser.error('Invalid delay/cost.')
    for values in [args.models,args.selection_seeds,args.costs,args.delays,args.test_periods]:
        if len(values) != len(set(values)):
            parser.error('No repeated settings.')
    windows = [(d,t,t-d-1) for d in args.delays for t in args.test_periods]
    if any(c < 2 for d,t,c in windows):
        parser.error('Test windows need enough earlier history.')
    frame,mapping,prep = prepare_fixed_stream(args.data_file,args.label_col,args.time_col,args.time_kind,
        args.period_origin,args.period_seconds,args.drop_cols,args.time_unit)
    y = frame.fraud_bool.to_numpy(dtype=int)
    cutoffs = sorted({2}|{c for d,t,c in windows})
    for c in cutoffs:
        if frame.loc[frame.month <= c-2,'fraud_bool'].nunique() != 2:
            parser.error(f'Cutoff{c} lacks training classes.')
        _,h = split_indices(frame.index[frame.month == c-1],args.base_seed+c)
        u,q = split_indices(frame.index[frame.month == c],args.base_seed+1000+c)
        tune,_ = split_indices(frame.index[frame.month == c-1],args.base_seed+c)
        for name,ids,minimum in [('tuning',tune,1),('history',h,1),('update',u,3),('threshold',q,1)]:
            counts = np.bincount(y[ids],minlength=2)
            if counts.min() < minimum:
                parser.error(f'Cutoff{c} {name} lacks required classes. Freeze a different protocol before training.')
    for d,t,c in windows:
        if frame.loc[frame.month == t,'fraud_bool'].nunique() != 2:
            parser.error(f'Test period{t} lacks both classes.')
    paths = [Path(__file__),ROOT/'experiment/review_update.py',ROOT/'experiment/anchored_ensemble.py',
        ROOT/'experiment/run_review_revision.py',ROOT/'experiment/run.py',ROOT/'strong_experiment/bank.py',
        ROOT/'strong_experiment/models.py',ROOT/'strong_experiment/run_benchmark.py',ROOT/'strong_experiment/decision.py']
    plan = dict(options={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},preparation=prep,
        input_sha256=bench.digest(args.data_file),sources={str(p.relative_to(ROOT)):bench.digest(p) for p in paths},
        metric_stage_has_not_started=True,independent_confirmation_verified=False,
        scope='verify source independence and original dataset terms; no automatic external confirmation')
    identity = hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:16]
    output = args.output_dir/identity;output.mkdir(parents=True,exist_ok=True)
    atomic_json(output/'plan.json',plan)
    mapping.to_csv(output/'row_mapping.csv',index=False)
    frame.groupby('month').fraud_bool.agg(['size','sum']).to_csv(output/'data_by_period.csv')
    for path in paths:
        target = output/'source_snapshot'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(path.read_bytes())
    status = dict(complete=False,prepare_only=args.prepare_only,independent_confirmation_verified=False)
    atomic_json(output/'status.json',status)
    print('Fixed-duration stream plan:',output,flush=True)
    if args.prepare_only:
        print('Preparation only; no model trained and no performance result produced.',flush=True);return 0
    packages = {p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn']+args.models}
    if 'tabm' in args.models:
        import torch
        packages.update({p:importlib.metadata.version(p) for p in ['torch','rtdl-num-embeddings']})
        if args.device == 'auto':args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if args.device == 'cuda' and not torch.cuda.is_available():parser.error('CUDA unavailable.')
    atomic_json(output/'runtime_packages.json',dict(packages=packages,device=args.device))
    training_identity = dict(input_sha256=plan['input_sha256'],preparation=prep,packages=packages,
        training_sources={name:bench.digest(ROOT/name) for name in ['strong_experiment/bank.py','strong_experiment/models.py']})
    fingerprint = hashlib.sha256(json.dumps(training_identity,sort_keys=True).encode()).hexdigest()
    atomic_json(output/'model_bank_identity.json',dict(fingerprint=fingerprint,identity=training_identity))
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(output/'run.log',encoding='utf-8')],force=True)
    train_args = Namespace(**vars(args),seed=args.base_seed,train_budget=50000,sample_per_month=0)
    banks = {}
    bank_provenance={}
    with threadpool_limits(limits=args.jobs):
        for c in cutoffs:
            for family in args.models:
                logging.info('BANK cutoff=%s family=%s',c,family)
                banks[c,family] = fit_bank(frame,family,'full',c,train_args,args.output_dir/'model_bank',fingerprint)
                scores,metadata=banks[c,family]
                signature=metadata['signature']
                if (signature['source']!=fingerprint or signature['seed']!=args.base_seed
                    or signature['cutoff']!=c or signature['family']!=family
                    or metadata['train_last_month']>c-2 or metadata['tuning_month']!=c-1):
                    raise ValueError('Bank source or temporal signature mismatch.')
                np.testing.assert_array_equal(scores.row_id,frame.index[frame.month>=c-1])
                if not np.isfinite(scores.probability).all() or not scores.probability.between(0,1).all():
                    raise ValueError('Nonfinite or out-of-range bank probabilities.')
                cache_id=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:20]
                cache_folder=args.output_dir/'model_bank'/cache_id
                bank_provenance[f'{c}:{family}']=dict(cache_id=cache_id,
                    scores_sha256=bench.digest(cache_folder/'scores.parquet'),
                    metadata_sha256=bench.digest(cache_folder/'metadata.json'))
        atomic_json(output/'bank_provenance.json',bank_provenance)
        for c in sorted({w[2] for w in windows}):
            pool = {'current_'+m:banks[c,m][0].set_index('row_id').probability for m in args.models}
            if c != 2:pool.update({'initial_'+m:banks[2,m][0].set_index('row_id').probability for m in args.models})
            names = list(pool)
            _,h = split_indices(frame.index[frame.month == c-1],args.base_seed+c)
            u,q = split_indices(frame.index[frame.month == c],args.base_seed+1000+c)
            ids = dict(past=h,cal=u,threshold=q)
            matrices = {key:np.column_stack([s.loc[indices].to_numpy() for s in pool.values()]) for key,indices in ids.items()}
            for seed in args.selection_seeds:
                for cost in args.costs:
                    folder = output/'tasks'/f'c{c}_seed{seed}_cost{cost:g}';folder.mkdir(parents=True,exist_ok=True)
                    if (folder/'SUCCESS.json').is_file():
                        check = json.loads((folder/'SUCCESS.json').read_text())
                        if all(bench.digest(folder/n) == check[k] for n,k in [('metrics.csv','metrics_sha256'),('selection.json','selection_sha256')]):continue
                        raise ValueError('Changed checkpoint: '+str(folder))
                    models,detail = fit_review_models(matrices['past'],y[h],matrices['cal'],y[u],seed+c,cost,bench.calibrate,bench.core.choose_threshold,progress=logging.info)
                    add_individual_controls(models,names,args.models,c)
                    detail.update(cutoff=c,selection_seed=seed,base_seed=args.base_seed,expert_names=names)
                    atomic_json(folder/'selection.json',detail)
                    rows = []
                    for d,t,_ in [w for w in windows if w[2] == c]:
                        tid = frame.index[frame.month == t].to_numpy()
                        matrices['test'] = np.column_stack([s.loc[tid].to_numpy() for s in pool.values()])
                        labels = {key:y[index] for key,index in ids.items()};labels['test'] = y[tid]
                        scored = score_review_models(models,matrices,labels,cost,bench.calibrate,bench.core.choose_threshold)
                        for row in scored:row.update(dataset=args.dataset_name,selection_seed=seed,base_seed=args.base_seed,delay=d,month=t,cutoff=c,fn_cost=cost)
                        rows.extend(scored)
                    pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False)
                    atomic_json(folder/'SUCCESS.json',dict(complete=True,metrics_sha256=bench.digest(folder/'metrics.csv'),selection_sha256=bench.digest(folder/'selection.json')))
                    summarize(output,windows)
    status['complete'] = True;atomic_json(output/'status.json',status)
    logging.info('Finished stream evaluation. Source independence remains a researcher verification task.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
