"""Collect complete, environment-matched Elliptic base runs with nested update folds."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-seeds',nargs='+',type=int,default=[42,7,123])
    parser.add_argument('--output-dir',type=Path,default=ROOT/'results/elliptic_training_summary')
    args=parser.parse_args()
    if not args.base_seeds or len(set(args.base_seeds))!=len(args.base_seeds):
        parser.error('Use unique base seeds.')
    packages={name:importlib.metadata.version(name) for name in
        ['numpy','pandas','scipy','scikit-learn','lightgbm','xgboost','catboost','tabm','torch','rtdl-num-embeddings']}
    sources=[];frames=[];missing=[];identities=[]
    for seed in args.base_seeds:
        eligible=[]
        for path in (ROOT/'results/review_new_stream').glob('*/plan.json'):
            run=path.parent
            if not all((run/name).is_file() for name in
                ['status.json','summary.csv','bank_provenance.json','runtime_packages.json','model_bank_identity.json']):
                continue
            plan=json.loads(path.read_text(encoding='utf-8'));options=plan['options']
            status=json.loads((run/'status.json').read_text(encoding='utf-8'))
            runtime=json.loads((run/'runtime_packages.json').read_text(encoding='utf-8'))['packages']
            if (options['dataset_name']!='Elliptic_local93_v1' or options['base_seed']!=seed
                or options['trials']!=20 or options['tabm_trials']!=4
                or options['costs']!=[20.] or options['delays']!=[0,1]
                or options['test_periods']!=[4,5,6]
                or options['selection_seeds']!=[42,7,123,2025,2026]
                or not status['complete'] or status['prepare_only'] or runtime!=packages):
                continue
            data=pd.read_csv(run/'summary.csv',float_precision='round_trip')
            if len(data)!=260 or not data.complete_test_coverage.all() or not (data.n==21357).all():
                continue
            provenance=json.loads((run/'bank_provenance.json').read_text(encoding='utf-8'))
            if len(provenance)!=16:continue
            for item in provenance.values():
                bank=run.parent/'model_bank'/item['cache_id']
                assert digest(bank/'scores.parquet')==item['scores_sha256']
                assert digest(bank/'metadata.json')==item['metadata_sha256']
                assert json.loads((bank/'metadata.json').read_text(encoding='utf-8'))['signature']['seed']==seed
            for name,h in plan['sources'].items():assert digest(run/'source_snapshot'/name)==h
            eligible.append((path,data))
        if not eligible:
            missing.append(seed);continue
        path,data=max(eligible,key=lambda item:item[0].stat().st_mtime)
        identity=json.loads((path.parent/'model_bank_identity.json').read_text(encoding='utf-8'))['identity']
        identities.append(identity)
        data['base_seed']=seed;frames.append(data)
        sources.append(dict(base_seed=seed,run=str(path.parent),summary_sha256=digest(path.parent/'summary.csv')))
    if identities and any(x!=identities[0] for x in identities[1:]):
        raise ValueError('Training source/data/environment identity differs across base seeds.')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    status=dict(complete_requested_seeds=not missing,full_frozen_grid_complete=not missing and set(args.base_seeds)=={42,7,123},
        requested_base_seeds=args.base_seeds,missing_base_seeds=missing,sources=sources,packages=packages,
        repetition_unit='independent base seed; update folds averaged within seed')
    (args.output_dir/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    if frames:
        data=pd.concat(frames,ignore_index=True);data.to_csv(args.output_dir/'nested_results.csv',index=False)
        base=data.groupby(['base_seed','delay','fn_cost','method']).agg(
            cost=('cost_per_1000','mean'),update_fold_sd=('cost_per_1000','std'),
            fp=('false_positives','mean'),fn=('false_negatives','mean')).reset_index()
        base.to_csv(args.output_dir/'base_seed_results.csv',index=False)
        base.groupby(['delay','fn_cost','method']).agg(n_base_seeds=('base_seed','nunique'),
            mean_cost=('cost','mean'),between_base_sd=('cost','std')).reset_index().to_csv(
                args.output_dir/'between_base_summary.csv',index=False)
    print(json.dumps(status,indent=2),flush=True)
    return 0 if not missing else 2


if __name__=='__main__':raise SystemExit(main())
