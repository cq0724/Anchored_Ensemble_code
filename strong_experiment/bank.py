"""Temporal hyperparameter search with resumable author-library model fits."""
import hashlib
import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from models import NativeTree, OfficialTabM, parameter_list


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def split_indices(indices, seed=1543):
    indices = np.asarray(indices)
    order = np.random.default_rng(seed).permutation(indices)
    return order[::2], order[1::2]


def cohort_indices(df, cutoff, regime, budget, seed):
    end = cutoff-2
    if regime == 'full':
        # Explicit unrestricted-history control: do not weaken strong baselines
        # by forcing them to the fixed-budget ablation's sample cap.
        return df.index[df.month <= end].to_numpy()
    mask = (df.month == end) if regime == 'recent' else ((df.month <= end) & (df.month >= max(0, end-3)))
    candidates = df.index[mask].to_numpy()
    if len(candidates) < budget:
        raise ValueError(f'Need exactly {budget} training rows, but {regime} at cutoff {cutoff} has {len(candidates)}. Reduce --train-budget explicitly; no automatic unequal-budget fallback.')
    return np.sort(np.random.default_rng(seed).choice(candidates, budget, replace=False))


def fit_bank(df, family, regime, cutoff, args, root, fingerprint):
    ids = cohort_indices(df, cutoff, regime, args.train_budget, args.seed)
    tuning_ids, _ = split_indices(df.index[df.month == cutoff-1], args.seed+cutoff)
    features = [c for c in df if c not in ['month', 'fraud_bool']]
    y = df.fraud_bool.to_numpy(dtype=int)
    for name, part in [('training', ids), ('hyperparameter validation', tuning_ids)]:
        if len(part) < 20 or len(np.unique(y[part])) < 2:
            raise ValueError(f'{name} has insufficient data/classes.')
    count = args.tabm_trials if family == 'tabm' else args.trials
    signature = dict(source=fingerprint, family=family, cutoff=cutoff, train_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                     tune_ids_sha256=hashlib.sha256(tuning_ids.tobytes()).hexdigest(), trials=count,
                     seed=args.seed, max_trees=args.max_trees, max_epochs=args.max_epochs, patience=args.patience,
                     tree_patience=getattr(args, 'tree_patience', args.patience), jobs=args.jobs, device=args.device)
    cache_id = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
    folder = root/cache_id
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'SUCCESS.json').exists():
        logging.info('CACHE %s/%s cutoff %s', family, regime, cutoff)
        return pd.read_parquet(folder/'scores.parquet'), json.loads((folder/'metadata.json').read_text())
    manifest = folder/'search.json'
    state = json.loads(manifest.read_text()) if manifest.exists() else dict(trials=[], best_trial=None, best_ap=None)
    configs = parameter_list(family, count, args.seed)
    for trial in range(len(state['trials']), count):
        parameters = configs[trial]
        estimator = (OfficialTabM(parameters, args.seed+trial, args.max_epochs, args.patience, args.jobs, args.device)
                     if family == 'tabm' else NativeTree(family, parameters, args.seed+trial, args.max_trees, args.jobs, getattr(args, 'tree_patience', args.patience)))
        start = time.perf_counter()
        estimator.fit(df.loc[ids, features], y[ids], df.loc[tuning_ids, features], y[tuning_ids])
        p = estimator.predict(df.loc[tuning_ids, features])
        ap = float(average_precision_score(y[tuning_ids], p))
        record = dict(trial=trial, validation_ap=ap, fit_seconds=time.perf_counter()-start,
                      parameters=parameters, best_iteration=estimator.best_iteration)
        if state['best_ap'] is None or ap > state['best_ap']:
            model_file = folder/f'best_trial_{trial}.joblib'
            joblib.dump(estimator, model_file)
            state['best_ap'], state['best_trial'] = ap, trial
        state['trials'].append(record)
        atomic_json(manifest, state)
        logging.info('HPO %s/%s cutoff=%s trial=%s/%s validation AP=%.5f', family, regime, cutoff, trial+1, count, ap)
        del estimator
    best = joblib.load(folder/f'best_trial_{state["best_trial"]}.joblib')
    prediction_ids = df.index[df.month >= cutoff-1].to_numpy()
    scores = pd.DataFrame({'row_id': prediction_ids, 'probability': best.predict(df.loc[prediction_ids, features])})
    scores.to_parquet(folder/'scores.parquet', index=False)
    metadata = dict(signature=signature, best_trial=state['best_trial'], validation_ap=state['best_ap'],
                    best_parameters=configs[state['best_trial']], n_train=len(ids),
                    train_first_month=int(df.loc[ids, 'month'].min()), train_last_month=int(df.loc[ids, 'month'].max()),
                    tuning_month=cutoff-1, model_family=family, cache=str(folder.resolve()),
                    total_fit_seconds=sum(t['fit_seconds'] for t in state['trials']))
    atomic_json(folder/'metadata.json', metadata)
    atomic_json(folder/'SUCCESS.json', {'complete': True})
    return scores, metadata
