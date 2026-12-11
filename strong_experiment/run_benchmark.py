"""Strong-baseline development benchmark, not a global-SOTA certification."""
import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'experiment'))
import run as core
from data_access import resolve_paths
from bank import atomic_json, fit_bank, split_indices
from decision import select_methods

PROPOSED = 'proposed_temporal_risk_ensemble'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def calibrate(p, y, targets):
    try:
        model = core.Platt().fit(p, y)
        return [model.predict(x) for x in targets], dict(kind='platt', coefficient=float(model.model.coef_[0, 0]), intercept=float(model.model.intercept_[0]))
    except ValueError as exc:
        # Same predetermined fallback for all methods; never selected on test performance.
        if 'slope' not in str(exc):
            raise
        return targets, dict(kind='identity_nonpositive_historical_slope', coefficient=1., intercept=0.)


def summarize(folder):
    files = list(folder.glob('tasks/*/metrics.csv'))
    if not files:
        return
    data = pd.concat([pd.read_csv(p, float_precision='round_trip') for p in files], ignore_index=True)
    data.to_csv(folder/'all_metrics.csv', index=False)
    keys = ['dataset', 'delay', 'seed', 'scenario', 'method']
    rows = []
    for key, group in data.groupby(keys):
        key = tuple(value.item() if isinstance(value, np.generic) else value for value in key)
        record = dict(zip(keys, key))
        record['test_months'] = ','.join(map(str, sorted(group.month.unique())))
        record['n'] = int(group.n.sum())
        record['cost_per_1000'] = float(1000*(group.false_positives+group.fn_cost*group.false_negatives).sum()/group.n.sum())
        for metric in ['pr_auc', 'raw_pr_auc', 'brier', 'fpr_gap']:
            record[metric+'_month_mean'] = float(group[metric].mean())
        pos = group.n*group.fraud_rate
        neg = group.n-pos
        record['recall'] = float((group.recall*pos).sum()/pos.sum())
        record['fpr'] = float((group.fpr*neg).sum()/neg.sum())
        rows.append(record)
    summary = pd.DataFrame(rows)
    summary.to_csv(folder/'summary.csv', index=False)
    comparisons = []
    for key, group in summary.groupby(['dataset', 'delay', 'seed', 'scenario']):
        key = tuple(value.item() if isinstance(value, np.generic) else value for value in key)
        ours = group[group.method == PROPOSED]
        baselines = group[group.method != PROPOSED]
        if ours.empty or baselines.empty:
            continue
        candidate = ours.iloc[0]
        reference = baselines.loc[baselines.cost_per_1000.idxmin()]
        regret = candidate.cost_per_1000/reference.cost_per_1000-1 if reference.cost_per_1000 else None
        comparisons.append(dict(zip(['dataset', 'delay', 'seed', 'scenario'], key),
                                proposed_cost=candidate.cost_per_1000, best_observed_baseline=reference.method,
                                baseline_cost=reference.cost_per_1000, relative_cost_regret=regret,
                                within_2_percent=bool(regret <= .02) if regret is not None else bool(candidate.cost_per_1000 == 0),
                                proposed_ap=candidate.pr_auc_month_mean,
                                highest_baseline_ap=float(baselines.pr_auc_month_mean.max())))
    pd.DataFrame(comparisons).to_csv(folder/'gap_to_strongest_tested_baseline.csv', index=False)
    primary = [r for r in comparisons if r['scenario'] == 'cost_20']
    atomic_json(folder/'target_status.json', dict(
        definition='Descriptive cost gap <=2% against best observed included baseline, primary FN/FP=20. Not global SOTA, not noninferiority inference.',
        primary_conditions=len(primary), primary_within_2_percent=sum(r['within_2_percent'] for r in primary),
        primary_conditions_detail=primary))


def evaluate_task(df, dataset, seed, delay, args, banks, task):
    y = df.fraud_bool.to_numpy(dtype=int)
    ages = df.customer_age.to_numpy()
    initial = 2
    regimes = getattr(args, 'regimes', ['pooled', 'recent'])
    names = [f'{family}_{regime}' for family in args.models for regime in regimes]
    old = {name: banks[(initial, name)][0].set_index('row_id').probability for name in names}
    _, initial_meta = split_indices(df.index[df.month == 1], seed+2)
    old_matrix = np.column_stack([old[name].loc[initial_meta].to_numpy() for name in names])
    static_name = names[int(np.argmax([average_precision_score(y[initial_meta], old_matrix[:, i]) for i in range(len(names))]))]
    static_cal_ids, static_threshold_ids = split_indices(df.index[df.month == 2], seed+1002)
    rows = []
    selections = []
    rules = [(f'cost_{c:g}', 'cost', c, .05) for c in args.costs]+[(f'fpr_{f:g}', 'fpr', 20., f) for f in args.fprs]
    for month in args.test_months:
        cutoff = month-delay-1
        if cutoff < initial:
            raise ValueError('Requested test uses labels before initial training/validation protocol.')
        current = {name: banks[(cutoff, name)][0].set_index('row_id').probability for name in names}
        pool = {f'current_{name}': current[name] for name in names}
        if cutoff != initial:
            pool.update({f'initial_{name}': old[name] for name in names})
        expert_names = list(pool)
        _, meta_ids = split_indices(df.index[df.month == cutoff-1], seed+cutoff)
        cal_ids, threshold_ids = split_indices(df.index[df.month == cutoff], seed+1000+cutoff)
        test_ids = df.index[df.month == month].to_numpy()
        for label, ids in [('meta', meta_ids), ('calibration', cal_ids), ('threshold', threshold_ids), ('test', test_ids)]:
            if len(np.unique(y[ids])) < 2:
                raise ValueError(f'{label} month {month} has only one class.')
        matrices = {key: np.column_stack([series.loc[ids].to_numpy() for series in pool.values()])
                    for key, ids in [('meta', meta_ids), ('cal', cal_ids), ('threshold', threshold_ids), ('test', test_ids)]}
        if args.save_scores:
            pd.DataFrame({'row_id': test_ids, 'label': y[test_ids], 'customer_age': ages[test_ids],
                          **{name: matrices['test'][:, i] for i, name in enumerate(expert_names)}}).to_parquet(task/f'experts_month{month}.parquet', index=False)
        for scenario, policy, cost, fpr in rules:
            controls, detail = select_methods(matrices['meta'], y[meta_ids], seed+cutoff,
                                              policy, cost, fpr, core.choose_threshold, split_indices)
            methods = {f'current_{name}': np.eye(len(expert_names))[expert_names.index(f'current_{name}')] for name in names}
            methods.update(controls)
            methods['initial_best_frozen'] = None
            for method, weights in methods.items():
                frozen = weights is None
                used_cal = static_cal_ids if frozen else cal_ids
                used_threshold = static_threshold_ids if frozen else threshold_ids
                if frozen:
                    raw_cal = old[static_name].loc[used_cal].to_numpy()
                    raw_threshold = old[static_name].loc[used_threshold].to_numpy()
                    raw_test = old[static_name].loc[test_ids].to_numpy()
                    weights_dict = {f'initial_{static_name}': 1.}
                    training_sizes = {f'initial_{static_name}': banks[(initial, static_name)][1].get('n_train', args.train_budget)}
                else:
                    raw_cal = matrices['cal']@weights
                    raw_threshold = matrices['threshold']@weights
                    raw_test = matrices['test']@weights
                    weights_dict = {expert_names[i]: float(w) for i, w in enumerate(weights) if w != 0}
                    training_sizes = {}
                    for expert_name in weights_dict:
                        era, expert = expert_name.split('_', 1)
                        training_sizes[expert_name] = banks[(initial if era == 'initial' else cutoff, expert)][1].get('n_train', args.train_budget)
                (val_prob, probability), calibration = calibrate(raw_cal, y[used_cal], [raw_threshold, raw_test])
                threshold = core.choose_threshold(y[used_threshold], val_prob, policy, fpr, cost)
                row = dict(dataset=dataset, seed=seed, delay=delay, month=month, labeled_through=cutoff,
                           tuning_month=1 if frozen else cutoff-1, calibration_month=2 if frozen else cutoff,
                           threshold_month=2 if frozen else cutoff, scenario=scenario, policy=policy,
                           fn_cost=cost, target_fpr=fpr, method=method, fixed_cohort_budget=args.train_budget,
                           training_sizes=json.dumps(training_sizes, sort_keys=True),
                           tree_trials=args.trials, tabm_trials=args.tabm_trials,
                           train_last_month=0 if frozen else cutoff-2,
                           experts_used=sum(abs(w) > 1e-8 for w in weights_dict.values()), calibration_kind=calibration['kind'],
                           calibration_coefficient=calibration['coefficient'], calibration_intercept=calibration['intercept'],
                           raw_pr_auc=float(average_precision_score(y[test_ids], raw_test)),
                           exploratory=True, sampled=bool(args.sample_per_month),
                           weights=json.dumps(weights_dict, sort_keys=True))
                row.update(core.metrics(y[test_ids], probability, threshold, ages[test_ids], cost))
                rows.append(row)
            selections.append(dict(month=month, cutoff=cutoff, scenario=scenario, experts=expert_names,
                                   meta_month=cutoff-1, **detail))
        pd.DataFrame(rows).to_csv(task/'metrics.csv', index=False)
        atomic_json(task/'selection.json', selections)
        logging.info('EVALUATED %s seed=%s delay=%s month=%s: %s scenarios', dataset, seed, delay, month, len(rules))
    atomic_json(task/'SUCCESS.json', dict(complete=True, rows=len(rows)))


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=['Base'])
    parser.add_argument('--models', nargs='+', choices=['lightgbm', 'baf_lgbm', 'xgboost', 'catboost', 'tabm'], default=['baf_lgbm', 'lightgbm', 'xgboost', 'catboost'])
    parser.add_argument('--regimes', nargs='+', choices=['pooled', 'recent', 'full'], default=['pooled', 'recent'])
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'results'/'strong_benchmark')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--demo', action='store_true')
    parser.add_argument('--train-budget', type=int, default=50000)
    parser.add_argument('--trials', type=int, default=20)
    parser.add_argument('--tabm-trials', type=int, default=8)
    parser.add_argument('--max-trees', type=int, default=2000)
    parser.add_argument('--max-epochs', type=int, default=120)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--tree-patience', type=int, default=100)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seeds', nargs='+', type=int, default=[42])
    parser.add_argument('--delays', nargs='+', type=int, default=[0, 1])
    parser.add_argument('--test-months', nargs='+', type=int, default=[5, 6, 7])
    parser.add_argument('--costs', nargs='+', type=float, default=[10, 20, 50, 100])
    parser.add_argument('--fprs', nargs='*', type=float, default=[.01, .05, .1])
    parser.add_argument('--sample-per-month', type=int, default=0)
    parser.add_argument('--save-scores', action='store_true')
    args = parser.parse_args()
    if min(args.train_budget, args.trials, args.tabm_trials, args.max_trees, args.max_epochs, args.patience, args.tree_patience, args.jobs) < 1 or any(d < 0 for d in args.delays):
        parser.error('Budgets/iterations/jobs must be positive; delays non-negative.')
    if not args.costs or any(c <= 0 or not np.isfinite(c) for c in args.costs) or any(not 0 < f < 1 for f in args.fprs):
        parser.error('Invalid scenario grid.')
    for name in ['datasets', 'models', 'regimes', 'seeds', 'delays', 'test_months', 'costs', 'fprs']:
        values = getattr(args, name)
        if len(values) != len(set(values)):
            parser.error('Duplicate entries in --'+name.replace('_', '-'))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.demo:
        p = args.output_dir/'DEMO_NOT_BAF.csv'
        core.demo(p)
        paths = [p]
    else:
        paths = resolve_paths(args.datasets, args.data_dir, ROOT/'results', args.download)
    distributions = ['numpy', 'pandas', 'scikit-learn', 'scipy']+['lightgbm' if n == 'baf_lgbm' else n for n in args.models]
    packages = {name: importlib.metadata.version(name) for name in distributions}
    if 'tabm' in args.models:
        import torch
        packages.update({name: importlib.metadata.version(name) for name in ['torch', 'rtdl-num-embeddings']})
        if args.device == 'auto':
            args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if args.device == 'cuda' and not torch.cuda.is_available():
            parser.error('CUDA requested but unavailable; use --device cpu or auto.')
    source_paths = list(Path(__file__).parent.glob('*.py'))+[Path(__file__).parent/'sources.json', ROOT/'experiment'/'run.py', ROOT/'experiment'/'data_access.py']
    sources = {str(p.relative_to(ROOT)): digest(p) for p in source_paths}
    plan = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    plan.update(protocol='strong-baseline-v1', python=platform.python_version(), packages=packages, sources=sources,
                inputs=[dict(name=p.stem, sha256=digest(p)) for p in paths],
                initial_cutoff=2, primary_scenario='cost_20', near_best_margin=.02,
                status='development on previously inspected synthetic BAF; not a SOTA claim')
    run_id = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:16]+('_DEMO' if args.demo else '')
    folder = args.output_dir/run_id
    folder.mkdir(exist_ok=True)
    atomic_json(folder/'plan.json', plan)
    for source in source_paths:
        target = folder/'source_snapshot'/source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(source, target)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(folder/'run.log', encoding='utf-8')], force=True)
    # Trained banks are reusable when only the decision rule changes.
    bank_source = {key: value for key, value in sources.items() if not key.endswith(('decision.py', 'run_benchmark.py'))}
    failures = []
    with threadpool_limits(limits=args.jobs):
        for path in paths:
            df = core.read_data(path, args.sample_per_month, 42)
            for seed in args.seeds:
                args.seed = seed
                bank_fingerprint = hashlib.sha256(json.dumps(dict(sources=bank_source, packages=packages, input=digest(path), sample=args.sample_per_month), sort_keys=True).encode()).hexdigest()
                banks = {}
                cutoffs = sorted({2}|{month-delay-1 for month in args.test_months for delay in args.delays})
                try:
                    for cutoff in cutoffs:
                        if cutoff < 2:
                            raise ValueError('Need train/tune/threshold history: cutoff >=2.')
                        for family in args.models:
                            for regime in args.regimes:
                                banks[(cutoff, f'{family}_{regime}')] = fit_bank(df, family, regime, cutoff, args,
                                                                              args.output_dir/'model_bank', bank_fingerprint)
                    for delay in args.delays:
                        task = folder/'tasks'/f'{path.stem.replace(" ", "_")}_seed{seed}_delay{delay}'
                        task.mkdir(parents=True, exist_ok=True)
                        if (task/'SUCCESS.json').exists():
                            logging.info('SKIP completed %s', task.name)
                            continue
                        evaluate_task(df, path.stem, seed, delay, args, banks, task)
                        summarize(folder)
                except Exception as exc:
                    logging.exception('FAILED dataset=%s seed=%s', path.stem, seed)
                    failures.append(dict(dataset=path.stem, seed=seed, error=str(exc)))
                    atomic_json(folder/'failures.json', failures)
    summarize(folder)
    atomic_json(folder/'status.json', dict(complete=not failures, failures=failures))
    logging.info('FINISHED %s', folder)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
