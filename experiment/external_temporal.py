"""An independent-source temporal fraud benchmark with explicit input schema.

Only runs when a real input file is supplied. No synthetic fallback, invented
demographics, automatic downloads, or automatic external-validity claim.
"""
import argparse
import ast
from argparse import Namespace
import hashlib
import importlib.metadata
import inspect
import json
import logging
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from run_cached_improvement import ROOT, bench
from bank import atomic_json, fit_bank, split_indices
from anchored_ensemble import Combination, fit_update, predict_model
from paper_evidence import atomic_csv


def prepare_data(path, label_col, time_col, time_kind, periods, drop_cols, drop_exact_duplicates=False):
    raw = pd.read_parquet(path) if path.suffix.lower() == '.parquet' else pd.read_csv(path)
    original_rows = len(raw)
    if drop_exact_duplicates:
        # Fixed before observing performance. Include time: only identical raw rows.
        # Preserve original indices for the auditable source-row mapping.
        raw = raw.drop_duplicates(keep='first')
    if label_col == time_col or not {label_col, time_col}.issubset(raw):
        raise ValueError('Distinct label/time columns must exist in the supplied file.')
    if len(set(drop_cols)) != len(drop_cols) or set(drop_cols)-set(raw.columns):
        raise ValueError('Every --drop-cols name must exist and appear only once.')
    y = pd.to_numeric(raw[label_col], errors='raise')
    if y.isna().any() or not y.isin([0, 1]).all() or y.nunique() != 2:
        raise ValueError('Labels must contain both 0 and 1 without missing values.')
    if time_kind == 'datetime':
        dates = pd.to_datetime(raw[time_col], errors='raise', utc=True)
        if dates.isna().any():
            raise ValueError('Time column contains missing timestamps.')
        # Relative seconds are enough for chronological partitions; not a feature.
        order_time = (dates-dates.min()).dt.total_seconds()
    else:
        order_time = pd.to_numeric(raw[time_col], errors='raise')
        if not np.isfinite(order_time).all():
            raise ValueError('Numeric time values must be finite.')
    if periods < 8 or order_time.nunique() < periods:
        raise ValueError('At least8 time periods/distinct time values are required for this protocol.')
    # Offline chronological quantile splits use timestamps only, never labels.
    bins, edges = pd.qcut(order_time, q=periods, labels=False, retbins=True, duplicates='drop')
    if bins.nunique() != periods:
        raise ValueError('Tied timestamps collapse period boundaries. Use a finer time field or fewer periods (>=8).')
    features = raw.drop(columns=list(dict.fromkeys([label_col, time_col]+drop_cols))).copy()
    if not len(features.columns) or {'month', 'fraud_bool'} & set(features.columns):
        raise ValueError('Need features; rename/drop feature columns named month or fraud_bool (reserved internal names).')
    order = np.argsort(order_time.to_numpy(), kind='stable')
    frame = features.iloc[order].reset_index(drop=True)
    frame['fraud_bool'] = y.iloc[order].to_numpy(dtype=int)
    frame['month'] = bins.iloc[order].to_numpy(dtype=int)
    mapping = pd.DataFrame(dict(sorted_row=np.arange(len(frame)), source_row=raw.index.to_numpy()[order],
                                relative_time=order_time.iloc[order].to_numpy(), period=frame.month))
    metadata = dict(label_column=label_col, time_column=time_col, time_kind=time_kind,
                    time_periods=periods, period_edges=edges.tolist(), removed_columns=[label_col, time_col]+drop_cols,
                    feature_names=list(features.columns), n=len(frame), original_rows=original_rows,
                    exact_duplicates_removed=original_rows-len(raw), drop_exact_duplicates=drop_exact_duplicates,
                    partition='offline chronological timestamp quantiles; equal timestamps stay together; not calendar months',
                    delay_unit='time-quantile period, not necessarily a month',
                    demographics='no fabricated age or fairness subgroup field')
    return frame, mapping, metadata


def metrics(y, probability, threshold, cost):
    if set(np.unique(y)) != {0, 1}:
        raise ValueError('Each evaluation period needs both classes.')
    prediction = probability >= threshold
    fp, fn = int(np.sum(prediction & (y == 0))), int(np.sum(~prediction & (y == 1)))
    return dict(n=len(y), n_frauds=int(y.sum()), false_positives=fp, false_negatives=fn,
                cost_per_1000=1000*(fp+cost*fn)/len(y), pr_auc=float(average_precision_score(y, probability)),
                roc_auc=float(roc_auc_score(y, probability)), brier=float(brier_score_loss(y, probability)),
                recall=float(prediction[y == 1].mean()), fpr=float(prediction[y == 0].mean()), threshold=float(threshold))


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-file', type=Path, required=True)
    parser.add_argument('--dataset-name', required=True)
    parser.add_argument('--label-col', required=True)
    parser.add_argument('--time-col', required=True)
    parser.add_argument('--time-kind', choices=['numeric', 'datetime'], required=True)
    parser.add_argument('--drop-cols', nargs='*', default=[])
    parser.add_argument('--drop-exact-duplicates', action='store_true')
    parser.add_argument('--periods', type=int, default=8)
    parser.add_argument('--test-periods', type=int, nargs='+', default=[5, 6, 7])
    parser.add_argument('--delays', type=int, nargs='+', default=[0, 1])
    parser.add_argument('--models', nargs='+', choices=['lightgbm', 'xgboost', 'catboost', 'tabm'],
                        default=['lightgbm', 'xgboost', 'catboost', 'tabm'])
    parser.add_argument('--trials', type=int, default=20)
    parser.add_argument('--tabm-trials', type=int, default=4)
    parser.add_argument('--max-trees', type=int, default=2000)
    parser.add_argument('--max-epochs', type=int, default=80)
    parser.add_argument('--tree-patience', type=int, default=100)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--costs', type=float, nargs='+', default=[20.])
    parser.add_argument('--prepare-only', action='store_true', help='Validate and describe the input; do not train any model.')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'results'/'external_temporal')
    args = parser.parse_args()
    if not args.data_file.is_file() or args.data_file.suffix.lower() not in ['.csv', '.parquet']:
        parser.error('--data-file must be an existing CSV/parquet.')
    if min(args.trials, args.tabm_trials, args.max_trees, args.max_epochs, args.tree_patience, args.patience, args.jobs) < 1:
        parser.error('Training budgets and thread counts must be positive.')
    if args.seed < 0 or args.seed >= 2**31:
        parser.error('Use a nonnegative seed below 2**31.')
    if not args.costs or any(not np.isfinite(cost) or cost <= 0 for cost in args.costs):
        parser.error('Costs must be positive finite values.')
    if len(args.models) != len(set(args.models)) or len(args.costs) != len(set(args.costs)):
        parser.error('Do not repeat a model or cost.')
    if not args.test_periods or not args.delays or any(delay < 0 for delay in args.delays):
        parser.error('Need test periods and nonnegative delays.')
    if len(args.test_periods) != len(set(args.test_periods)) or len(args.delays) != len(set(args.delays)):
        parser.error('Do not repeat a test period or delay.')
    if any(period < 0 or period >= args.periods for period in args.test_periods):
        parser.error('Test periods must fall inside the requested chronological partition.')
    windows = [(delay, period, period-delay-1) for delay in args.delays for period in args.test_periods]
    if any(cutoff < 2 for _, _, cutoff in windows):
        parser.error('Each test needs enough earlier train/tune/calibration history.')
    try:
        frame, mapping, preparation = prepare_data(args.data_file, args.label_col, args.time_col, args.time_kind,
                                                    args.periods, args.drop_cols, args.drop_exact_duplicates)
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    required = set([0, 1, 2])|{value for _, period, cutoff in windows for value in [cutoff-2, cutoff-1, cutoff, period]}
    for period in required:
        labels = frame.loc[frame.month == period, 'fraud_bool']
        if len(labels) < 30 or labels.nunique() != 2 or labels.value_counts().min() < 8:
            parser.error(f'Period{period} needs enough examples of both classes (>=8/class). Change the protocol before training.')
    cutoffs = sorted({2}|{cutoff for _, _, cutoff in windows})
    for cutoff in cutoffs:
        tune_ids, past_ids = split_indices(frame.index[frame.month == cutoff-1], args.seed+cutoff)
        cal_ids, threshold_ids = split_indices(frame.index[frame.month == cutoff], args.seed+1000+cutoff)
        for name, indices in [('tune', tune_ids), ('past', past_ids), ('calibrate', cal_ids), ('threshold', threshold_ids)]:
            counts = frame.loc[indices, 'fraud_bool'].value_counts()
            if len(counts) != 2 or counts.min() < (3 if name == 'calibrate' else 1):
                parser.error(f'Cutoff{cutoff} {name} split lacks enough classes for the frozen protocol. Stop before training.')
    source_paths = [Path(__file__), ROOT/'experiment'/'anchored_ensemble.py', ROOT/'experiment'/'paper_evidence.py',
                    ROOT/'strong_experiment'/'bank.py', ROOT/'strong_experiment'/'models.py',
                    ROOT/'strong_experiment'/'run_benchmark.py', ROOT/'strong_experiment'/'decision.py',
                    ROOT/'experiment'/'run.py']
    if args.dataset_name == 'ULB2013_official_v3':
        source_paths += [ROOT/'experiment'/'run_ulb_external.py', ROOT/'research_v2'/'protocol_external_ulb.md']
    distributions = ['numpy', 'pandas', 'scipy', 'scikit-learn']+args.models
    if 'tabm' in args.models:
        distributions += ['torch', 'rtdl-num-embeddings']
    packages = {name: importlib.metadata.version(name) for name in distributions}
    options = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}
    config = dict(options=options, preparation=preparation, input_sha256=bench.digest(args.data_file), packages=packages,
                  python=platform.python_version(), platform=platform.platform(),
                  sources={str(path.relative_to(ROOT)): bench.digest(path) for path in source_paths},
                  model_library='one unrestricted-history expert per declared model family; not the BAF15-expert library',
                  base_seed=args.seed, source_independence_verified=False,
                  scope='new data source must be verified by researcher; timestamps are held out chronologically; not automatic SOTA')
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    output = args.output_dir/digest
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output/'plan.json', config)
    atomic_csv(mapping, output/'row_mapping.csv')
    atomic_csv(frame.groupby('month').fraud_bool.agg(['size', 'sum', 'mean']).reset_index().rename(columns={'month': 'period'}), output/'data_by_period.csv')
    for source in source_paths:
        target = output/'source_snapshot'/source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(output/'run.log', encoding='utf-8')], force=True)
    logging.info('OUTPUT %s', output)
    if args.prepare_only:
        atomic_json(output/'status.json', dict(complete=True, prepare_only=True, model_training_performed=False,
                                              external_confirmation=False, message='Input preparation only, no performance results.'))
        logging.info('Preparation only completed. No model trained; inspect data_by_period.csv and row_mapping.csv.')
        return 0
    train_args = Namespace(**vars(args), train_budget=50000, sample_per_month=0)
    if 'tabm' in args.models:
        import torch
        if args.device == 'auto':
            train_args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if train_args.device == 'cuda' and not torch.cuda.is_available():
            parser.error('CUDA unavailable; use --device cpu or auto.')
    logging.info('Maximum requested base fits: %s tree trials + %s TabM trials, before cache reuse. Separate external model bank.',
                 len(cutoffs)*sum(model != 'tabm' for model in args.models)*args.trials,
                 len(cutoffs)*(args.tabm_trials if 'tabm' in args.models else 0))
    # A change to reporting or the meta update must not retrain the base library.
    training_identity = dict(input_sha256=config['input_sha256'], preparation=preparation, packages=packages,
                             prepared_order_sha256=hashlib.sha256(mapping.source_row.to_numpy().tobytes()).hexdigest(),
                             preparation_function=ast.dump(ast.parse(inspect.getsource(prepare_data))),
                             training_sources={name: bench.digest(ROOT/name) for name in
                                               ['strong_experiment/bank.py', 'strong_experiment/models.py']})
    fingerprint = hashlib.sha256(json.dumps(training_identity, sort_keys=True).encode()).hexdigest()
    atomic_json(output/'model_bank_identity.json', dict(fingerprint=fingerprint, identity=training_identity))
    atomic_json(output/'status.json', dict(complete=False, running=True, prepare_only=False,
                                          message='External base model training/evaluation in progress; rerun same command to resume cached trials.'))
    banks, rows, fits = {}, [], {}
    started = time.perf_counter()
    with threadpool_limits(limits=args.jobs):
        for cutoff in cutoffs:
            for family in args.models:
                logging.info('BANK START cutoff=%s family=%s (%s/%s)', cutoff, family, len(banks)+1, len(cutoffs)*len(args.models))
                banks[(cutoff, family)] = fit_bank(frame, family, 'full', cutoff, train_args,
                                                   args.output_dir/'model_bank', fingerprint)
                logging.info('BANK DONE %s/%s elapsed %.1f minutes (including any cached banks)',
                             len(banks), len(cutoffs)*len(args.models), (time.perf_counter()-started)/60)
        y = frame.fraud_bool.to_numpy(dtype=int)
        initial = {name: banks[(2, name)][0].set_index('row_id').probability for name in args.models}
        _, initial_meta = split_indices(frame.index[frame.month == 1], args.seed+2)
        frozen_name = max(initial, key=lambda name: average_precision_score(y[initial_meta], initial[name].loc[initial_meta]))
        frozen_cal_ids, frozen_threshold_ids = split_indices(frame.index[frame.month == 2], args.seed+1002)
        for delay, period, cutoff in windows:
            pool = {'current_'+family: banks[(cutoff, family)][0].set_index('row_id').probability for family in args.models}
            if cutoff != 2:
                pool.update({'initial_'+family: initial[family] for family in args.models})
            names = list(pool)
            _, past_ids = split_indices(frame.index[frame.month == cutoff-1], args.seed+cutoff)
            cal_ids, threshold_ids = split_indices(frame.index[frame.month == cutoff], args.seed+1000+cutoff)
            test_ids = frame.index[frame.month == period].to_numpy()
            matrix = {key: np.column_stack([series.loc[indices].to_numpy() for series in pool.values()])
                      for key, indices in [('past', past_ids), ('cal', cal_ids), ('threshold', threshold_ids), ('test', test_ids)]}
            for cost in args.costs:
                if (cutoff, cost) not in fits:
                    old, old_detail = bench.select_methods(matrix['past'], y[past_ids], args.seed+cutoff,
                                                           'cost', cost, .05, bench.core.choose_threshold, split_indices)
                    models, detail = fit_update(matrix['past'], y[past_ids], matrix['cal'], y[cal_ids], args.seed+cutoff, cost,
                                                bench.calibrate, bench.core.choose_threshold, progress=logging.info)
                    models.update({name: Combination('probability', weights) for name, weights in old.items()})
                    models.update({'current_'+family: Combination('probability', np.eye(len(names))[index])
                                   for index, family in enumerate(args.models)})
                    detail['original_control_selection'] = old_detail
                    detail['row_partitions'] = {key: dict(n=len(indices), n_frauds=int(y[indices].sum()),
                                                          ids_sha256=hashlib.sha256(np.asarray(indices).tobytes()).hexdigest())
                                                for key, indices in [('past', past_ids), ('calibrate', cal_ids), ('threshold', threshold_ids)]}
                    detail['base_model_caches'] = {family: banks[(cutoff, family)][1] for family in args.models}
                    fits[(cutoff, cost)] = models, detail
                models, detail = fits[(cutoff, cost)]
                atomic_json(output/f'selection_cutoff{cutoff}_cost{cost:g}.json', dict(expert_names=names, **detail))
                for name in list(models)+['initial_best_frozen']:
                    frozen = name == 'initial_best_frozen'
                    if frozen:
                        series = initial[frozen_name]
                        raw_cal, raw_threshold, raw_test = [series.loc[indices].to_numpy() for indices in [frozen_cal_ids, frozen_threshold_ids, test_ids]]
                    else:
                        raw_cal, raw_threshold, raw_test = [predict_model(models[name], matrix[key]) for key in ['cal', 'threshold', 'test']]
                    (threshold_probability, probability), calibration = bench.calibrate(raw_cal, y[frozen_cal_ids if frozen else cal_ids], [raw_threshold, raw_test])
                    threshold = bench.core.choose_threshold(y[frozen_threshold_ids if frozen else threshold_ids], threshold_probability, 'cost', .05, cost)
                    row = dict(dataset=args.dataset_name, seed=args.seed, delay_periods=delay, test_period=period,
                               cutoff_period=cutoff, fn_cost=cost, method=name, calibration_kind=calibration['kind'])
                    row.update(metrics(y[test_ids], probability, threshold, cost))
                    rows.append(row)
                atomic_csv(pd.DataFrame(rows), output/'metrics.csv')
                logging.info('EVALUATED external dataset=%s delay_periods=%s test_period=%s cost=%s', args.dataset_name, delay, period, cost)
    data = pd.DataFrame(rows)
    summary = []
    for (delay, cost, method), group in data.groupby(['delay_periods', 'fn_cost', 'method']):
        summary.append(dict(delay_periods=int(delay), fn_cost=float(cost), method=method,
                            test_periods=','.join(map(str, sorted(group.test_period.unique()))), n=int(group.n.sum()),
                            cost_per_1000=float(1000*(group.false_positives+cost*group.false_negatives).sum()/group.n.sum()),
                            ap_period_mean=float(group.pr_auc.mean())))
    atomic_csv(pd.DataFrame(summary), output/'summary.csv')
    atomic_json(output/'status.json', dict(complete=True, metric_rows=len(rows), prepare_only=False,
                                          elapsed_seconds=time.perf_counter()-started, source_independence_verified=False,
                                          global_sota_claim=False, base_model_training_included=True))
    logging.info('FINISHED %s', output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
