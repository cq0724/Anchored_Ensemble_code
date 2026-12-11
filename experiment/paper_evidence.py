"""Checkpointed ablations/update-fold repeats on fixed, verified BAF scores."""
import argparse
import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from anchored_ensemble import Combination, predict_model
from cached_data import resolve_cached_base
from evidence_models import fit_evidence_models
from run_cached_improvement import ROOT, bench, choose_run, load_banks
from bank import atomic_json, split_indices
from evaluate_saved_scores import verify_evaluation_source

PROPOSED = 'proposed_anchored_update'
REFERENCES = ['convex_stacking', 'current_tabm_full', 'validation_risk_single']


def atomic_csv(frame, path):
    temporary = path.with_suffix('.csv.tmp')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def checkpoint_valid(folder):
    marker = folder/'SUCCESS.json'
    if not marker.exists():
        return False
    manifest = json.loads(marker.read_text())
    for name, expected in manifest['files'].items():
        path = folder/name
        if not path.is_file() or bench.digest(path) != expected:
            raise RuntimeError('Completed checkpoint is corrupt: '+str(path))
    return True


def paired_counts(y, probabilities, thresholds, cost, identity):
    predictions = {name: probability >= thresholds[name] for name, probability in probabilities.items()}
    loss = lambda prediction: ((y == 0)&prediction).astype(float)+cost*((y == 1)&~prediction)
    own_loss = loss(predictions[PROPOSED])
    rows = []
    for reference in REFERENCES:
        values, counts = np.unique(own_loss-loss(predictions[reference]), return_counts=True)
        rows.extend(dict(**identity, reference=reference, loss_difference=float(value), count=int(count))
                    for value, count in zip(values, counts))
    return rows


def summarize(metrics, counts, output, requested_seeds, bootstrap_reps, bootstrap_seed, windows=None):
    if metrics.empty:
        return
    key_columns = ['selection_seed', 'delay', 'fn_cost', 'method']
    rows = []
    expected_months = {int(delay): set(group.month.unique()) for delay, group in metrics.groupby('delay')}
    if windows is not None:
        expected_months = {int(delay): {int(month) for d, month, _ in windows if d == delay} for delay, _, _ in windows}
    for key, group in metrics.groupby(key_columns):
        record = {name: int(value) if name in ['selection_seed', 'delay'] else float(value) if name == 'fn_cost' else str(value)
                  for name, value in zip(key_columns, key)}
        n, positives = int(group.n.sum()), int(group.n_frauds.sum())
        record.update(base_seed=42, months=','.join(map(str, sorted(group.month.unique()))), n=n,
                      requested_months=','.join(map(str, sorted(expected_months[record['delay']]))),
                      complete_requested_month_coverage=set(group.month.unique()) == expected_months[record['delay']],
                      false_positives=int(group.false_positives.sum()), false_negatives=int(group.false_negatives.sum()),
                      cost_per_1000=float(1000*(group.false_positives+record['fn_cost']*group.false_negatives).sum()/n),
                      ap_month_mean=float(group.pr_auc.mean()), recall=float(1-group.false_negatives.sum()/positives),
                      fpr=float(group.false_positives.sum()/(n-positives)),
                      active_experts_month_mean=float(group.active_experts.mean()),
                      meta_prediction_ms_per_1000_month_median=float(group.meta_prediction_ms_per_1000.median()))
        rows.append(record)
    summary = pd.DataFrame(rows)
    atomic_csv(summary, output/'summary_by_selection_seed.csv')
    stability = []
    for (delay, cost, method), group in summary.groupby(['delay', 'fn_cost', 'method']):
        group = group[group.complete_requested_month_coverage]
        present = set(map(int, group.selection_seed))
        stability.append(dict(delay=int(delay), fn_cost=float(cost), method=method, base_seed=42,
                              selection_repetitions=len(group), requested_selection_repetitions=len(requested_seeds),
                              missing_or_incomplete_selection_seeds=json.dumps(sorted(set(requested_seeds)-present)),
                              all_requested_repeats_complete=present == set(requested_seeds),
                              cost_mean=float(group.cost_per_1000.mean()), cost_std=group.cost_per_1000.std(ddof=1),
                              cost_min=float(group.cost_per_1000.min()), cost_max=float(group.cost_per_1000.max()),
                              ap_mean=float(group.ap_month_mean.mean()), ap_std=group.ap_month_mean.std(ddof=1),
                              uncertainty_scope='OOF selection folds only; base models and cohorts fixed'))
    atomic_csv(pd.DataFrame(stability), output/'update_fold_stability.csv')
    comparisons, ablations = [], []
    for (seed, delay, cost), group in summary.groupby(['selection_seed', 'delay', 'fn_cost']):
        ours = group[group.method == PROPOSED].iloc[0]
        baselines = group[~group.method.str.startswith('ablation_') & ~group.method.str.startswith('proposed_')]
        best = baselines.sort_values('cost_per_1000').iloc[0]
        for reference in REFERENCES+[best.method]:
            if reference in [row['reference'] for row in comparisons if row['selection_seed'] == int(seed) and row['delay'] == int(delay) and row['fn_cost'] == float(cost)]:
                continue
            ref = group[group.method == reference].iloc[0]
            comparisons.append(dict(selection_seed=int(seed), delay=int(delay), fn_cost=float(cost), months=ours.months,
                                    complete_requested_month_coverage=bool(ours.complete_requested_month_coverage),
                                    reference=reference, proposed_cost=float(ours.cost_per_1000), baseline_cost=float(ref.cost_per_1000),
                                    difference_per_1000=float(ours.cost_per_1000-ref.cost_per_1000),
                                    relative_cost_gap=float(ours.cost_per_1000/ref.cost_per_1000-1) if ref.cost_per_1000 else None,
                                    reference_policy='fixed reference or descriptive best observed baseline; never deployed test selection'))
        for row in group[group.method.str.startswith('ablation_')].itertuples(index=False):
            ablations.append(dict(selection_seed=int(seed), delay=int(delay), fn_cost=float(cost), months=row.months,
                                   complete_requested_month_coverage=bool(row.complete_requested_month_coverage),
                                   ablation=row.method, ablation_cost=float(row.cost_per_1000), full_cost=float(ours.cost_per_1000),
                                   ablation_minus_full=float(row.cost_per_1000-ours.cost_per_1000)))
    atomic_csv(pd.DataFrame(comparisons), output/'paired_reference_comparison.csv')
    if ablations:
        atomic_csv(pd.DataFrame(ablations), output/'ablation_deltas.csv')
    intervals = []
    if not counts.empty:
        for key, group in counts.groupby(['selection_seed', 'delay', 'fn_cost', 'reference']):
            seed_text = json.dumps([int(key[0]), int(key[1]), float(key[2]), str(key[3]), bootstrap_seed])
            rng = np.random.default_rng(int(hashlib.sha256(seed_text.encode()).hexdigest()[:16], 16))
            draws = np.zeros(bootstrap_reps)
            n, total = 0, 0.
            for month, monthly in group.groupby('month'):
                values, frequencies = monthly.loss_difference.to_numpy(), monthly['count'].to_numpy(dtype=int)
                n_month = int(frequencies.sum())
                draws += rng.multinomial(n_month, frequencies/n_month, size=bootstrap_reps)@values
                total += float(values@frequencies)
                n += n_month
            interval = np.quantile(1000*draws/n, [.025, .975])
            intervals.append(dict(selection_seed=int(key[0]), delay=int(key[1]), fn_cost=float(key[2]), reference=str(key[3]),
                                  n=n, months=','.join(map(str, sorted(group.month.unique()))),
                                  complete_requested_month_coverage=set(group.month.unique()) == expected_months[int(key[1])],
                                  proposed_minus_reference_per_1000=1000*total/n,
                                  conditional_ci_low=float(interval[0]), conditional_ci_high=float(interval[1]),
                                  bootstrap_repetitions=bootstrap_reps,
                                  scope='fixed models; IID within month; exploratory; no temporal/entity/model-selection correction'))
        atomic_csv(pd.DataFrame(intervals), output/'conditional_paired_bootstrap.csv')


def checkpoint_tables(output):
    folders = [folder for folder in sorted((output/'tasks').glob('*')) if checkpoint_valid(folder)]
    metrics = pd.concat([pd.read_csv(folder/'metrics.csv', float_precision='round_trip') for folder in folders], ignore_index=True) if folders else pd.DataFrame()
    counts = pd.concat([pd.read_csv(folder/'paired_counts.csv', float_precision='round_trip') for folder in folders], ignore_index=True) if folders else pd.DataFrame()
    return folders, metrics, counts


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', choices=['ablations', 'stability'], required=True)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--data-file', type=Path)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--selection-seeds', type=int, nargs='+')
    parser.add_argument('--costs', type=float, nargs='+', default=[20.])
    parser.add_argument('--test-months', type=int, nargs='+')
    parser.add_argument('--delays', type=int, nargs='+')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--bootstrap-reps', type=int, default=10000)
    parser.add_argument('--prediction-repeats', type=int, default=3)
    parser.add_argument('--allow-partial', action='store_true', help='Debug only: leave coverage incomplete.')
    parser.add_argument('--preflight-only', action='store_true', help='Only verify data/caches; no evidence experiment is run.')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'results'/'paper_evidence')
    args = parser.parse_args()
    seeds = args.selection_seeds if args.selection_seeds is not None else ([42] if args.study == 'ablations' else [42, 7, 123, 2025, 2026])
    if args.jobs < 1 or args.bootstrap_reps < 20 or args.prediction_repeats < 1:
        parser.error('Positive threads/prediction repeats and >=20 bootstrap repetitions required.')
    if not seeds or len(seeds) != len(set(seeds)) or any(seed < 0 or seed > 2**32-16 for seed in seeds):
        parser.error('Selection seeds must be distinct nonnegative integers.')
    if not args.costs or len(args.costs) != len(set(args.costs)) or any(not np.isfinite(cost) or cost <= 0 for cost in args.costs):
        parser.error('Costs must be distinct positive finite values.')
    run = args.run_dir.resolve() if args.run_dir else choose_run()
    plan = json.loads((run/'plan.json').read_text())
    if plan['datasets'] != ['Base'] or plan['seeds'] != [42] or plan['sample_per_month']:
        parser.error('This supplement expects the original full Base seed42 prediction bank.')
    months = args.test_months if args.test_months is not None else plan['test_months']
    delays = args.delays if args.delays is not None else plan['delays']
    if not months or len(months) != len(set(months)) or any(month not in plan['test_months'] for month in months):
        parser.error('Choose distinct test months from the original plan.')
    if not delays or len(delays) != len(set(delays)) or any(delay not in plan['delays'] for delay in delays):
        parser.error('Choose distinct delays from the original plan.')
    windows = [(delay, month, month-delay-1) for delay in delays for month in months]
    if any(cutoff < 2 for _, _, cutoff in windows):
        parser.error('Insufficient historical labels for these windows.')
    verify_evaluation_source(run, plan)
    try:
        data_path = resolve_cached_base(plan, ROOT, args.data_file, args.data_dir)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    print('Using existing data:', data_path, flush=True)
    if bench.digest(data_path) != plan['inputs'][0]['sha256']:
        raise RuntimeError('Original dataset SHA256 mismatch: '+str(data_path))
    df = bench.core.read_data(data_path, 0, 42)
    print('Checking requested model caches; base-model training is disabled.', flush=True)
    banks, cache_ids, absent = load_banks(df, plan, run, [cutoff for _, _, cutoff in windows])
    cache_manifest = {str(key): dict(cache_id=cache_ids[key], score_sha256=value[2]) for key, value in banks.items()}
    source_paths = [Path(__file__), ROOT/'experiment'/'evidence_models.py', ROOT/'experiment'/'anchored_ensemble.py',
                    ROOT/'experiment'/'run_cached_improvement.py', ROOT/'experiment'/'evaluate_saved_scores.py',
                    ROOT/'experiment'/'cached_data.py', ROOT/'experiment'/'data_access.py', ROOT/'experiment'/'run.py',
                    ROOT/'strong_experiment'/'run_benchmark.py', ROOT/'strong_experiment'/'bank.py',
                    ROOT/'strong_experiment'/'decision.py', ROOT/'research_v2'/'protocol_evidence.md']
    config = dict(study=args.study, preflight_only=args.preflight_only, base_seed=42, selection_seeds=seeds, costs=args.costs, windows=windows,
                  allow_partial=args.allow_partial, jobs=args.jobs, bootstrap_reps=args.bootstrap_reps,
                  bootstrap_seed=20261019, prediction_repeats=args.prediction_repeats,
                  original_plan_sha256=bench.digest(run/'plan.json'), original_run=run.name,
                  resolved_data_file=str(data_path), input_sha256=plan['inputs'][0]['sha256'],
                  sources={str(path.relative_to(ROOT)): bench.digest(path) for path in source_paths},
                  score_hashes=cache_manifest, python=platform.python_version(),
                  packages={name: importlib.metadata.version(name) for name in ['numpy', 'pandas', 'scipy', 'scikit-learn']},
                  inference_scope='cached-score combination only; excludes base model inference and end-to-end deployment',
                  uncertainty_scope='selection folds only; not independent base-model training repeats',
                  status='exploratory BAF development; not external confirmation or SOTA certification')
    identity = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    output = args.output_dir/(identity+('_preflight' if args.preflight_only else '_'+args.study))
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output/'plan.json', config)
    atomic_json(output/'cache_sources.json', cache_manifest)
    for path in source_paths:
        target = output/'source_snapshot'/path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(output/'run.log', encoding='utf-8')], force=True)
    logging.info('OUTPUT %s', output)
    missing = [dict(delay=delay, month=month, cutoff=cutoff, banks=absent[2]+absent[cutoff])
               for delay, month, cutoff in windows if absent[2] or absent[cutoff]]
    atomic_json(output/'missing_windows.json', missing)
    if missing and not args.allow_partial:
        atomic_json(output/'status.json', dict(complete=False, blocked_before_fitting=True, missing_windows=missing,
                                              error='Missing original prediction caches. No model was trained.'))
        logging.error('Missing %s requested windows; see missing_windows.json. Finish copying score caches or run on original computer.', len(missing))
        return 2
    if args.preflight_only:
        atomic_json(output/'status.json', dict(complete=not missing, preflight_only=True, metric_rows=0,
                                              missing_windows=missing, message='Only cache validation completed; no ablations or stability results generated.'))
        logging.info('PREFLIGHT ONLY complete=%s; no evidence experiment fitted.', not missing)
        return 0 if not missing else 2
    requested_tasks = [(seed, cutoff, cost) for seed in seeds for cutoff in sorted({window[2] for window in windows})
                       for cost in args.costs if not absent[2] and not absent[cutoff]]
    (output/'tasks').mkdir(exist_ok=True)
    atomic_json(output/'status.json', dict(complete=False, running=True, missing_windows=missing, requested_tasks=len(requested_tasks)))
    y, ages = df.fraud_bool.to_numpy(dtype=int), df.customer_age.to_numpy()
    families = [family+'_'+regime for family in plan['models'] for regime in plan['regimes']]
    old_models = {}
    failures, start = [], time.perf_counter()
    _, initial_meta = split_indices(df.index[df.month == 1], 44)
    initial = {name: banks[(2, name)][0] for name in families} if not absent[2] else {}
    if initial:
        from sklearn.metrics import average_precision_score
        frozen_name = max(initial, key=lambda name: average_precision_score(y[initial_meta], initial[name].loc[initial_meta]))
        frozen_cal_ids, frozen_threshold_ids = split_indices(df.index[df.month == 2], 1044)
    with threadpool_limits(limits=args.jobs):
        for task_number, (seed, cutoff, cost) in enumerate(requested_tasks, 1):
            folder = output/'tasks'/f'foldseed{seed}_cutoff{cutoff}_cost{cost:g}'
            if checkpoint_valid(folder):
                logging.info('RESUME %s/%s %s', task_number, len(requested_tasks), folder.name)
                continue
            folder.mkdir(exist_ok=True)
            logging.info('START %s/%s selection_seed=%s cutoff=%s cost=%s', task_number, len(requested_tasks), seed, cutoff, cost)
            try:
                pool = {'current_'+name: banks[(cutoff, name)][0] for name in families}
                pool_ids = [cache_ids[(cutoff, name)] for name in families]
                if cutoff != 2:
                    pool.update({'initial_'+name: banks[(2, name)][0] for name in families})
                    pool_ids += [cache_ids[(2, name)] for name in families]
                names = list(pool)
                representatives = [pool_ids.index(identity) for identity in dict.fromkeys(pool_ids)]
                _, past_ids = split_indices(df.index[df.month == cutoff-1], 42+cutoff)
                cal_ids, threshold_ids = split_indices(df.index[df.month == cutoff], 1042+cutoff)
                matrix = {key: np.column_stack([series.loc[index].to_numpy() for series in pool.values()])
                          for key, index in [('past', past_ids), ('cal', cal_ids), ('threshold', threshold_ids)]}
                if (cutoff, cost) not in old_models:
                    old_models[(cutoff, cost)] = bench.select_methods(matrix['past'], y[past_ids], 42+cutoff, 'cost', cost, .05,
                                                                     bench.core.choose_threshold, split_indices)[0]
                fit_start = time.perf_counter()
                models, detail = fit_evidence_models(matrix['past'][:, representatives], y[past_ids],
                                                     matrix['cal'][:, representatives], y[cal_ids], seed+cutoff, cost,
                                                     bench.calibrate, bench.core.choose_threshold,
                                                     include_ablations=args.study == 'ablations',
                                                     progress=lambda message: logging.info('%s %s', folder.name, message))
                fitting_seconds = time.perf_counter()-fit_start
                detail.update(base_seed=42, selection_seed=seed, cutoff=cutoff, fn_cost=cost,
                              past_row_sha256=hashlib.sha256(past_ids.tobytes()).hexdigest(),
                              recent_row_sha256=hashlib.sha256(cal_ids.tobytes()).hexdigest(),
                              threshold_row_sha256=hashlib.sha256(threshold_ids.tobytes()).hexdigest(),
                              expert_names=names, unique_expert_names=[names[index] for index in representatives],
                              shared_meta_fitting_seconds=fitting_seconds)
                atomic_json(folder/'selection.json', detail)
                all_models = {name: (Combination('probability', np.eye(len(names))[index]), 'full')
                              for index, name in enumerate(names) if name.startswith('current_')}
                all_models.update({name: (Combination('probability', weights), 'full')
                                   for name, weights in old_models[(cutoff, cost)].items()})
                all_models.update({name: (model, 'unique') for name, model in models.items()})
                fitted_rules = {}
                for name, (model, space) in all_models.items():
                    cal_matrix = matrix['cal'] if space == 'full' else matrix['cal'][:, representatives]
                    threshold_matrix = matrix['threshold'] if space == 'full' else matrix['threshold'][:, representatives]
                    raw_cal, raw_threshold = predict_model(model, cal_matrix), predict_model(model, threshold_matrix)
                    (probability,), calibration = bench.calibrate(raw_cal, y[cal_ids], [raw_threshold])
                    threshold = bench.core.choose_threshold(y[threshold_ids], probability, 'cost', .05, cost)
                    fitted_rules[name] = (model, space, calibration, threshold)
                frozen_raw = initial[frozen_name]
                (frozen_probability,), frozen_calibration = bench.calibrate(frozen_raw.loc[frozen_cal_ids].to_numpy(), y[frozen_cal_ids],
                                                                            [frozen_raw.loc[frozen_threshold_ids].to_numpy()])
                frozen_threshold = bench.core.choose_threshold(y[frozen_threshold_ids], frozen_probability, 'cost', .05, cost)
                task_rows, loss_rows = [], []
                for delay, month, _ in [window for window in windows if window[2] == cutoff]:
                    test_ids = df.index[df.month == month].to_numpy()
                    test = np.column_stack([series.loc[test_ids].to_numpy() for series in pool.values()])
                    unique_test = test[:, representatives]
                    frozen_test_values = frozen_raw.loc[test_ids].to_numpy()
                    probabilities, thresholds = {}, {}
                    rules = dict(fitted_rules)
                    rules['initial_best_frozen'] = (None, 'frozen', frozen_calibration, frozen_threshold)
                    for name, (model, space, calibration, threshold) in rules.items():
                        samples = []
                        for _repeat in range(args.prediction_repeats):
                            before = time.perf_counter()
                            raw = frozen_test_values if space == 'frozen' else predict_model(model, test if space == 'full' else unique_test)
                            samples.append(time.perf_counter()-before)
                        if calibration['kind'] == 'platt':
                            from anchored_ensemble import logits
                            from scipy.special import expit
                            probability = expit(logits(raw)*calibration['coefficient']+calibration['intercept'])
                        else:
                            probability = raw
                        probabilities[name], thresholds[name] = probability, threshold
                        weights = model.weights if isinstance(model, Combination) else model.coef_[0] if model is not None else np.ones(1)
                        active_coefficients = int(np.sum(np.abs(weights) > 1e-8))
                        active_experts = len({pool_ids[index] for index in np.flatnonzero(np.abs(weights) > 1e-8)}) if space == 'full' else active_coefficients
                        row = dict(base_seed=42, selection_seed=seed, dataset='Base', delay=delay, month=month, cutoff=cutoff,
                                   fn_cost=cost, method=name, study=args.study, n_frauds=int(y[test_ids].sum()),
                                   update_fold_seed=seed+cutoff, cohort_split_seed=42,
                                   calibration_month=2 if space == 'frozen' else cutoff,
                                   threshold_month=2 if space == 'frozen' else cutoff,
                                   active_experts=active_experts, active_coefficients=active_coefficients,
                                   meta_prediction_ms_per_1000=float(1e6*np.median(samples)/len(test_ids)),
                                   shared_meta_fit_seconds=fitting_seconds,
                                   calibration_kind=calibration['kind'], calibration_coefficient=calibration['coefficient'],
                                   calibration_intercept=calibration['intercept'])
                        row.update(bench.core.metrics(y[test_ids], probability, threshold, ages[test_ids], cost))
                        task_rows.append(row)
                    loss_rows.extend(paired_counts(y[test_ids], probabilities, thresholds, cost,
                                                  dict(base_seed=42, selection_seed=seed, delay=delay, month=month, fn_cost=cost)))
                atomic_csv(pd.DataFrame(task_rows), folder/'metrics.csv')
                atomic_csv(pd.DataFrame(loss_rows), folder/'paired_counts.csv')
                atomic_json(folder/'SUCCESS.json', dict(rows=len(task_rows), files={name: bench.digest(folder/name)
                                              for name in ['metrics.csv', 'paired_counts.csv', 'selection.json']}))
                logging.info('DONE %s/%s %s rows=%s', task_number, len(requested_tasks), folder.name, len(task_rows))
            except Exception as exc:
                logging.exception('FAILED %s', folder.name)
                failures.append(dict(task=folder.name, error=str(exc)))
                atomic_json(output/'failures.json', failures)
    folders, metrics, counts = checkpoint_tables(output)
    if not metrics.empty:
        atomic_csv(metrics, output/'all_metrics.csv')
        atomic_csv(counts, output/'paired_loss_counts.csv')
        summarize(metrics, counts, output, seeds, args.bootstrap_reps, 20261019, windows)
    complete = not missing and not failures and len(folders) == len(requested_tasks)
    full_time_coverage = set(months) == set(plan['test_months']) and set(delays) == set(plan['delays'])
    atomic_json(output/'status.json', dict(complete=complete, running=False, missing_windows=missing, failures=failures,
                                          completed_tasks=len(folders), requested_tasks=len(requested_tasks),
                                          metric_rows=len(metrics), elapsed_seconds=time.perf_counter()-start,
                                          original_time_coverage_complete=full_time_coverage,
                                          selection_repetitions=len(seeds), independent_base_training_repetitions=1,
                                          external_confirmation=False, global_sota_claim=False))
    logging.info('FINISHED complete=%s %s', complete, output)
    return 0 if complete else 1


if __name__ == '__main__':
    raise SystemExit(main())
