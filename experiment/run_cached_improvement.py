"""V2 development/evaluation using verified scores; no base-model training."""
import argparse
from argparse import Namespace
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
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from evaluate_saved_scores import ROOT, bench, signature_for, verify_evaluation_source
from bank import atomic_json, split_indices
from anchored_ensemble import fit_update, predict_model
from cached_data import resolve_cached_base

PROPOSED = 'proposed_anchored_update'
PROPOSED_VARIANTS = [PROPOSED, 'proposed_stable_probability_update']


def choose_run():
    paths = [path for path in (ROOT/'results'/'strong_benchmark').glob('*/plan.json')
             if not json.loads(path.read_text()).get('demo')]
    if not paths:
        raise RuntimeError('No formal cached Base plan found.')
    return max(paths, key=lambda path: path.stat().st_mtime).parent


def load_banks(df, plan, run, cutoffs):
    sources = {key: value for key, value in plan['sources'].items() if not key.endswith(('decision.py', 'run_benchmark.py'))}
    fingerprint = hashlib.sha256(json.dumps(dict(sources=sources, packages=plan['packages'],
                                                input=plan['inputs'][0]['sha256'], sample=plan['sample_per_month']), sort_keys=True).encode()).hexdigest()
    banks, ids, memo, absent = {}, {}, {}, {}
    for cutoff in sorted(set(cutoffs)|{2}):
        absent[cutoff] = []
        for family in plan['models']:
            for regime in plan['regimes']:
                signature = signature_for(df, plan, fingerprint, 42, cutoff, family, regime)
                cache_id = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
                folder = run.parent/'model_bank'/cache_id
                key = cutoff, family+'_'+regime
                ids[key] = cache_id
                if any(not (folder/name).is_file() for name in ['metadata.json', 'scores.parquet', 'SUCCESS.json']):
                    absent[cutoff].append(dict(cache_id=cache_id, family=family, regime=regime))
                    continue
                if cache_id not in memo:
                    metadata = json.loads((folder/'metadata.json').read_text())
                    if metadata['signature'] != signature:
                        raise RuntimeError('Cache identity mismatch: '+cache_id)
                    scores = pd.read_parquet(folder/'scores.parquet')
                    np.testing.assert_array_equal(scores.row_id, df.index[df.month >= cutoff-1])
                    if not np.isfinite(scores.probability).all() or not scores.probability.between(0, 1).all():
                        raise RuntimeError('Invalid cached probabilities: '+cache_id)
                    memo[cache_id] = (scores.set_index('row_id').probability, metadata,
                                      bench.digest(folder/'scores.parquet'))
                banks[key] = memo[cache_id]
    return banks, ids, absent


def write_summary(rows, output, phase):
    frame = pd.DataFrame(rows)
    frame.to_csv(output/'metrics.csv', index=False)
    records = []
    for (delay, cost, method), group in frame.groupby(['delay', 'fn_cost', 'method']):
        records.append(dict(delay=int(delay), fn_cost=float(cost), method=method,
                            months=','.join(map(str, sorted(group.month.unique()))), n=int(group.n.sum()),
                            cost_per_1000=float(1000*(group.false_positives+cost*group.false_negatives).sum()/group.n.sum()),
                            ap_month_mean=float(group.pr_auc.mean()), phase=phase))
    summary = pd.DataFrame(records)
    summary.to_csv(output/'summary.csv', index=False)
    gaps = []
    for (delay, cost), group in summary.groupby(['delay', 'fn_cost']):
        best = group[~group.method.isin(PROPOSED_VARIANTS)].sort_values('cost_per_1000').iloc[0]
        for method in PROPOSED_VARIANTS:
            if not group.method.eq(method).any():
                continue
            ours = group[group.method == method].iloc[0]
            gaps.append(dict(method=method, delay=int(delay), fn_cost=float(cost), months=ours.months,
                             proposed_cost=float(ours.cost_per_1000), best_baseline=best.method,
                             baseline_cost=float(best.cost_per_1000),
                             relative_cost_gap=float(ours.cost_per_1000/best.cost_per_1000-1),
                             rank=int((group.cost_per_1000 < ours.cost_per_1000-1e-9).sum())+1))
    pd.DataFrame(gaps).to_csv(output/'comparison.csv', index=False)
    return gaps


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--data-file', type=Path, help='Original Base CSV/parquet; overrides automatic local lookup.')
    parser.add_argument('--data-dir', type=Path, help='Preferred local dataset folder; no automatic download.')
    parser.add_argument('--phase', choices=['validate', 'evaluate'], default='validate')
    parser.add_argument('--cutoffs', type=int, nargs='+', default=[2, 4])
    parser.add_argument('--costs', type=float, nargs='+', default=[20.])
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'results'/'cached_ensemble_v2')
    args = parser.parse_args()
    if args.jobs < 1 or not args.costs or any(cost <= 0 or not np.isfinite(cost) for cost in args.costs):
        parser.error('Positive thread budget and costs required.')
    if args.phase == 'validate' and (not args.cutoffs or any(cutoff not in [2, 3, 4] for cutoff in args.cutoffs)):
        parser.error('Development validation is restricted to historical cutoffs 2,3,4.')
    run = args.run_dir.resolve() if args.run_dir else choose_run()
    plan = json.loads((run/'plan.json').read_text())
    if plan['datasets'] != ['Base'] or plan['seeds'] != [42] or plan['sample_per_month']:
        parser.error('This runner expects full Base seed42 cached predictions.')
    verify_evaluation_source(run, plan)
    try:
        data_path = resolve_cached_base(plan, ROOT, args.data_file, args.data_dir)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    print('Using existing Base data:', data_path, flush=True)
    if bench.digest(data_path) != plan['inputs'][0]['sha256']:
        raise RuntimeError(f'Data hash mismatch: {data_path}. Use the exact original dataset via --data-file.')
    source_paths = [Path(__file__), ROOT/'experiment'/'anchored_ensemble.py',
                    ROOT/'experiment'/'evaluate_saved_scores.py', ROOT/'experiment'/'cached_data.py',
                    ROOT/'experiment'/'data_access.py', ROOT/'research_v2'/'protocol.md', ROOT/'research_v2'/'protocol_b.md',
                    ROOT/'strong_experiment'/'decision.py', ROOT/'strong_experiment'/'run_benchmark.py',
                    ROOT/'strong_experiment'/'bank.py', ROOT/'experiment'/'run.py']
    sources = {str(path.relative_to(ROOT)): bench.digest(path) for path in source_paths}
    config = dict(phase=args.phase, cutoffs=args.cutoffs, costs=args.costs, jobs=args.jobs,
                  original_run=run.name, original_plan_sha256=bench.digest(run/'plan.json'),
                  resolved_data_file=str(data_path), input_sha256=plan['inputs'][0]['sha256'],
                  python=platform.python_version(),
                  packages={name: importlib.metadata.version(name) for name in ['numpy', 'pandas', 'scipy', 'scikit-learn']},
                  sources=sources, status='exploratory; previously inspected BAF; not global SOTA')
    output = args.output_dir/(hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]+'_'+args.phase)
    output.mkdir(parents=True, exist_ok=True)
    if (output/'status.json').exists() and json.loads((output/'status.json').read_text()).get('complete'):
        print('Completed identical experiment:', output)
        return 0
    atomic_json(output/'plan.json', config)
    for path in source_paths:
        target = output/'source_snapshot'/path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(output/'run.log', encoding='utf-8')], force=True)
    started = time.perf_counter()
    df = bench.core.read_data(data_path, 0, 42)
    windows = [(0, cutoff, cutoff) for cutoff in args.cutoffs] if args.phase == 'validate' else [
        (delay, month, month-delay-1) for delay in plan['delays'] for month in plan['test_months']]
    banks, cache_ids, absent = load_banks(df, plan, run, [window[2] for window in windows])
    atomic_json(output/'cache_sources.json', {str(key): dict(cache_id=cache_ids[key], score_sha256=value[2]) for key, value in banks.items()})
    rows, decisions, missing, fitted = [], [], [], {}
    y, ages = df.fraud_bool.to_numpy(dtype=int), df.customer_age.to_numpy()
    families = [family+'_'+regime for family in plan['models'] for regime in plan['regimes']]
    with threadpool_limits(limits=args.jobs):
        for delay, month, cutoff in windows:
            if absent[2] or absent[cutoff]:
                missing.append(dict(delay=delay, month=month, cutoff=cutoff, banks=absent[2]+absent[cutoff]))
                logging.warning('SKIP missing cached scores: %s', missing[-1])
                continue
            pool = {'current_'+name: banks[(cutoff, name)][0] for name in families}
            pool_ids = [cache_ids[(cutoff, name)] for name in families]
            if cutoff != 2:
                pool.update({'initial_'+name: banks[(2, name)][0] for name in families})
                pool_ids += [cache_ids[(2, name)] for name in families]
            names = list(pool)
            unique = list(dict.fromkeys(pool_ids))
            representatives = [pool_ids.index(identity) for identity in unique]
            _, past_ids = split_indices(df.index[df.month == cutoff-1], 42+cutoff)
            cal_ids, threshold_ids = split_indices(df.index[df.month == cutoff], 1042+cutoff)
            test_ids = threshold_ids if args.phase == 'validate' else df.index[df.month == month].to_numpy()
            used_threshold_ids = cal_ids if args.phase == 'validate' else threshold_ids
            ids = dict(past=past_ids, cal=cal_ids, threshold=used_threshold_ids, test=test_ids)
            matrix = {key: np.column_stack([series.loc[index].to_numpy() for series in pool.values()]) for key, index in ids.items()}
            for cost in args.costs:
                fit_key = cutoff, cost
                if fit_key not in fitted:
                    old_controls, old_detail = bench.select_methods(matrix['past'], y[past_ids], 42+cutoff, 'cost', cost, .05,
                                                                   bench.core.choose_threshold, split_indices)
                    models, detail = fit_update(matrix['past'][:, representatives], y[past_ids],
                                                matrix['cal'][:, representatives], y[cal_ids], 42+cutoff, cost,
                                                bench.calibrate, bench.core.choose_threshold,
                                                progress=lambda message: logging.info('cutoff=%s cost=%s %s', cutoff, cost, message))
                    fitted[fit_key] = old_controls, old_detail, models, detail
                old_controls, old_detail, models, detail = fitted[fit_key]
                decision = dict(delay=delay, month=month, cutoff=cutoff, fn_cost=cost,
                                expert_names=names, unique_expert_names=[names[index] for index in representatives],
                                duplicate_aliases={names[i]: names[pool_ids.index(identity)] for i, identity in enumerate(pool_ids)},
                                past_month=cutoff-1, update_month=cutoff, phase=args.phase, **detail)
                decisions.append(decision)
                atomic_json(output/'selection.json', decisions)
                methods = {name: np.eye(len(names))[index] for index, name in enumerate(names) if name.startswith('current_')}
                methods.update(old_controls)
                candidates = {name: [values@weights for values in matrix.values()] for name, weights in methods.items()}
                candidates.update({name: [predict_model(model, values[:, representatives]) for values in matrix.values()]
                                   for name, model in models.items()})
                if args.phase == 'evaluate':
                    _, initial_meta = split_indices(df.index[df.month == 1], 44)
                    initial = {name: banks[(2, name)][0] for name in families}
                    frozen = max(initial, key=lambda name: average_precision_score(y[initial_meta], initial[name].loc[initial_meta]))
                    frozen_cal, frozen_threshold = split_indices(df.index[df.month == 2], 1044)
                    frozen_raw = initial[frozen]
                    candidates['initial_best_frozen'] = [None, frozen_raw.loc[frozen_cal].to_numpy(),
                                                         frozen_raw.loc[frozen_threshold].to_numpy(), frozen_raw.loc[test_ids].to_numpy()]
                for name, (_, raw_cal, raw_threshold, raw_test) in candidates.items():
                    frozen = name == 'initial_best_frozen'
                    calibration_ids = frozen_cal if frozen else cal_ids
                    threshold_fit_ids = frozen_threshold if frozen else used_threshold_ids
                    (p_threshold, probability), calibration = bench.calibrate(raw_cal, y[calibration_ids], [raw_threshold, raw_test])
                    threshold = bench.core.choose_threshold(y[threshold_fit_ids], p_threshold, 'cost', .05, cost)
                    row = dict(dataset='Base', seed=42, delay=delay, month=month, cutoff=cutoff, fn_cost=cost,
                               method=name, phase=args.phase, historical_update_month=cutoff,
                               calibration=calibration['kind'], unique_pool_size=len(unique),
                               calibration_coefficient=calibration['coefficient'], calibration_intercept=calibration['intercept'])
                    row.update(bench.core.metrics(y[test_ids], probability, threshold, ages[test_ids], cost))
                    rows.append(row)
                logging.info('SCORED phase=%s delay=%s month=%s cutoff=%s cost=%s: %s methods', args.phase, delay, month, cutoff, cost, len(candidates))
                write_summary(rows, output, args.phase)
    comparisons = write_summary(rows, output, args.phase) if rows else []
    atomic_json(output/'status.json', dict(complete=not missing, missing_windows=missing, metric_rows=len(rows),
                                          elapsed_seconds=time.perf_counter()-started, phase=args.phase,
                                          comparisons=comparisons, global_sota_claim=False))
    logging.info('FINISHED %s; comparisons=%s', output, comparisons)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
