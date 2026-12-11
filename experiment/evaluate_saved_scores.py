"""Evaluate intact cached predictions without loading or training model weights.

Cross-environment recovery is recorded as a separate derived evaluation. Missing
windows are omitted explicitly, never filled with substitute experts.
"""
import argparse
import ast
import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path
import platform
import sys
from argparse import Namespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'strong_experiment'))
import run_benchmark as bench
from bank import cohort_indices, split_indices, atomic_json
from cached_data import resolve_cached_base


def signature_for(df, plan, fingerprint, seed, cutoff, family, regime):
    ids = cohort_indices(df, cutoff, regime, plan['train_budget'], seed)
    tuning_ids, _ = split_indices(df.index[df.month == cutoff-1], seed+cutoff)
    return dict(source=fingerprint, family=family, cutoff=cutoff,
                train_ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                tune_ids_sha256=hashlib.sha256(tuning_ids.tobytes()).hexdigest(),
                trials=plan['tabm_trials'] if family == 'tabm' else plan['trials'], seed=seed,
                **{key: plan[key] for key in ['max_trees', 'max_epochs', 'patience', 'tree_patience', 'jobs', 'device']})


def verify_evaluation_source(run, plan):
    for relative in ['strong_experiment/decision.py', 'experiment/run.py']:
        saved = next(value for key, value in plan['sources'].items() if key.replace('\\', '/') == relative)
        if bench.digest(ROOT/relative) != saved:
            raise RuntimeError('Evaluation source changed: '+relative)
    original = run/'source_snapshot'/'strong_experiment'/'run_benchmark.py'
    saved = next(value for key, value in plan['sources'].items() if key.replace('\\', '/') == 'strong_experiment/run_benchmark.py')
    if bench.digest(original) != saved:
        raise RuntimeError('Original source snapshot hash mismatch.')
    trees = [ast.parse(path.read_text(encoding='utf-8')) for path in [original, ROOT/'strong_experiment'/'run_benchmark.py']]
    for name in ['evaluate_task', 'calibrate']:
        definitions = [next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name) for tree in trees]
        if ast.dump(definitions[0]) != ast.dump(definitions[1]):
            raise RuntimeError('Evaluation function changed: '+name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--data-file', type=Path)
    parser.add_argument('--data-dir', type=Path)
    args = parser.parse_args()
    run, output = args.run_dir.resolve(), args.output_dir.resolve()
    if run == output or run in output.parents:
        parser.error('Keep derived evaluations outside the original run directory.')
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(output/'recovery.log', encoding='utf-8')], force=True)
    plan = json.loads((run/'plan.json').read_text(encoding='utf-8'))
    if plan['datasets'] != ['Base'] or plan['seeds'] != [42] or plan['sample_per_month']:
        parser.error('This recovery expects the full Base seed42 formal experiment.')
    verify_evaluation_source(run, plan)
    source = {key: value for key, value in plan['sources'].items() if not key.endswith(('decision.py', 'run_benchmark.py'))}
    fingerprint = hashlib.sha256(json.dumps(dict(sources=source, packages=plan['packages'],
                                                input=plan['inputs'][0]['sha256'], sample=plan['sample_per_month']), sort_keys=True).encode()).hexdigest()
    try:
        data_path = resolve_cached_base(plan, ROOT, args.data_file, args.data_dir)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    logging.info('Using existing Base data: %s', data_path)
    if bench.digest(data_path) != plan['inputs'][0]['sha256']:
        raise RuntimeError('Original data hash mismatch.')
    df = bench.core.read_data(data_path, 0, 42)
    requested = [(delay, month) for delay in plan['delays'] for month in plan['test_months']]
    banks, missing, hashes, memo = {}, {}, {}, {}
    for cutoff in sorted({2}|{month-delay-1 for delay, month in requested}):
        missing[cutoff] = []
        for family in plan['models']:
            for regime in plan['regimes']:
                signature = signature_for(df, plan, fingerprint, 42, cutoff, family, regime)
                cache_id = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
                folder = run.parent/'model_bank'/cache_id
                if any(not (folder/name).is_file() for name in ['metadata.json', 'scores.parquet', 'SUCCESS.json']):
                    missing[cutoff].append(dict(cache_id=cache_id, family=family, regime=regime))
                    continue
                if cache_id not in memo:
                    metadata = json.loads((folder/'metadata.json').read_text())
                    if metadata['signature'] != signature:
                        raise RuntimeError('Cached model signature mismatch: '+cache_id)
                    scores = pd.read_parquet(folder/'scores.parquet')
                    np.testing.assert_array_equal(scores.row_id, df.index[df.month >= cutoff-1])
                    if not np.isfinite(scores.probability).all() or not scores.probability.between(0, 1).all():
                        raise RuntimeError('Invalid saved probabilities: '+cache_id)
                    hashes[cache_id] = {name: bench.digest(folder/name) for name in ['metadata.json', 'scores.parquet', 'SUCCESS.json']}
                    memo[cache_id] = scores, metadata
                banks[(cutoff, family+'_'+regime)] = memo[cache_id]
    missing_windows = [dict(delay=delay, month=month, missing_banks=missing[2]+missing[month-delay-1])
                       for delay, month in requested if missing[2] or missing[month-delay-1]]
    packages = {name: importlib.metadata.version(name) for name in ['numpy', 'pandas', 'scipy', 'scikit-learn']}
    provenance = dict(kind='derived score-only recovery; no model weights loaded or trained',
                      original_run=str(run), original_plan_sha256=bench.digest(run/'plan.json'),
                      original_plan=plan, evaluator_python=platform.python_version(), evaluator_packages=packages,
                      environment_differs=any(packages[key] != plan['packages'][key] for key in packages),
                      evaluator_source_sha256=bench.digest(Path(__file__)), cache_hashes=hashes,
                      missing_windows=missing_windows)
    (output/'evaluator_source_snapshot.py').write_bytes(Path(__file__).read_bytes())
    atomic_json(output/'recovery_provenance.json', provenance)
    logging.info('Validated %s/%s unique banks; missing windows: %s', len(memo), 70, missing_windows)
    failures = []
    with threadpool_limits(limits=plan['jobs']):
        for delay in plan['delays']:
            months = [month for month in plan['test_months'] if not missing[2] and not missing[month-delay-1]]
            if not months:
                continue
            target = output/'tasks'/f'Base_seed42_delay{delay}'
            target.mkdir(parents=True, exist_ok=True)
            options = Namespace(**plan)
            options.test_months, options.save_scores = months, False
            logging.info('Evaluating delay=%s months=%s in recorded local evaluator environment', delay, months)
            try:
                bench.evaluate_task(df, 'Base', 42, delay, options, banks, target)
                atomic_json(target/'SUCCESS.json', dict(complete=months == plan['test_months'], months_evaluated=months,
                                                       requested_months=plan['test_months'], derived=True))
            except Exception as exc:
                logging.exception('Evaluation failed delay=%s', delay)
                failures.append(dict(delay=delay, error=str(exc)))
            bench.summarize(output)
    compatibility = {}
    original_metrics = run/'tasks'/'Base_seed42_delay0'/'metrics.csv'
    recovered_metrics = output/'tasks'/'Base_seed42_delay0'/'metrics.csv'
    if original_metrics.exists() and recovered_metrics.exists():
        keys = ['dataset', 'seed', 'delay', 'month', 'scenario', 'method']
        original = pd.read_csv(original_metrics, float_precision='round_trip').set_index(keys).sort_index()
        recovered = pd.read_csv(recovered_metrics, float_precision='round_trip').set_index(keys).sort_index()
        original, recovered = original.align(recovered, join='inner', axis=0)
        exact = ['n', 'false_positives', 'false_negatives', 'weights']
        compatibility['compared_rows'] = len(recovered)
        compatibility['exact_mismatches'] = {name: int((original[name] != recovered[name]).sum()) for name in exact}
        compatibility['max_absolute_metric_difference'] = {
            name: float(np.max(np.abs(original[name]-recovered[name])))
            for name in ['scenario_cost_per_1000', 'pr_auc', 'recall', 'fpr', 'threshold', 'brier']}
        atomic_json(output/'original_delay0_reproduction.json', compatibility)
    complete = not missing_windows and not failures
    summary_path = output/'summary.csv'
    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        coverage_keys = ['dataset', 'delay', 'seed', 'scenario']
        coverage = summary[coverage_keys+['test_months']].drop_duplicates()
        requested_months = ','.join(map(str, sorted(plan['test_months'])))
        coverage['complete_test_month_coverage'] = coverage.test_months.eq(requested_months)
        gap_path = output/'gap_to_strongest_tested_baseline.csv'
        gap = pd.read_csv(gap_path).merge(coverage, on=coverage_keys, validate='one_to_one')
        gap.to_csv(gap_path, index=False)
        target = json.loads((output/'target_status.json').read_text())
        target['coverage_complete'] = complete
        target['missing_windows'] = missing_windows
        target['primary_conditions_with_complete_coverage'] = int(
            (gap.scenario.eq('cost_20') & gap.complete_test_month_coverage).sum())
        target['warning'] = 'Compare each delay only on its explicitly listed test months; incomplete coverage does not meet the full experiment target.'
        atomic_json(output/'target_status.json', target)
    atomic_json(output/'status.json', dict(complete=complete, missing_windows=missing_windows, failures=failures,
                                          derived=True, original_run_remains_failed=True))
    logging.info('RECOVERY FINISHED complete=%s; output=%s; reproduction=%s', complete, output, compatibility)
    return 0 if not failures else 1


if __name__ == '__main__':
    raise SystemExit(main())
