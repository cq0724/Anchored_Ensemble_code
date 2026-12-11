"""Run a predeclared grid in local Python, resuming completed dataset/delay tasks."""
import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from data_access import resolve_paths
from run import ROOT


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def completed_run(task_dir, expected_rows):
    for marker in sorted(task_dir.glob('*/SUCCESS.json'), reverse=True):
        run = marker.parent
        tables = list(run.glob('*/metrics.csv'))
        if len(tables) == 1:
            try:
                df = pd.read_csv(tables[0])
                keys = ['model', 'seed', 'month', 'strategy', 'scenario']
                if len(df) == expected_rows and not df.duplicated(keys).any():
                    return run
            except (OSError, ValueError):
                continue
    return None


def aggregate(suite, completed):
    frames = []
    for task, folder in completed.items():
        for p in Path(folder).glob('*/metrics.csv'):
            df = pd.read_csv(p)
            df['task'] = task
            df['source'] = str(p.resolve())
            frames.append(df)
    if not frames:
        return
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(suite/'all_metrics.csv', index=False)
    updated = data[data.has_new_labels.astype(str).str.lower().eq('true')].copy()
    keys = ['dataset', 'delay', 'scenario', 'policy', 'fn_cost', 'target_fpr', 'model', 'strategy']
    rows = []
    for key, group in updated.groupby(keys):
        values = dict(zip(keys, key))
        values['observed_months'] = group.month.nunique()
        values['seeds'] = group.seed.nunique()
        values['cost_per_1000'] = 1000*(group.false_positives+group.fn_cost*group.false_negatives).sum()/group.n.sum()
        values['recall'] = (group.n*group.fraud_rate*group.recall).sum()/(group.n*group.fraud_rate).sum()
        negatives = group.n*(1-group.fraud_rate)
        values['fpr'] = (negatives*group.fpr).sum()/negatives.sum()
        for col in ['brier', 'pr_auc', 'fpr_gap']:
            values[col+'_month_mean'] = group[col].mean()
        rows.append(values)
    summary = pd.DataFrame(rows)
    summary.to_csv(suite/'updated_months_summary.csv', index=False)
    pairing = ['dataset', 'delay', 'scenario', 'model', 'seed', 'month']
    raw = updated[updated.strategy == 'static_raw'][pairing+['scenario_cost_per_1000']].rename(columns={'scenario_cost_per_1000': 'static_raw_cost'})
    retrain = updated[updated.strategy == 'retrain'][pairing+['scenario_cost_per_1000']].rename(columns={'scenario_cost_per_1000': 'retrain_cost'})
    pairs = updated.merge(raw, on=pairing, validate='many_to_one').merge(retrain, on=pairing, validate='many_to_one')
    pairs['cost_difference_vs_static_raw'] = pairs.scenario_cost_per_1000-pairs.static_raw_cost
    pairs['cost_difference_vs_retrain'] = pairs.scenario_cost_per_1000-pairs.retrain_cost
    pairs.to_csv(suite/'paired_month_differences.csv', index=False)
    # Match calendar months explicitly rather than comparing different update windows.
    common_keys = ['dataset', 'scenario', 'model', 'strategy', 'seed', 'month']
    common_cols = common_keys+['scenario_cost_per_1000', 'fpr', 'recall', 'brier', 'fpr_gap']
    a = data[(data.delay == 0) & (data.month >= 5)][common_cols]
    b = data[(data.delay == 1) & (data.month >= 5)][common_cols]
    matched = a.merge(b, on=common_keys, suffixes=('_delay0', '_delay1'), validate='one_to_one')
    for metric in ['scenario_cost_per_1000', 'fpr', 'recall', 'brier', 'fpr_gap']:
        matched[metric+'_delay1_minus_delay0'] = matched[metric+'_delay1']-matched[metric+'_delay0']
    matched.to_csv(suite/'matched_delay_comparison.csv', index=False)
    (suite/'READ_RESULTS.md').write_text(
        '# Rolling suite results\n\n'
        f'{len(completed)} completed dataset/delay tasks. Check status.json for remaining tasks.\n\n'
        'all_metrics.csv preserves all month/scenario/strategy records and source paths. '
        'updated_months_summary.csv uses only periods with new historical labels; costs, recall and FPR '
        'are pooled by their corresponding denominators, while PR-AUC, Brier and FPR gap are month/seed means. '
        'Scores are not pooled across months to produce PR-AUC.\n\n'
        'paired_month_differences.csv compares methods on the same month and scenario. '
        'Negative cost differences favor the row method. No significance tests are claimed. '
        'Model seeds and related synthetic variants are not independent populations.\n\n'
        'Initial training/calibration/threshold months are 0/1/2 for both delays. Test months 4-7. '
        'Delay 0 can update in month 4; delay 1 first gains new labels in month 5. '
        'For matched-period delay comparisons restrict both conditions to months 5-7. '
        'matched_delay_comparison.csv provides these same-month delay comparisons. '
        'The matched initial model uses less history than the previous two-month experiment; '
        'do not combine their summaries as one protocol.\n', encoding='utf-8')


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', default=['Base'])
    parser.add_argument('--models', nargs='+', choices=['lr', 'lightgbm', 'xgboost'], default=['lr', 'lightgbm', 'xgboost'])
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data')
    parser.add_argument('--suite-dir', type=Path, default=ROOT/'results'/'rolling_suite')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--demo', action='store_true')
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--trees', type=int, default=300)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    sources = {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')}
    paths = [] if args.demo else resolve_paths(args.datasets, args.data_dir, ROOT/'results', args.download)
    plan = dict(protocol='rolling-grid-v2', datasets=['DEMO_NOT_BAF'] if args.demo else args.datasets,
                models=args.models, delays=[0, 1], test_start=4, initial_cutoff=2,
                cost_grid=[10, 20, 50, 100], fpr_grid=[.01, .05, .1], train_window=4,
                trees=40 if args.quick else args.trees, cap_per_month=5000 if args.quick else 0,
                jobs=args.jobs, seeds=[42], sources=sources,
                python=platform.python_version(),
                packages={n: importlib.metadata.version(n) for n in ['numpy', 'pandas', 'scikit-learn', 'scipy']},
                inputs=[{'name': p.stem, 'sha256': sha256(p)} for p in paths], demo=args.demo)
    for name in ['lightgbm', 'xgboost']:
        try:
            plan['packages'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    fingerprint = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:12]
    suite = args.suite_dir / (fingerprint+('_DEMO' if args.demo else ''))
    suite.mkdir(parents=True, exist_ok=True)
    (suite/'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    status = {'suite': str(suite.resolve()), 'complete': {}, 'failed': {}, 'updated_at': ''}

    def save_status():
        status['updated_at'] = time.strftime('%Y-%m-%d %H:%M:%S')
        temp = suite/'status.tmp'
        temp.write_text(json.dumps(status, indent=2), encoding='utf-8')
        temp.replace(suite/'status.json')

    failures = 0
    for dataset in plan['datasets']:
        for delay in plan['delays']:
            task = f'{dataset.replace(" ", "_")}_delay{delay}'
            target = suite/task
            target.mkdir(exist_ok=True)
            expected_rows = len(plan['models'])*len(plan['seeds'])*4*6*7
            previous = completed_run(target, expected_rows)
            if previous:
                logging.info('SKIP completed task: %s', task)
                status['complete'][task] = str(previous.resolve())
                save_status()
                continue
            # Inherit the interpreter that the BAT's plain `python` resolved to.
            # On Windows a second PATH lookup can otherwise select base Anaconda.
            command = [sys.executable, '-u', str(ROOT/'experiment'/'run.py'), '--output-dir', str(target),
                       '--test-start', '4', '--initial-cutoff', '2', '--delay', str(delay), '--train-window', '4',
                       '--fn-cost', '20', '--target-fpr', '.05',
                       '--models', *args.models, '--seeds', '42', '--trees', str(plan['trees']),
                       '--jobs', str(args.jobs), '--cost-grid', '10', '20', '50', '100',
                       '--fpr-grid', '.01', '.05', '.1', '--save-scores']
            if args.demo:
                command += ['--demo']
            else:
                path = next(p for p in paths if p.stem.lower() == dataset.lower())
                command += ['--data-dir', str(path.parent), '--datasets', path.stem]
            if args.quick:
                command += ['--cap-per-month', str(plan['cap_per_month'])]
            logging.info('START %s', task)
            child_env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
            with (target/'console.log').open('a', encoding='utf-8') as logfile:
                process = subprocess.Popen(command, cwd=ROOT, env=child_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
                for line in process.stdout:
                    print(line, end='', flush=True)
                    logfile.write(line)
                    logfile.flush()
                code = process.wait()
            result = completed_run(target, expected_rows) if code == 0 else None
            if result is None:
                failures += 1
                status['failed'][task] = {'exit_code': code, 'log': str((target/'console.log').resolve())}
                logging.error('FAILED %s; see console.log. Other tasks will continue.', task)
            else:
                status['complete'][task] = str(result.resolve())
            save_status()
            aggregate(suite, status['complete'])
    aggregate(suite, status['complete'])
    print(f'Suite finished: {len(status["complete"])} completed, {failures} failed. Results: {suite}', flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
