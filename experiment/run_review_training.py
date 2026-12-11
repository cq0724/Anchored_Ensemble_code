"""Prepare/run independent base-training seeds, then the review score audit.

Uses the current Python environment and local data. Does not download or install.
These are training repetitions on inspected data, not fresh-source confirmation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def commands_for(dataset, seed, jobs, device, data_file):
    if dataset == 'BAF':
        train = [sys.executable, '-u', str(ROOT/'strong_experiment/run_benchmark.py'),
            '--datasets', 'Base', '--models', 'baf_lgbm', 'lightgbm', 'xgboost', 'catboost', 'tabm',
            '--regimes', 'pooled', 'recent', 'full', '--train-budget', '50000',
            '--trials', '100', '--tabm-trials', '8', '--max-trees', '5000', '--max-epochs', '120',
            '--patience', '15', '--tree-patience', '100', '--seeds', str(seed), '--costs', '20',
            '--fprs', '--save-scores', '--jobs', str(jobs), '--device', device]
        if data_file:
            train += ['--data-dir', str(data_file.parent)]
    else:
        train = [sys.executable, '-u', str(ROOT/'experiment/run_ulb_external.py'), '--no-download',
                 '--seed', str(seed), '--jobs', str(jobs), '--device', device]
        if data_file:
            train += ['--data-file', str(data_file)]
    audit = [sys.executable, '-u', str(ROOT/'experiment/run_review_revision.py'),
        '--datasets', dataset, '--base-seed', str(seed), '--selection-seeds', '42', '7', '123', '2025', '2026',
        '--costs', '20', '--jobs', str(jobs)]
    if data_file:
        audit += ['--baf-data-file' if dataset == 'BAF' else '--ulb-data-file', str(data_file)]
    return train, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=['BAF', 'ULB'], default=['BAF', 'ULB'])
    parser.add_argument('--base-seeds', nargs='+', type=int, default=[42, 7, 123])
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    parser.add_argument('--baf-data-file', type=Path)
    parser.add_argument('--ulb-data-file', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.jobs < 1 or any(seed < 0 or seed >= 2**31 for seed in args.base_seeds):
        parser.error('Invalid jobs or base seeds.')
    if len(args.base_seeds) != len(set(args.base_seeds)) or len(args.datasets) != len(set(args.datasets)):
        parser.error('Do not repeat datasets or seeds.')
    for path in [args.baf_data_file, args.ulb_data_file]:
        if path is not None and not path.is_file():
            parser.error('Explicit data file does not exist: '+str(path))
    sources = [Path(__file__), ROOT/'experiment/run_review_revision.py', ROOT/'experiment/review_update.py',
               ROOT/'strong_experiment/run_benchmark.py', ROOT/'experiment/run_ulb_external.py']
    # Resolve and hash local inputs once, before any training/performance run.
    sys.path.insert(0, str(ROOT/'experiment'))
    from data_access import resolve_paths
    from run_ulb_external import resolve_ulb
    inputs = {}
    for dataset in args.datasets:
        explicit = args.baf_data_file if dataset == 'BAF' else args.ulb_data_file
        if explicit:
            path = explicit.resolve()
        elif dataset == 'BAF':
            path = resolve_paths(['Base'], ROOT/'data', ROOT/'results', False)[0].resolve()
        else:
            path = resolve_ulb(download=False)[0]
        inputs[dataset] = dict(path=str(path), sha256=digest(path))
    tasks = []
    for dataset in args.datasets:
        for seed in args.base_seeds:
            path = Path(inputs[dataset]['path'])
            train, audit = commands_for(dataset, seed, args.jobs, args.device, path)
            tasks.append(dict(dataset=dataset, base_seed=seed, train_command=train, audit_command=audit))
    plan = dict(tasks=tasks, inputs=inputs, sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        scope='independent base training and seeded data splits on inspected sources, not new confirmation',
        primary_cost=20, no_performance_based_seed_selection=True,
        base_seed42_results_retained_separately=True, additional_costs_not_tuned=True,
        same_environment_repeat_seed42=True,
        note='Repeat42 in the current environment as well; the original42 archive is not an environment-matched random-seed repetition.')
    identity = hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:16]
    output = ROOT/'results/review_training'/identity; output.mkdir(parents=True,exist_ok=True)
    (output/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    status = dict(complete=False, prepare_only=args.prepare_only, tasks=[])
    (output/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    print('Independent training plan:', output, flush=True)
    print('BAF retains the full100/8 trial budget; ULB retains20/4. These runs can be long.',flush=True)
    if args.prepare_only:
        print('Plan only. No model trained and no scientific result generated.',flush=True)
        return 0
    for task in tasks:
        if digest(inputs[task['dataset']]['path']) != inputs[task['dataset']]['sha256']:
            raise RuntimeError('Input changed since the training plan was frozen.')
        record = dict(dataset=task['dataset'], base_seed=task['base_seed'], complete=False)
        status['tasks'].append(record)
        for stage in ['train', 'audit']:
            command = task[stage+'_command']
            result = subprocess.run(command, cwd=str(ROOT))
            record[stage+'_exit_code'] = result.returncode
            (output/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
            if result.returncode:
                print('Stopped; see task output. Existing model caches remain resumable.',flush=True)
                return result.returncode
        record['complete'] = True
        (output/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    status['complete'] = True
    (output/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    summary_command=[sys.executable,'-u',str(ROOT/'experiment/summarize_review_repeats.py'),
        '--datasets',*args.datasets,'--base-seeds',*map(str,args.base_seeds)]
    return subprocess.run(summary_command,cwd=str(ROOT)).returncode


if __name__ == '__main__':
    raise SystemExit(main())
