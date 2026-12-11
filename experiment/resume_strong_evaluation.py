"""Resume the saved strong benchmark configuration; never train a model."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'strong_experiment'))
import bank
import run_benchmark as benchmark


def saved_arguments(plan, run_folder):
    arguments = []
    for name in ['datasets', 'models', 'regimes', 'seeds', 'delays', 'test_months', 'costs', 'fprs']:
        arguments.append('--'+name.replace('_', '-'))
        arguments.extend(str(value) for value in plan[name])
    for name in ['train_budget', 'trials', 'tabm_trials', 'max_trees', 'max_epochs',
                 'patience', 'tree_patience', 'jobs', 'device', 'sample_per_month']:
        arguments.extend(['--'+name.replace('_', '-'), str(plan[name])])
    data_dir = Path(plan['data_dir'])
    if not data_dir.is_dir():
        data_dir = ROOT/'data'
    arguments.extend(['--data-dir', str(data_dir), '--output-dir', str(run_folder.parent)])
    if plan.get('save_scores'):
        arguments.append('--save-scores')
    return arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path)
    options = parser.parse_args()
    if options.run_dir is None:
        plans = []
        for path in (ROOT/'results'/'strong_benchmark').glob('*/plan.json'):
            plan = json.loads(path.read_text(encoding='utf-8'))
            if not plan.get('demo'):
                plans.append(path)
        if not plans:
            parser.error('No saved non-demo plan found.')
        run_folder = max(plans, key=lambda path: path.stat().st_mtime).parent
    else:
        run_folder = options.run_dir.resolve()
    plan = json.loads((run_folder/'plan.json').read_text(encoding='utf-8'))
    # The cache identity includes source and package versions. Refuse accidental
    # changes up front instead of silently rebuilding an expensive model bank.
    for relative, expected in plan['sources'].items():
        normalized = relative.replace('\\', '/')
        if normalized.endswith(('run_benchmark.py', 'decision.py')):
            if normalized.endswith('decision.py') and benchmark.digest(ROOT/normalized) != expected:
                raise RuntimeError('Decision code changed; restore the original decision.py before recovery.')
            continue
        if benchmark.digest(ROOT/normalized) != expected:
            raise RuntimeError('Cached training source changed: '+relative)
    for package, expected in plan['packages'].items():
        actual = importlib.metadata.version(package)
        if actual != expected:
            raise RuntimeError(f'{package}: saved={expected}, installed={actual}. Run recovery in the original environment.')
    print('Saved configuration:', run_folder, flush=True)
    print('Evaluation recovery only. Training is disabled. Missing cache files cause a failure.', flush=True)

    def training_disabled(*args, **kwargs):
        raise RuntimeError('Required model cache is missing/incomplete. Training is disabled; finish copying model_bank or run on the original computer.')

    with patch.object(bank, 'NativeTree', side_effect=training_disabled), \
         patch.object(bank, 'OfficialTabM', side_effect=training_disabled), \
         patch.object(sys, 'argv', ['run_benchmark.py']+saved_arguments(plan, run_folder)):
        return benchmark.main()


if __name__ == '__main__':
    raise SystemExit(main())
