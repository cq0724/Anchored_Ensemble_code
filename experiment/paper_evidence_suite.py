"""Run cost sensitivity, ablations, then fixed-bank update-fold repeats."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--data-file', type=Path)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--skip-sensitivity', action='store_true')
    args = parser.parse_args()
    shared = ['--jobs', str(args.jobs)]
    for name in ['run_dir', 'data_file', 'data_dir']:
        if getattr(args, name) is not None:
            shared += ['--'+name.replace('_', '-'), str(getattr(args, name))]
    commands = [('cache preflight before experiments', [sys.executable, '-u', str(ROOT/'experiment'/'paper_evidence.py'),
                                                       '--study', 'ablations', '--preflight-only']+shared)]
    if not args.skip_sensitivity:
        commands.append(('1/3 cost sensitivity', [sys.executable, '-u', str(ROOT/'experiment'/'run_cached_improvement.py'),
                                                  '--phase', 'evaluate', '--costs', '10', '50', '100']+shared))
    for label, study in [('2/3 ablations', 'ablations'), ('3/3 update-fold stability', 'stability')]:
        commands.append((label, [sys.executable, '-u', str(ROOT/'experiment'/'paper_evidence.py'), '--study', study]+shared))
    for label, command in commands:
        print('\nSTART '+label+' (using the currently selected Python environment)', flush=True)
        completed = subprocess.run(command, cwd=str(ROOT))
        if completed.returncode:
            print('Stopped after failure in '+label+'. Completed checkpoints are retained.', flush=True)
            return completed.returncode
    print('Supplement commands finished. Check each status.json and original_time_coverage_complete before interpreting results.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
