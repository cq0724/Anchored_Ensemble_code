"""Run all frozen Elliptic base seeds, retaining native model banks and results."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-seeds',nargs='+',type=int,default=[42,7,123])
    p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--download',action='store_true')
    p.add_argument('--data-dir', type=Path, help='Local directory containing the version-1 feature and class CSVs.')
    p.add_argument('--compact-trees', action='store_true', help='Run the revision-stage three-tree repeat protocol.')
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    a=p.parse_args()
    if a.jobs<1 or len(set(a.base_seeds))!=len(a.base_seeds):p.error('Invalid jobs/seeds.')
    command=[sys.executable,'-u',str(ROOT/'experiment/prepare_elliptic_review.py')]
    if a.data_dir is not None:command.extend(['--data-dir',str(a.data_dir.resolve())])
    if a.download:command.append('--download')
    result=subprocess.run(command,cwd=ROOT)
    if result.returncode:return result.returncode
    for seed in a.base_seeds:
        dataset_name = 'Elliptic_local93_v1_tree_repeat' if a.compact_trees else 'Elliptic_local93_v1'
        command=[sys.executable,'-u',str(ROOT/'experiment/run_review_stream.py'),
            '--data-file',str(ROOT/'data/elliptic_review_v1/elliptic_local_labeled.csv'),
            '--dataset-name',dataset_name,
            '--source-url','https://www.kaggle.com/datasets/ellipticco/elliptic-data-set',
            '--label-col','label','--time-col','time_step','--time-kind','numeric',
            '--time-unit','dataset_step','--period-origin','1','--period-width','7',
            '--drop-cols','txId','--test-periods','4','5','6','--base-seed',str(seed),
            '--jobs',str(a.jobs),'--device',a.device]
        if a.compact_trees:
            command.extend(['--models','lightgbm','xgboost','catboost','--trials','3',
                            '--max-trees','600','--tree-patience','60','--output-dir',
                            str(ROOT/'results/entropy_r1/elliptic_tree_repeats')])
        if a.prepare_only:command.append('--prepare-only')
        result=subprocess.run(command,cwd=ROOT)
        if result.returncode:return result.returncode
    if a.prepare_only or a.compact_trees:return 0
    command=[sys.executable,'-u',str(ROOT/'experiment/summarize_elliptic_repeats.py'),
        '--base-seeds',*map(str,a.base_seeds)]
    return subprocess.run(command,cwd=ROOT).returncode


if __name__=='__main__':raise SystemExit(main())
