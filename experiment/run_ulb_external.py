"""Download official ULB2013 data and run the prespecified external protocol.

Uses the current environment. Never installs packages or accepts access terms.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
HANDLE = 'mlg-ulb/creditcardfraud/versions/3'
SOURCE = 'https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud'


def resolve_ulb(data_file=None, download=True):
    if data_file is not None:
        path = Path(data_file).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError('Explicit --data-file does not exist: '+str(path))
        return path, 'user_supplied_file; verify against official version3'
    local = ROOT/'data'/'external'/'ULB2013'/'creditcard.csv'
    if local.is_file():
        return local, 'project_data_file; verify against official version3'
    cache_roots = [ROOT/'data'/'.kaggle_cache', Path.home()/'.cache'/'kagglehub']
    if os.environ.get('KAGGLEHUB_CACHE'):
        cache_roots.insert(0, Path(os.environ['KAGGLEHUB_CACHE']).expanduser())
    for root in cache_roots:
        path = root/'datasets'/'mlg-ulb'/'creditcardfraud'/'versions'/'3'/'creditcard.csv'
        if path.is_file():
            return path.resolve(), 'official_kagglehub_version3_cache'
    if not download:
        raise FileNotFoundError('creditcard.csv not found. Download from '+SOURCE+' or pass --data-file PATH.')
    # Keep new downloads in the project unless the user configured a cache.
    os.environ.setdefault('KAGGLEHUB_CACHE', str(ROOT/'data'/'.kaggle_cache'))
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError('kagglehub is not installed in the current environment. Download creditcard.csv manually from '+SOURCE+' and pass --data-file PATH. No environment was changed.') from exc
    print('Downloading official ULB2013 version3 through kagglehub '+kagglehub.__version__+'.', flush=True)
    print('If Kaggle asks for authentication/terms, complete that yourself or provide --data-file.', flush=True)
    try:
        folder = Path(kagglehub.dataset_download(HANDLE))
    except Exception as exc:
        raise RuntimeError('Official download failed: '+str(exc)+'. Download creditcard.csv from '+SOURCE+' and pass --data-file PATH.') from exc
    path = folder/'creditcard.csv'
    if not path.is_file():
        raise FileNotFoundError('Official download did not contain creditcard.csv: '+str(folder))
    return path.resolve(), 'official_kagglehub_download_version3'


def inspect_ulb(path):
    import numpy as np
    import pandas as pd
    raw = pd.read_csv(path)
    expected = ['Time']+['V'+str(i) for i in range(1, 29)]+['Amount', 'Class']
    if list(raw.columns) != expected:
        raise ValueError('Expected original ULB2013 schema Time,V1..V28,Amount,Class; refusing a different/rebalanced dataset.')
    if len(raw) != 284807 or int((raw.Class == 1).sum()) != 492:
        raise ValueError('Expected official raw ULB2013 counts 284807 rows/492 frauds. Refusing altered or resampled input.')
    if not raw.Class.isin([0, 1]).all() or not np.isfinite(raw.to_numpy(dtype=float)).all():
        raise ValueError('Expected finite numeric values and binary Class.')
    if raw.Time.min() != 0 or raw.Time.max() != 172792:
        raise ValueError('Expected official elapsed-second range 0..172792. Refusing a different time field.')
    cleaned = raw.drop_duplicates(keep='first')
    periods, edges = pd.qcut(cleaned.Time, q=8, labels=False, retbins=True, duplicates='drop')
    counts = cleaned.groupby(periods).Class.agg(['size', 'sum'])
    if len(counts) != 8 or (counts['sum'] < 8).any():
        raise ValueError('Prespecified8-period protocol lacks enough frauds; stop before training, do not choose a split by test scores.')
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(1024*1024), b''):
            digest.update(block)
    return dict(input_sha256=digest.hexdigest(), raw_rows=len(raw), raw_frauds=int(raw.Class.sum()),
                kept_rows=len(cleaned), kept_frauds=int(cleaned.Class.sum()),
                exact_duplicates_removed=len(raw)-len(cleaned), elapsed_seconds=[0, 172792],
                period_edges=edges.tolist(), data_by_period=counts.reset_index().rename(columns={'Time': 'period'}).to_dict('records'))


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-file', type=Path)
    parser.add_argument('--no-download', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.jobs < 1 or not 0 <= args.seed < 2**31:
        parser.error('Need positive --jobs and a seed in [0,2**31).')
    try:
        path, retrieval = resolve_ulb(args.data_file, download=not args.no_download)
        card = inspect_ulb(path)
    except (OSError, RuntimeError, ValueError) as exc:
        print('ULB preparation failed: '+str(exc), file=sys.stderr)
        return 2
    manifest = dict(dataset='ULB2013 credit card fraud', official_source=SOURCE, kaggle_handle=HANDLE,
                    retrieval=retrieval, local_input=str(path), **card,
                    license='Official page: Database: Open Database; Contents: Database Contents. Consult linked original terms.',
                    limitations=['Only two days: short-horizon external validation, not months of drift.',
                                 'PCA is publisher-provided; original PCA fit population is undisclosed.',
                                 'No entity IDs: card/entity independence cannot be verified.',
                                 'Costs20:1 are a prespecified normalized decision scenario, not actual monetary losses.'],
                    protocol='research_v2/protocol_external_ulb.md')
    destination = ROOT/'results'/'external_temporal'/'ULB2013_source'
    destination.mkdir(parents=True, exist_ok=True)
    target = destination/(card['input_sha256'][:16]+'.json')
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Source manifest: '+str(target), flush=True)
    print('Data: '+str(card['raw_rows'])+' raw rows; '+str(card['kept_rows'])+' after exact deduplication.', flush=True)
    print('External training:4 model families,5 temporal cutoffs,20 tree trials and4 TabM trials per cutoff.', flush=True)
    command = [sys.executable, '-u', str(ROOT/'experiment'/'external_temporal.py'),
               '--data-file', str(path), '--dataset-name', 'ULB2013_official_v3',
               '--label-col', 'Class', '--time-col', 'Time', '--time-kind', 'numeric',
               '--drop-exact-duplicates', '--jobs', str(args.jobs), '--device', args.device, '--seed', str(args.seed)]
    if args.prepare_only:
        command += ['--prepare-only']
    return subprocess.run(command, cwd=str(ROOT)).returncode


if __name__ == '__main__':
    raise SystemExit(main())
