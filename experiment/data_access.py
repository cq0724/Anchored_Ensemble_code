"""Resolve official BAF files locally before making any network request."""
import json
import logging
import os
from pathlib import Path

SLUG = 'sgpjesus/bank-account-fraud-dataset-neurips-2022'


def data_files(folder):
    if not folder.exists():
        return []
    return sorted((p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in ['.csv', '.parquet']),
                  key=lambda p: (p.suffix.lower() != '.parquet', str(p)))


def resolve_paths(names, data_dir, results_dir, download=False, cache_root=None):
    candidates = data_files(Path(data_dir))
    # Search only this dataset's official Kaggle cache, never the whole home directory.
    root = Path(cache_root or os.environ.get('KAGGLEHUB_CACHE', Path.home()/'.cache'/'kagglehub'))
    versions = root/'datasets'/SLUG/'versions'
    if versions.exists():
        for version in sorted(versions.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else -1, reverse=True):
            if version.is_dir():
                candidates += data_files(version)
    # Supports a previously used local path or a customized cache location.
    results_dir = Path(results_dir)
    if results_dir.exists():
        configs = sorted(results_dir.rglob('config.json'), key=lambda p: p.stat().st_mtime, reverse=True)
        for config in configs:
            try:
                old = json.loads(config.read_text(encoding='utf-8'))
                for item in old.get('inputs', []):
                    p = Path(item['path'])
                    if p.is_file() and p.suffix.lower() in ['.csv', '.parquet']:
                        candidates.append(p)
            except (OSError, ValueError, KeyError):
                continue

    def pick():
        return {n: next((p for p in candidates if p.stem.lower() == n.lower()), None) for n in names}

    found = pick()
    if any(p is None for p in found.values()) and download:
        import kagglehub
        logging.info('Local files incomplete; contacting official Kaggle dataset. Authentication may be required.')
        candidates.extend(data_files(Path(kagglehub.dataset_download(SLUG))))
        found = pick()
    missing = [name for name, p in found.items() if p is None]
    if missing:
        raise FileNotFoundError(f'Missing BAF files: {missing}. Put extracted CSV/parquet in {data_dir}. '
                                f'Official source: https://www.kaggle.com/datasets/{SLUG}')
    for name, p in found.items():
        logging.info('Using local %s: %s', name, p)
    return list(found.values())
