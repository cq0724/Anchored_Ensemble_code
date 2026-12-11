"""Locate existing BAF data without changing the original training resolver."""
from pathlib import Path

from data_access import resolve_paths


def resolve_cached_base(plan, root, data_file=None, data_dir=None):
    """Reuse saved paths, project data and official Kaggle caches, offline only.

    Keep this separate from data_access.py: its source hash is part of the
    expensive original model-bank identity and must not change for this fix.
    The caller still verifies the exact original input SHA256 before reading.
    """
    root = Path(root)
    if data_file is not None:
        path = Path(data_file).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f'--data-file does not exist: {path}')
        if path.suffix.lower() not in ['.csv', '.parquet']:
            raise ValueError('--data-file must be the original Base CSV/parquet file.')
        return path.resolve()

    # Some older run configurations recorded the exact original file.
    for item in plan.get('inputs', []):
        if data_dir is None and str(item.get('name', 'Base')).lower() == 'base' and item.get('path'):
            path = Path(item['path']).expanduser()
            if path.is_file():
                return path.resolve()

    directories = []
    for value in [data_dir, plan.get('data_dir'), root/'data']:
        if value is not None:
            folder = Path(value).expanduser()
            if folder not in directories:
                directories.append(folder)
    for folder in directories:
        try:
            return resolve_paths(['Base'], folder, root/'results', download=False)[0].resolve()
        except FileNotFoundError:
            continue
    searched = ', '.join(map(str, directories))
    raise FileNotFoundError(
        'Cannot find the existing Base dataset. Checked saved/project folders '
        f'({searched}), KAGGLEHUB_CACHE/default Kaggle cache, and prior config paths. '
        'No download was attempted. Specify the original file, for example: '
        'python experiment/run_cached_improvement.py --data-file "path/to/Base.csv"')
