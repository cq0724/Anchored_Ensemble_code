"""Supplement the current environment; never create or select a Python environment."""
import argparse
import importlib
import importlib.util
import subprocess
import sys

DEPENDENCIES = {
    'numpy': 'numpy>=1.26,<3', 'pandas': 'pandas>=2,<4', 'scipy': 'scipy>=1.11',
    'sklearn': 'scikit-learn>=1.5,<2', 'lightgbm': 'lightgbm>=4.5,<5',
    'xgboost': 'xgboost>=2.1,<4', 'catboost': 'catboost>=1.2.7,<2',
    'pyarrow': 'pyarrow>=15', 'joblib': 'joblib>=1.3',
    'threadpoolctl': 'threadpoolctl>=3', 'kagglehub': 'kagglehub>=0.3.6',
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--install', action='store_true')
    parser.add_argument('--with-tabm', action='store_true')
    args = parser.parse_args()
    required = dict(DEPENDENCIES)
    if args.with_tabm:
        required.update({'torch': 'torch>=2,<3', 'tabm': 'tabm==0.0.3', 'rtdl_num_embeddings': 'rtdl-num-embeddings==0.0.12'})
    missing = [spec for name, spec in required.items() if importlib.util.find_spec(name) is None]
    if missing:
        print('Missing: '+', '.join(missing), flush=True)
        if not args.install:
            return 1
        command = [sys.executable, '-m', 'pip', 'install', '--timeout', '90', '--retries', '2']
        code = subprocess.call(command+missing)
        if code:
            code = subprocess.call(command+['--index-url', 'https://pypi.tuna.tsinghua.edu.cn/simple']+missing)
        if code:
            return code
    importlib.invalidate_caches()
    for name in required:
        try:
            module = importlib.import_module(name)
            print(name+': '+str(getattr(module, '__version__', 'OK')), flush=True)
        except Exception as exc:
            print(f'{name} failed to import: {exc}', flush=True)
            return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
