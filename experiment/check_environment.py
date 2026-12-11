"""Use the caller's default Python; install only missing direct dependencies."""
import argparse
import importlib
import importlib.util
import subprocess
import sys

PACKAGES = {
    'numpy': 'numpy==1.26.4',
    'pandas': 'pandas==2.2.3',
    'scipy': 'scipy==1.14.1',
    'sklearn': 'scikit-learn==1.5.2',
    'lightgbm': 'lightgbm==4.5.0',
    'xgboost': 'xgboost==2.1.3',
    'matplotlib': 'matplotlib==3.9.2',
    'pyarrow': 'pyarrow==18.1.0',
    'kagglehub': 'kagglehub==0.3.6',
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--install', action='store_true')
    args = parser.parse_args()
    missing = [spec for name, spec in PACKAGES.items() if importlib.util.find_spec(name) is None]
    if missing:
        print('Missing packages: ' + ', '.join(missing), flush=True)
        if not args.install:
            return 1
        command = [sys.executable, '-m', 'pip', 'install', '--timeout', '30', '--retries', '2']
        status = subprocess.call(command + missing)
        if status:
            print('Retrying with the Tsinghua PyPI mirror...', flush=True)
            status = subprocess.call(command + ['--index-url', 'https://pypi.tuna.tsinghua.edu.cn/simple'] + missing)
        if status:
            return status
    importlib.invalidate_caches()
    for name in PACKAGES:
        try:
            module = importlib.import_module(name)
            print(name + ': ' + str(getattr(module, '__version__', 'OK')), flush=True)
        except Exception as exc:
            print(f'{name} import failed: {exc}', flush=True)
            return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
