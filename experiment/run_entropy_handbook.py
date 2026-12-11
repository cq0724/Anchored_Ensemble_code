"""Prepare and evaluate the synthetic transaction stream from the Handbook."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT/'data'
REPOSITORY = 'https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook'
NOTEBOOK_PATH = 'Chapter_3_GettingStarted/SimulatedDataset.ipynb'
NOTEBOOK_URL = f'{REPOSITORY}/blob/main/{NOTEBOOK_PATH}'
NOTEBOOK_RAW_URL = (
    'https://raw.githubusercontent.com/Fraud-Detection-Handbook/'
    f'fraud-detection-handbook/main/{NOTEBOOK_PATH}'
)
NOTEBOOK_BLOB = '3af320f0098f23c11e7fb7ff8262d9cca59daffe'
GENERATOR_FUNCTIONS = (
    'generate_customer_profiles_table', 'generate_terminal_profiles_table',
    'get_list_terminals_within_radius', 'generate_transactions_table', 'add_frauds',
)

N_CUSTOMERS = 300
N_TERMINALS = 800
DAYS = 49
SEED = 1102
PATH = PUBLIC/'entropy_r1_simulated_card.csv'
OUT = ROOT/'results/entropy_r1/handbook_holdout'


def load_generator(path):
    if not path.exists():
        try:
            with urlopen(NOTEBOOK_RAW_URL, timeout=30) as response:
                payload = response.read(4 * 1024 * 1024 + 1)
        except OSError as exc:
            raise RuntimeError(f'Cannot retrieve the Handbook notebook. Download {NOTEBOOK_URL} '
                               'and pass --notebook PATH.') from exc
    else:
        payload = path.read_bytes()
    header = f'blob {len(payload)}\0'.encode()
    if hashlib.sha1(header + payload).hexdigest() != NOTEBOOK_BLOB:
        raise ValueError(f'Expected Handbook notebook Git blob {NOTEBOOK_BLOB}; check {path}.')
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    notebook = json.loads(payload)
    namespace = {}
    functions = {}
    for name, cell_number in zip(GENERATOR_FUNCTIONS, (5, 9, 13, 25, 45)):
        source = ''.join(notebook['cells'][cell_number]['source'])
        functions[name] = next(node for node in ast.parse(source).body
                               if isinstance(node, ast.FunctionDef) and node.name == name)
    imports = ast.parse('import datetime\nimport random\nimport numpy as np\nimport pandas as pd')
    module = ast.Module(body=[*imports.body, *functions.values()], type_ignores=[])
    exec(compile(module, str(path), 'exec'), namespace)
    return tuple(namespace[name] for name in GENERATOR_FUNCTIONS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--notebook', type=Path, help='Local copy of the published simulator notebook.')
    parser.add_argument('--prepare-only', action='store_true', help='Generate the stream and prepare splits only.')
    args = parser.parse_args()
    if args.notebook is not None and not args.notebook.is_file():
        parser.error('--notebook must name an existing file.')
    notebook = args.notebook or PUBLIC/'SimulatedDataset.ipynb'
    (generate_customer_profiles_table, generate_terminal_profiles_table,
     get_list_terminals_within_radius, generate_transactions_table, add_frauds) = load_generator(notebook)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    options = dict(public_blob=NOTEBOOK_BLOB, n_customers=N_CUSTOMERS,
        n_terminals=N_TERMINALS, days=DAYS, customer_seed=SEED, terminal_seed=SEED+1, radius=5,
        features=['log_amount','sin_hour','cos_hour'],
        test_periods=[4,5,6], group_days=7, delays=[0,1], rho=20, base_seed=42,
        folds=[42,7,123,2025,2026], models=['lightgbm','xgboost','catboost'], trials=3,
        max_trees=600, tree_patience=60)
    (OUT/'protocol.json').write_text(json.dumps(options,indent=2), encoding='utf-8')
    customers=generate_customer_profiles_table(N_CUSTOMERS, random_state=SEED)
    terminals=generate_terminal_profiles_table(N_TERMINALS, random_state=SEED+1)
    locations=terminals[['x_terminal_id','y_terminal_id']].to_numpy(dtype=float)
    customers['available_terminals']=[get_list_terminals_within_radius(r,locations,5) for _,r in customers.iterrows()]
    rows=[generate_transactions_table(r,nb_days=DAYS) for _,r in customers.iterrows()]
    stream = pd.concat(rows,ignore_index=True).sort_values('TX_TIME_SECONDS',kind='stable').reset_index(drop=True)
    stream = add_frauds(customers,terminals,stream)
    theta = 2*np.pi*(stream.TX_TIME_SECONDS.to_numpy(dtype=float)%86400)/86400
    prepared = pd.DataFrame(dict(day=stream.TX_TIME_DAYS.to_numpy(dtype=int), label=stream.TX_FRAUD,
        log_amount=np.log1p(stream.TX_AMOUNT.to_numpy(dtype=float)),sin_hour=np.sin(theta),cos_hour=np.cos(theta)))
    prepared.to_csv(PATH,index=False)
    counts=prepared.groupby(prepared.day//7).label.agg(['size','sum'])
    assert len(counts)==7 and (counts['sum']>=8).all()
    print(counts.to_string(),flush=True)
    command=[sys.executable,'-u',str(ROOT/'experiment/run_review_stream.py'),
        '--data-file',str(PATH),'--dataset-name','Handbook_compact_simulation',
        '--source-url', NOTEBOOK_URL,
        '--label-col','label','--time-col','day','--time-unit','dataset_step','--period-origin','0',
        '--period-width','7','--test-periods','4','5','6','--jobs','2','--device','cpu','--base-seed','42',
        '--models','lightgbm','xgboost','catboost','--trials','3','--max-trees','600','--tree-patience','60',
        '--output-dir',str(OUT)]
    if args.prepare_only:
        command.append('--prepare-only')
    return subprocess.run(command,cwd=ROOT).returncode

if __name__=='__main__':
    raise SystemExit(main())
