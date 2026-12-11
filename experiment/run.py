"""Temporal BAF experiments. All decisions use strictly past labeled months."""
import argparse
import hashlib
import importlib.metadata
import json
import logging
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = ['static_raw', 'static_calibrated', 'recalibrate', 'threshold_update', 'calibrate_threshold', 'retrain']


class PreparedBinaryClassifier:
    """Keep preprocessing train-only without third-party sklearn tag introspection.

    Older XGBoost estimators can train successfully but fail the sklearn 1.6+
    Pipeline fitted-state check. Direct fit/predict calls do not need that API.
    """
    def __init__(self, preprocessor, estimator):
        self.preprocessor = preprocessor
        self.estimator = estimator
        self.fitted = False

    def fit(self, x, y):
        self.fitted = False
        transformed = self.preprocessor.fit_transform(x)
        self.estimator.fit(transformed, y)
        self.fitted = True
        return self

    def predict_proba(self, x):
        if not self.fitted:
            raise RuntimeError('Model must be fitted before prediction.')
        return self.estimator.predict_proba(self.preprocessor.transform(x))


def make_model(frame, name, seed, trees, jobs):
    cats = frame.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
    nums = [c for c in frame if c not in cats]
    pre = ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler()), nums),
        ('cat', make_pipeline(SimpleImputer(strategy='most_frequent', keep_empty_features=True), OneHotEncoder(handle_unknown='ignore', sparse_output=True)), cats)
    ], sparse_threshold=1.0)
    if name == 'lr':
        estimator = LogisticRegression(max_iter=1000, C=1, random_state=seed)
    elif name == 'lightgbm':
        from lightgbm import LGBMClassifier
        estimator = LGBMClassifier(n_estimators=trees, learning_rate=.05, num_leaves=31,
                                  random_state=seed, n_jobs=jobs, verbosity=-1, deterministic=True, force_col_wise=True)
    else:
        from xgboost import XGBClassifier
        estimator = XGBClassifier(n_estimators=trees, max_depth=5, learning_rate=.05,
                                  tree_method='hist', eval_metric='logloss', random_state=seed, n_jobs=jobs)
    return PreparedBinaryClassifier(pre, estimator)


def logits(p):
    p = np.clip(np.asarray(p), 1e-7, 1-1e-7)
    return np.log(p / (1-p)).reshape(-1, 1)


class Platt:
    def fit(self, p, y):
        self.model = LogisticRegression(C=100, max_iter=1000).fit(logits(p), y)
        if self.model.coef_[0, 0] <= 0:
            raise ValueError('Calibration slope is non-positive; inspect the model/data before continuing.')
        return self

    def predict(self, p):
        return self.model.predict_proba(logits(p))[:, 1]


def choose_threshold(y, p, policy, fpr_limit, fn_cost):
    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    if policy == 'fpr':
        valid = np.flatnonzero(fpr <= fpr_limit)
        return float(thresholds[valid[np.argmax(tpr[valid])]])
    npos, nneg = np.sum(y == 1), np.sum(y == 0)
    costs = fpr * nneg + (1-tpr) * npos * fn_cost
    return float(thresholds[np.argmin(costs)])


def metrics(y, p, threshold, ages, fn_cost):
    pred = p >= threshold
    neg, pos = y == 0, y == 1
    fp, fn = int(np.sum(pred & neg)), int(np.sum(~pred & pos))
    ece = 0.0
    bins = np.minimum((p * 10).astype(int), 9)
    for b in range(10):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean()-p[mask].mean())
    group_fprs = []
    out = dict(n=len(y), fraud_rate=float(y.mean()), pr_auc=average_precision_score(y, p),
               roc_auc=roc_auc_score(y, p), brier=brier_score_loss(y, p),
               log_loss=log_loss(y, p, labels=[0, 1]), ece_10=ece,
               fpr=fp/max(1, neg.sum()), recall=float(pred[pos].mean()),
               false_positives=fp, false_negatives=fn,
               scenario_cost_per_1000=1000*(fp+fn_cost*fn)/len(y),
               alert_rate=float(pred.mean()), threshold=threshold)
    for name, group in [('under50', ages < 50), ('age50plus', ages >= 50)]:
        mask = group & neg
        val = float(pred[mask].mean()) if mask.any() else np.nan
        out['fpr_'+name] = val
        out['n_'+name] = int(group.sum())
        group_fprs.append(val)
    out['fpr_gap'] = abs(group_fprs[0]-group_fprs[1])
    return out


def read_data(path, cap, seed):
    df = pd.read_parquet(path) if path.suffix.lower() == '.parquet' else pd.read_csv(path)
    df = df.drop(columns=[c for c in df if c.startswith('Unnamed:')])
    required = ['fraud_bool', 'month', 'customer_age']
    if not set(required).issubset(df):
        raise ValueError(f'{path.name}: required columns: {required}')
    for c in required:
        df[c] = pd.to_numeric(df[c], errors='raise')
    if df[required].isna().any().any() or not df.fraud_bool.isin([0, 1]).all():
        raise ValueError('Missing required values or non-binary fraud labels.')
    if not np.equal(df.month, np.floor(df.month)).all():
        raise ValueError('month must contain integer month indices.')
    df['month'] = df.month.astype(int)
    if cap:
        # Uniform sampling per month, never class-balanced; smoke/quick results only.
        df = pd.concat([g.sample(min(cap, len(g)), random_state=seed) for _, g in df.groupby('month')])
    return df.reset_index(drop=True)


def simulate(path, args, out):
    if getattr(args, 'cost_grid', None) or getattr(args, 'fpr_grid', None):
        from grid_experiment import simulate_grid
        return simulate_grid(path, args, out, sys.modules[__name__])
    df = read_data(path, args.cap_per_month, args.seed)
    summary = df.groupby('month').fraud_bool.agg(['size', 'sum', 'mean'])
    summary.to_csv(out/'data_by_month.csv')
    months = sorted(df.month.unique())
    test_months = [m for m in months if m >= args.test_start]
    if not test_months:
        raise ValueError('No test months found.')
    features = [c for c in df if c not in ['fraud_bool', 'month']]
    y = df.fraud_bool.to_numpy(dtype=int)
    initial_cutoff = getattr(args, 'initial_cutoff', None)
    if initial_cutoff is None:
        initial_cutoff = test_months[0] - args.delay - 1
    if initial_cutoff > test_months[0] - args.delay - 1:
        raise ValueError('Initial cutoff cannot use labels unavailable at first prediction.')
    cache = {}

    def blocks(cutoff):
        training = (df.month <= cutoff-2) & (df.month >= cutoff-1-args.train_window)
        calibration = df.month == cutoff-1
        validation = df.month == cutoff
        for label, mask in [('train', training), ('calibration', calibration), ('threshold', validation)]:
            if mask.sum() < 20 or df.loc[mask, 'fraud_bool'].nunique() != 2:
                raise ValueError(f'{path.name}: insufficient {label} data at cutoff {cutoff}; need both classes and >=20 rows.')
        return training, calibration, validation

    def fitted(name, seed, cutoff):
        key = (name, seed, cutoff)
        if key not in cache:
            tr, ca, va = blocks(cutoff)
            model = make_model(df.loc[tr, features], name, seed, args.trees, args.jobs)
            start = time.perf_counter()
            model.fit(df.loc[tr, features], y[tr])
            seconds = time.perf_counter()-start
            cache[key] = model, seconds
        return cache[key]

    rows = []
    for seed in args.seeds:
        for name in args.models:
            base, fit_seconds = fitted(name, seed, initial_cutoff)
            _, ca0, va0 = blocks(initial_cutoff)
            init_cal = Platt().fit(base.predict_proba(df.loc[ca0, features])[:, 1], y[ca0])
            raw0 = base.predict_proba(df.loc[va0, features])[:, 1]
            raw_threshold = choose_threshold(y[va0], raw0, args.policy, args.target_fpr, args.fn_cost)
            # Under cost policy calibrated probabilities use the theoretical Bayes threshold.
            cal_threshold = (1/(1+args.fn_cost) if args.policy == 'cost' else
                             choose_threshold(y[va0], init_cal.predict(raw0), 'fpr', args.target_fpr, args.fn_cost))
            for month in test_months:
                cutoff = month-args.delay-1
                _, ca, va = blocks(cutoff)
                te = df.month == month
                if df.loc[te, 'fraud_bool'].nunique() != 2:
                    raise ValueError(f'Test month {month} has one class only.')
                raw_test = base.predict_proba(df.loc[te, features])[:, 1]
                for strategy in STRATEGIES:
                    start = time.perf_counter()
                    threshold = raw_threshold
                    update_fit_seconds = 0.0
                    if strategy == 'static_raw':
                        p = raw_test
                    elif strategy == 'static_calibrated':
                        p, threshold = init_cal.predict(raw_test), cal_threshold
                    elif strategy == 'recalibrate':
                        cal = Platt().fit(base.predict_proba(df.loc[ca, features])[:, 1], y[ca])
                        p, threshold = cal.predict(raw_test), cal_threshold
                    elif strategy == 'threshold_update':
                        p = raw_test
                        threshold = choose_threshold(y[va], base.predict_proba(df.loc[va, features])[:, 1], args.policy, args.target_fpr, args.fn_cost)
                    else:
                        model = base
                        if strategy == 'retrain':
                            model, update_fit_seconds = fitted(name, seed, cutoff)
                        cal = Platt().fit(model.predict_proba(df.loc[ca, features])[:, 1], y[ca])
                        val_p = cal.predict(model.predict_proba(df.loc[va, features])[:, 1])
                        threshold = choose_threshold(y[va], val_p, args.policy, args.target_fpr, args.fn_cost)
                        p = cal.predict(model.predict_proba(df.loc[te, features])[:, 1])
                    seconds = time.perf_counter()-start
                    row = dict(dataset=path.stem, model=name, seed=seed, month=int(month),
                               labeled_through=int(cutoff), calibration_month=int(initial_cutoff-1 if strategy.startswith('static') else cutoff-1),
                               threshold_month=int(initial_cutoff if strategy.startswith('static') or strategy == 'recalibrate' else cutoff),
                               strategy=strategy, base_fit_seconds=fit_seconds,
                               update_seconds=seconds, retrain_fit_seconds=update_fit_seconds,
                               policy=args.policy, fn_cost=args.fn_cost, delay=args.delay,
                               sampled=bool(args.cap_per_month))
                    row.update(metrics(y[te], p, threshold, df.loc[te, 'customer_age'].to_numpy(), args.fn_cost))
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(out/'metrics.csv', index=False)
                    if args.save_predictions:
                        pd.DataFrame(dict(row_id=df.index[te], label=y[te], probability=p, prediction=(p >= threshold).astype(int))).to_parquet(out/f'pred_{name}_{seed}_{month}_{strategy}.parquet', index=False)
                logging.info('%s | %s | seed %s | test month %s complete', path.stem, name, seed, month)
    result = pd.DataFrame(rows)
    score_cols = ['pr_auc', 'roc_auc', 'brier', 'log_loss', 'ece_10', 'recall', 'fpr', 'fpr_gap', 'scenario_cost_per_1000', 'update_seconds']
    result.groupby(['model', 'strategy'])[score_cols].agg(['mean', 'std']).to_csv(out/'summary.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, metric in zip(axes, ['scenario_cost_per_1000', 'brier', 'fpr']):
        for (model, strategy), g in result.groupby(['model', 'strategy']):
            ax.plot(g.groupby('month')[metric].mean(), marker='o', label=f'{model}/{strategy}')
        ax.set(xlabel='Test month', ylabel=metric)
    axes[-1].legend(fontsize=6, bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    fig.savefig(out/'comparison.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    (out/'REPORT.md').write_text('# Exploratory experiment results\n\n'
        'See metrics.csv for per-month results; summary.csv contains unweighted month/seed means and standard deviations, NOT confidence intervals.\n\n'
        'Cost assumes false-positive cost=1 and false-negative cost='+str(args.fn_cost)+'. These are hypothetical costs.\n\n'
        'Monotone calibration plus re-optimized thresholds can reproduce raw-score decisions; this is expected, not independent algorithmic improvement.\n\n'
        'This is a fixed-hyperparameter experiment, not the official 100-trial replication or publication-ready evidence.\n', encoding='utf-8')


def demo(path):
    rng = np.random.default_rng(42)
    parts = []
    for month in range(8):
        n = 1800
        signal = rng.normal(size=n)
        age = rng.choice([20, 30, 40, 50, 60, 70], size=n)
        p = 1/(1+np.exp(-(-3.1+1.4*signal+.12*month)))
        parts.append(pd.DataFrame(dict(month=month, fraud_bool=rng.binomial(1, p), customer_age=age,
                                       signal=signal, income=rng.normal(3000, 500, n),
                                       device_os=rng.choice(['linux', 'windows', 'mac'], n))))
    pd.concat(parts).to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'results')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--demo', action='store_true')
    parser.add_argument('--datasets', nargs='+', default=['Base'])
    parser.add_argument('--models', nargs='+', choices=['lr', 'lightgbm', 'xgboost'], default=['lr', 'lightgbm', 'xgboost'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 2025, 2026])
    parser.add_argument('--seed', type=int, default=42, help='Sampling seed, separate from model seeds')
    parser.add_argument('--cap-per-month', type=int, default=0)
    parser.add_argument('--trees', type=int, default=300)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--test-start', type=int, default=6)
    parser.add_argument('--initial-cutoff', type=int, default=None)
    parser.add_argument('--cost-grid', nargs='+', type=float)
    parser.add_argument('--fpr-grid', nargs='+', type=float)
    parser.add_argument('--save-scores', action='store_true')
    parser.add_argument('--train-window', type=int, default=4)
    parser.add_argument('--delay', type=int, default=0, help='Extra complete months of label delay; 0 permits previous month labels')
    parser.add_argument('--policy', choices=['cost', 'fpr'], default='cost')
    parser.add_argument('--target-fpr', type=float, default=.05)
    parser.add_argument('--fn-cost', type=float, default=20)
    parser.add_argument('--save-predictions', action='store_true')
    args = parser.parse_args()
    if args.delay < 0 or args.train_window < 1 or args.fn_cost <= 0 or args.cap_per_month < 0 or args.trees < 1 or not 0 < args.target_fpr < 1:
        parser.error('Invalid delay/window/cost/sample/trees/FPR values.')
    if args.cost_grid and any(not np.isfinite(c) or c <= 0 for c in args.cost_grid):
        parser.error('All grid costs must be finite and positive.')
    if args.fpr_grid and any(not np.isfinite(f) or not 0 < f < 1 for f in args.fpr_grid):
        parser.error('All grid FPR targets must be between 0 and 1.')
    args.data_dir.mkdir(parents=True, exist_ok=True)
    run = args.output_dir / (time.strftime('%Y%m%d_%H%M%S')+'_'+str(time.time_ns())[-6:]+('_DEMO' if args.demo else ''))
    run.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(run/'run.log', encoding='utf-8')])
    try:
        if args.demo:
            path = run/'DEMO_NOT_BAF.csv'
            demo(path)
            paths = [path]
        else:
            from data_access import resolve_paths
            paths = resolve_paths(args.datasets, args.data_dir, ROOT/'results', args.download)
        metadata = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        metadata['python'] = platform.python_version()
        metadata['packages'] = {n: importlib.metadata.version(n) for n in ['numpy', 'pandas', 'scikit-learn', 'scipy', 'matplotlib']}
        for name in ['lightgbm', 'xgboost']:
            try:
                metadata['packages'][name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                pass
        metadata['git_head'] = (subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
                                if shutil.which('git') else 'git unavailable; upstream=3377cfd8fc20edcda3dd9dd14c10ed3dd276c6de')
        metadata['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        metadata['experiment_sources'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                           for p in Path(__file__).parent.glob('*.py')}
        metadata['inputs'] = []
        for p in paths:
            h = hashlib.sha256()
            with p.open('rb') as f:
                for chunk in iter(lambda: f.read(1024*1024), b''):
                    h.update(chunk)
            metadata['inputs'].append(dict(path=str(p.resolve()), sha256=h.hexdigest()))
        (run/'config.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
        for path in paths:
            folder = run/path.stem
            folder.mkdir()
            simulate(path, args, folder)
        (run/'SUCCESS.json').write_text(json.dumps({'complete': True, 'datasets': [p.stem for p in paths]}), encoding='utf-8')
        logging.info('SUCCESS. Results: %s', run)
    except Exception:
        logging.exception('Experiment failed. See README_CN.md and this log.')
        raise


if __name__ == '__main__':
    main()
