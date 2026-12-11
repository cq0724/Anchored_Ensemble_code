"""Predeclared decision grid, sharing model fits and scores across scenarios."""
import logging
import time

import numpy as np
import pandas as pd


def scenarios(args):
    out = []
    for cost in args.cost_grid or []:
        out.append((f'cost_{cost:g}', 'cost', cost, args.target_fpr))
    for limit in args.fpr_grid or []:
        out.append((f'fpr_{limit:g}', 'fpr', args.fn_cost, limit))
    if len({s[0] for s in out}) != len(out):
        raise ValueError('Duplicate grid scenarios.')
    return out


def temporal_blocks(df, cutoff, window):
    train = (df.month <= cutoff-2) & (df.month >= cutoff-1-window)
    cal, val = df.month == cutoff-1, df.month == cutoff
    for label, mask in [('training', train), ('calibration', cal), ('validation', val)]:
        if mask.sum() < 20 or df.loc[mask, 'fraud_bool'].nunique() != 2:
            raise ValueError(f'Insufficient {label} data at cutoff={cutoff}. Need >=20 rows and both classes.')
    return train, cal, val


def simulate_grid(path, args, out, core):
    df = core.read_data(path, args.cap_per_month, args.seed)
    df.groupby('month').fraud_bool.agg(['size', 'sum', 'mean']).to_csv(out/'data_by_month.csv')
    months = [int(m) for m in sorted(df.month.unique()) if m >= args.test_start]
    if not months:
        raise ValueError('No test months.')
    initial = args.initial_cutoff if args.initial_cutoff is not None else months[0]-args.delay-1
    if initial > months[0]-args.delay-1:
        raise ValueError('Initial cutoff would leak unavailable labels.')
    features = [c for c in df if c not in ['month', 'fraud_bool']]
    y = df.fraud_bool.to_numpy(dtype=int)
    rules = scenarios(args)
    rows = []
    for seed in args.seeds:
        for name in args.models:
            # Scope caches to one model/seed, avoiding keeping many large estimators.
            fitted = {}

            def fit(cutoff):
                if cutoff not in fitted:
                    tr, _, _ = temporal_blocks(df, cutoff, args.train_window)
                    estimator = core.make_model(df.loc[tr, features], name, seed, args.trees, args.jobs)
                    start = time.perf_counter()
                    estimator.fit(df.loc[tr, features], y[tr])
                    fitted[cutoff] = (estimator, time.perf_counter()-start,
                                      int(df.loc[tr, 'month'].min()), int(df.loc[tr, 'month'].max()))
                return fitted[cutoff]

            base, base_time, base_train_start, base_train_end = fit(initial)
            _, ca0, va0 = temporal_blocks(df, initial, args.train_window)
            raw_ca0 = base.predict_proba(df.loc[ca0, features])[:, 1]
            init_cal = core.Platt().fit(raw_ca0, y[ca0])
            raw_va0 = base.predict_proba(df.loc[va0, features])[:, 1]
            for month in months:
                cutoff = month-args.delay-1
                tr, ca, va = temporal_blocks(df, cutoff, args.train_window)
                te = df.month == month
                if df.loc[te, 'fraud_bool'].nunique() != 2:
                    raise ValueError(f'Test month {month} lacks both classes.')
                start = time.perf_counter()
                raw_ca = base.predict_proba(df.loc[ca, features])[:, 1]
                raw_va = base.predict_proba(df.loc[va, features])[:, 1]
                raw_te = base.predict_proba(df.loc[te, features])[:, 1]
                score_seconds = time.perf_counter()-start
                start = time.perf_counter()
                cal = core.Platt().fit(raw_ca, y[ca])
                calibration_seconds = time.perf_counter()-start
                recal_va, recal_te = cal.predict(raw_va), cal.predict(raw_te)
                updated, fit_seconds, train_start, train_end = fit(cutoff)
                start = time.perf_counter()
                new_ca = updated.predict_proba(df.loc[ca, features])[:, 1]
                new_va = updated.predict_proba(df.loc[va, features])[:, 1]
                new_te = updated.predict_proba(df.loc[te, features])[:, 1]
                retrain_score_seconds = time.perf_counter()-start
                start = time.perf_counter()
                new_cal = core.Platt().fit(new_ca, y[ca])
                new_cal_seconds = time.perf_counter()-start
                new_va, new_te = new_cal.predict(new_va), new_cal.predict(new_te)
                spaces = {'raw': raw_te, 'static_calibrated': init_cal.predict(raw_te),
                          'recalibrated': recal_te, 'retrained': new_te}
                if args.save_scores:
                    panel = pd.DataFrame({'row_id': df.index[te], 'label': y[te],
                                          'customer_age': df.loc[te, 'customer_age'].to_numpy(), **spaces})
                    panel.to_parquet(out/f'scores_{name}_{seed}_{month}.parquet', index=False)
                for scenario, policy, cost, limit in rules:
                    def threshold(labels, scores):
                        return core.choose_threshold(labels, scores, policy, limit, cost)

                    raw_threshold = threshold(y[va0], raw_va0)
                    calibrated_threshold = (1/(1+cost) if policy == 'cost' else
                                            threshold(y[va0], init_cal.predict(raw_va0)))
                    specifications = [
                        ('static_raw', 'raw', raw_threshold, 0., initial),
                        ('static_calibrated', 'static_calibrated', calibrated_threshold, 0., initial),
                        ('recalibrate', 'recalibrated', calibrated_threshold, 0., initial),
                        ('threshold_update', 'raw', None, 0., cutoff),
                        ('calibrate_threshold', 'recalibrated', None, 0., cutoff),
                        ('retrain', 'retrained', None, fit_seconds if cutoff != initial else 0., cutoff),
                    ]
                    for strategy, space, selected, update_fit, threshold_month in specifications:
                        start = time.perf_counter()
                        if selected is None:
                            val = {'threshold_update': raw_va, 'calibrate_threshold': recal_va, 'retrain': new_va}[strategy]
                            selected = threshold(y[va], val)
                        threshold_seconds = time.perf_counter()-start
                        p = spaces[space]
                        static = strategy.startswith('static')
                        retraining = strategy == 'retrain'
                        row = dict(dataset=path.stem, scenario=scenario, model=name, seed=seed,
                                   month=month, delay=args.delay, policy=policy, fn_cost=cost,
                                   target_fpr=limit, initial_cutoff=initial, labeled_through=cutoff,
                                   has_new_labels=cutoff > initial, strategy=strategy, probability_space=space,
                                   train_start=train_start if retraining else base_train_start,
                                   train_end=train_end if retraining else base_train_end,
                                   calibration_month=(None if strategy in ['static_raw', 'threshold_update'] else initial-1 if static else cutoff-1),
                                   threshold_month=(None if policy == 'cost' and strategy in ['static_calibrated', 'recalibrate'] else threshold_month),
                                   threshold_source=('bayes_cost' if policy == 'cost' and strategy in ['static_calibrated', 'recalibrate'] else 'past_validation'),
                                   n_train=int(tr.sum()) if retraining else int(temporal_blocks(df, initial, args.train_window)[0].sum()),
                                   sampled=bool(args.cap_per_month), base_fit_seconds=base_time,
                                   update_fit_seconds=update_fit,
                                   calibration_fit_seconds=(new_cal_seconds if retraining else calibration_seconds if strategy in ['recalibrate', 'calibrate_threshold'] else 0.),
                                   threshold_select_seconds=threshold_seconds,
                                   shared_score_seconds=retrain_score_seconds if retraining else score_seconds)
                        row.update(core.metrics(y[te], p, selected, df.loc[te, 'customer_age'].to_numpy(), cost))
                        rows.append(row)
                        if args.save_predictions:
                            pd.DataFrame({'row_id': df.index[te], 'label': y[te], 'probability': p,
                                          'prediction': (p >= selected).astype(int)}).to_parquet(
                                out/f'pred_{scenario}_{name}_{seed}_{month}_{strategy}.parquet', index=False)
                pd.DataFrame(rows).to_csv(out/'metrics.csv', index=False)
                logging.info('%s | %s | seed %s | month %s | %s scenarios complete', path.stem, name, seed, month, len(rules))
                # Keep only initial model; other models are not needed again.
                if cutoff != initial:
                    del fitted[cutoff]
    result = pd.DataFrame(rows)
    cols = ['pr_auc', 'brier', 'recall', 'fpr', 'fpr_gap', 'scenario_cost_per_1000']
    keys = ['dataset', 'scenario', 'model', 'delay', 'strategy']
    result.groupby(keys)[cols].agg(['mean', 'std']).to_csv(out/'summary.csv')
    result[result.has_new_labels].groupby(keys)[cols].agg(['mean', 'std']).to_csv(out/'summary_updated_months.csv')
    (out/'REPORT.md').write_text(
        '# Predeclared sensitivity grid\n\n'
        'summary.csv is an unweighted month/seed summary, not confidence intervals. '
        'summary_updated_months.csv excludes periods with no new labeled information.\n\n'
        'Costs are hypothetical (FP=1). A target FPR is selected on past validation labels; '
        'it is not a guarantee about future test FPR.\n\n'
        'Scores share model fits across scenarios. Timing columns separate training, calibration and threshold selection; '
        'shared inference times must not be summed across duplicated scenarios.\n\n'
        'Seeds are not independent temporal observations. Monotone calibration with reoptimized thresholds '
        'can reproduce the same decisions. BAF variants are related synthetic data, not external banks.\n', encoding='utf-8')
